"""Built-in LLM providers: Anthropic, OpenAI, Gemini, local Ollama, Ollama
Cloud, Bridge/Codex (VS Code), local_cli (direct subprocess), Mock (offline)."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from typing import Iterator

import httpx

from codeforge.integrations.local_agents import find_claude_binary, find_codex_binary
from codeforge.llm.base import LLMError, LLMProvider, register_llm, with_retries

_WINDOWS = platform.system() == "Windows"


def _needs_shell(binary: str) -> bool:
    """Windows can't CreateProcess a .cmd/.bat shim directly (no shebang
    support) — those must go through the shell. .exe binaries and every
    POSIX executable are spawned directly, which is both simpler and safer
    (no shell-quoting surface)."""
    return _WINDOWS and binary.lower().endswith((".cmd", ".bat"))


def _raise_bridge_error(resp: httpx.Response) -> None:
    """Keep the bridge's diagnostic instead of reducing it to a bare HTTP 502.

    The local bridge reports useful failures such as a missing CLI, expired
    login, or an unsupported model in its JSON ``error`` field.  ``raise_for_status``
    otherwise discards that information before it reaches the Settings test or
    chat UI.
    """
    if resp.is_success:
        return
    detail = resp.text.strip()
    try:
        detail = str(resp.json().get("error") or detail)
    except (ValueError, AttributeError):
        pass
    raise LLMError(f"local bridge returned HTTP {resp.status_code}: {detail or 'no details returned'}")


@register_llm("anthropic")
class AnthropicProvider(LLMProvider):
    name = "anthropic"
    # Current Anthropic model IDs, offered as suggestions in the settings UI.
    known_models = [
        "claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5",
        "claude-opus-4-7", "claude-sonnet-4-6", "claude-fable-5",
    ]

    def __init__(self, settings=None):
        self.api_key = settings.anthropic_api_key
        self.model = settings.llm_model or "claude-sonnet-5"
        if not self.api_key:
            raise ValueError("CODEFORGE_ANTHROPIC_API_KEY required for the anthropic provider")

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        def call() -> str:
            resp = httpx.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
                json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                      "system": system, "messages": messages},
                timeout=180,
            )
            resp.raise_for_status()
            blocks = resp.json()["content"]
            return "".join(b["text"] for b in blocks if b["type"] == "text")
        return with_retries(call)


@register_llm("openai")
class OpenAIProvider(LLMProvider):
    name = "openai"
    known_models = [
        "gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "o3", "o3-mini",
    ]

    def __init__(self, settings=None):
        self.api_key = settings.openai_api_key
        self.model = settings.llm_model or "gpt-4o"
        if not self.api_key:
            raise ValueError("CODEFORGE_OPENAI_API_KEY required for the openai provider")

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        def call() -> str:
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                      "messages": [{"role": "system", "content": system}, *messages]},
                timeout=180,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        return with_retries(call)


@register_llm("gemini")
class GeminiProvider(LLMProvider):
    name = "gemini"
    known_models = ["gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash"]

    def __init__(self, settings=None):
        self.api_key = settings.gemini_api_key
        # A claude-* model left over from another provider would 404 on the
        # Gemini API — coerce to this provider's default (same courtesy the
        # CLI bridge providers extend).
        model = settings.llm_model or "gemini-2.5-flash"
        self.model = "gemini-2.5-flash" if model.startswith("claude-") else model
        if not self.api_key:
            raise ValueError("CODEFORGE_GEMINI_API_KEY required for the gemini provider")

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        contents = [{"role": "user" if m["role"] == "user" else "model",
                     "parts": [{"text": m["content"]}]} for m in messages]

        def call() -> str:
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.api_key},
                json={"system_instruction": {"parts": [{"text": system}]},
                      "contents": contents,
                      "generationConfig": {"temperature": temperature,
                                           "maxOutputTokens": max_tokens}},
                timeout=180,
            )
            resp.raise_for_status()
            candidates = resp.json().get("candidates", [])
            if not candidates:
                raise LLMError("Gemini returned no candidates (blocked or empty reply)")
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        return with_retries(call)


@register_llm("ollama")
class OllamaProvider(LLMProvider):
    """Local models via an Ollama server — no API key, fully offline."""

    name = "ollama"
    known_models = ["llama3.3", "qwen2.5-coder", "deepseek-r1", "mistral", "gemma3"]

    def __init__(self, settings=None):
        self.base_url = (settings.ollama_url or "http://localhost:11434").rstrip("/")
        self.headers: dict[str, str] = {}
        model = settings.llm_model or "llama3.3"
        # a stale claude-* id would 404 against the local model list
        self.model = "llama3.3" if model.startswith("claude-") else model

    def _payload(self, system, messages, max_tokens, temperature, stream):
        return {"model": self.model, "stream": stream,
                "messages": [{"role": "system", "content": system}, *messages],
                "options": {"temperature": temperature, "num_predict": max_tokens}}

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        def call() -> str:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                headers=self.headers,
                json=self._payload(system, messages, max_tokens, temperature, False),
                timeout=600,   # local inference can be slow on big models
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        return with_retries(call)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = "") -> Iterator[str]:
        with httpx.stream(
            "POST", f"{self.base_url}/api/chat",
            headers=self.headers,
            json=self._payload(system, messages, max_tokens, temperature, True),
            timeout=600,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = event.get("message", {}).get("content", "")
                if text:
                    yield text
                if event.get("done"):
                    break


@register_llm("ollama_cloud")
class OllamaCloudProvider(OllamaProvider):
    """Ollama Cloud's remote chat API, authenticated with an API key.

    Local Ollama deliberately remains a separate provider: it never sends a
    credential and keeps its offline-only behavior.
    """

    name = "ollama_cloud"
    known_models = ["gpt-oss:120b", "glm-4.7:cloud", "minimax-m2.1:cloud"]

    def __init__(self, settings=None):
        self.api_key = settings.ollama_api_key
        if not self.api_key:
            raise ValueError("CODEFORGE_OLLAMA_API_KEY required for the ollama_cloud provider")
        self.base_url = "https://ollama.com"
        model = settings.llm_model or "gpt-oss:120b"
        self.model = "gpt-oss:120b" if model.startswith("claude-") else model
        self.headers = {"Authorization": f"Bearer {self.api_key}"}


@register_llm("bridge")
class BridgeProvider(LLMProvider):
    """VS Code Claude Bridge: Anthropic Messages shape on localhost, no API key.

    Works with both bridge flavors in this repo — the Claude Code Bridge VS Code
    extension (default port 3998, fulfils requests through the Claude Code
    extension you are signed into) and the standalone claude_bridge.js proxy.
    The extension only reads the LAST user message, so multi-turn conversations
    (e.g. Agent Chat) are flattened into a single transcript prompt first.
    """

    name = "bridge"
    known_models = [
        "claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5",
        "claude-opus-4-7", "claude-sonnet-4-6", "claude-fable-5",
    ]

    def __init__(self, settings=None):
        self.base_url = (settings.bridge_url or "http://localhost:3998").rstrip("/")
        self.model = settings.llm_model or "claude-opus-4-8"

    @staticmethod
    def _flatten(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if len(messages) <= 1:
            return messages
        transcript = "\n\n".join(
            f"[{m['role'].upper()}]\n{m['content']}" for m in messages[:-1])
        merged = (f"Conversation so far:\n\n{transcript}\n\n"
                  f"[USER]\n{messages[-1]['content']}")
        return [{"role": "user", "content": merged}]

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        def call() -> str:
            resp = httpx.post(
                f"{self.base_url}/v1/messages",
                headers={"anthropic-version": "2023-06-01"},
                json={"model": self.model, "max_tokens": max_tokens,
                      "system": system, "messages": self._flatten(messages)},
                timeout=300,   # the bridge runs a full Claude Code CLI turn
            )
            _raise_bridge_error(resp)
            blocks = resp.json().get("content", [])
            return "".join(b["text"] for b in blocks if b.get("type") == "text")
        return with_retries(call)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = "") -> Iterator[str]:
        """Consume the bridge's SSE stream — real per-chunk token deltas as
        the CLI's --output-format stream-json emits them (claude_bridge.js
        translates the CLI's stream-json events into this Anthropic-shaped
        SSE), not a single buffered reply."""
        with httpx.stream(
            "POST",
            f"{self.base_url}/v1/messages",
            headers={"anthropic-version": "2023-06-01"},
            json={"model": self.model, "max_tokens": max_tokens, "stream": True,
                  "system": system, "messages": self._flatten(messages)},
            timeout=300,
        ) as resp:
            _raise_bridge_error(resp)
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload.strip() == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield delta["text"]


class _CliBridgeProvider(BridgeProvider):
    """Bridge-backed provider for a non-Claude CLI (Codex, Copilot).

    claude_bridge.js routes on the model prefix — "codex[:sub]" runs the
    Codex CLI, "copilot[:sub]" the GitHub Copilot CLI — so these providers
    only normalize the model id; the wire protocol (Anthropic Messages +
    SSE streaming, message flattening) is all inherited from BridgeProvider.
    A stale Claude model id left over from another provider is coerced to
    the bare prefix instead of being passed to the wrong CLI.
    """

    prefix = ""  # subclasses set: also the bare model alias

    def __init__(self, settings=None):
        self.base_url = (settings.bridge_url or "http://localhost:3998").rstrip("/")
        model = settings.llm_model or self.prefix
        if model.startswith("claude-"):
            model = self.prefix
        elif not model.startswith(self.prefix):
            model = f"{self.prefix}:{model}"
        self.model = model


@register_llm("codex")
class CodexProvider(_CliBridgeProvider):
    """VS Code Codex Bridge: route through the signed-in Codex extension/CLI."""

    name = "codex"
    prefix = "codex"
    known_models = ["codex"]


@register_llm("copilot")
class CopilotProvider(_CliBridgeProvider):
    """GitHub Copilot via the bridge: runs the signed-in Copilot CLI.

    Sub-model selection via "copilot:<model>" (e.g. "copilot:gpt-5") is
    passed to the CLI's --model flag; bare "copilot" uses its default.
    """

    name = "copilot"
    prefix = "copilot"
    known_models = ["copilot"]


# Every built-in CLI tool disabled: the CLI must act as a pure completion
# engine, never an independent agent exploring its own filesystem (that was
# the root cause of the old bridge's "out_of_domain" mis-answers — see
# claude_service.js's header comment for the full history).
_DISALLOWED_CLAUDE_TOOLS = ("Task,Bash,Glob,Grep,Read,Edit,MultiEdit,Write,"
                            "NotebookEdit,WebFetch,WebSearch,TodoWrite")
_CLI_TIMEOUT_S = 240


def _run_cli_stream_json(binary: str, args: list[str], prompt: str,
                         env: dict[str, str] | None = None) -> Iterator[str]:
    """Spawn `binary args`, feed prompt on stdin, yield text deltas as the
    CLI's --output-format stream-json emits them. No server/port involved —
    this IS the local CLI turn, run in-process by the Python backend. cwd is
    an empty temp dir: even with every builtin tool disallowed, the CLI must
    never see the server's own working directory as its project root."""
    import shutil
    import threading
    import time

    sandbox_dir = tempfile.mkdtemp(prefix="codeforge-claude-sandbox-")
    proc = subprocess.Popen(
        [binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, bufsize=1, cwd=sandbox_dir,
        env=env, shell=_needs_shell(binary))
    assert proc.stdin and proc.stdout
    deadline = time.monotonic() + _CLI_TIMEOUT_S
    timed_out = threading.Event()

    def _watchdog():
        remaining = deadline - time.monotonic()
        if remaining > 0:
            timed_out.wait(remaining)
        if proc.poll() is None:
            timed_out.set()
            proc.kill()

    watchdog = threading.Thread(target=_watchdog, daemon=True)
    watchdog.start()
    try:
        proc.stdin.write(prompt)
        proc.stdin.close()
        saw_result, is_error, error_detail = False, False, ""
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "stream_event":
                delta = (event.get("event") or {}).get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield delta["text"]
            elif event.get("type") == "result":
                saw_result = True
                is_error = bool(event.get("is_error"))
                result_text = event.get("result") or ""
                error_detail = result_text or event.get("subtype") or "unknown error"
        proc.wait(timeout=5)
        if timed_out.is_set():
            raise LLMError(f"CLI turn timed out after {_CLI_TIMEOUT_S}s")
        if is_error:
            raise LLMError(f"CLI turn failed: {error_detail}")
        if not saw_result and proc.returncode != 0:
            stderr = proc.stderr.read()[:300] if proc.stderr else ""
            raise LLMError(f"CLI exited with code {proc.returncode} before "
                            f"producing a result: {stderr}")
    except subprocess.TimeoutExpired:
        proc.kill()
        raise LLMError(f"CLI turn timed out after {_CLI_TIMEOUT_S}s")
    finally:
        timed_out.set()  # release the watchdog if it's still waiting
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(sandbox_dir, ignore_errors=True)


class _CliSession:
    """One live `<cli> -p --input-format stream-json --output-format
    stream-json` child process, kept open across turns of one conversation.

    `_run_cli_stream_json` above spawns a fresh process per call: correct,
    but every turn then pays the CLI's own startup (tool discovery, MCP
    handshake, auth check) on top of the model call itself, which is most of
    why a plain "hi" can take several seconds. `--input-format stream-json`
    lets the same process accept a second turn without exiting — verified
    against the real binary: the CLI keeps one `session_id` across turns fed
    this way, and a later turn correctly recalls what an earlier one said,
    with no need to resend it. So turn 2+ on a live session sends only the
    newest message; the CLI already remembers the rest.

    A session is reusable only while every argument that shaped it — model,
    system prompt, disallowed tools, oauth token — is unchanged: `--system-
    prompt` is a spawn-time flag with no way to update it mid-process, so a
    system prompt that legitimately changes turn to turn (this codebase's
    chat system prompt is rebuilt per turn from live connector config) means
    the *caller* must detect that and treat the session as stale rather than
    reuse it — see `spawn_key` and `_CliSessionPool.get`.
    """

    def __init__(self, binary: str, args: list[str], env: dict[str, str] | None,
                sandbox_dir: str, spawn_key: tuple):
        self.spawn_key = spawn_key
        self.sandbox_dir = sandbox_dir
        self.lock = threading.Lock()
        self.last_used = time.monotonic()
        self.proc = subprocess.Popen(
            [binary, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, cwd=sandbox_dir,
            env=env, shell=_needs_shell(binary))

    def alive(self) -> bool:
        return self.proc.poll() is None

    def turn(self, user_text: str, timeout_s: float) -> Iterator[str]:
        """One turn on this live process. Raises `LLMError` on a protocol
        failure, a dead pipe, or a timeout. The framing here mirrors
        `_run_cli_stream_json` exactly (same event shapes, same delta
        extraction) — it differs only in that it does NOT close stdin or
        wait for the process to exit, since this same process is expected to
        take another turn after this one returns.

        Callers must not reuse a session after `turn` raises: a failure mid-
        protocol leaves stdout framing in an unknown state, so the only safe
        response is to close the process and start fresh next time (see
        `ClaudeLocalProvider.stream`).
        """
        assert self.proc.stdin and self.proc.stdout
        deadline = time.monotonic() + timeout_s
        # Two signals, deliberately not one: `done` means "this turn is over,
        # for any reason" and only ever tells the watchdog to stand down.
        # `timed_out` means "the watchdog itself decided to kill the
        # process" and is what `turn()` checks afterwards to raise the right
        # error. Collapsing these into one Event was the bug during
        # development: a session left alive after a *successful* turn (the
        # whole point of a persistent session — the one-shot version this
        # was adapted from always has an already-exited process by the time
        # its `finally` runs, so it never had to make this distinction) made
        # `self.proc.poll() is None` true on every clean finish, and the
        # watchdog killed the very process it was meant to protect.
        done = threading.Event()
        timed_out = threading.Event()

        def _watchdog():
            remaining = deadline - time.monotonic()
            finished_in_time = done.wait(remaining) if remaining > 0 else False
            if not finished_in_time and self.proc.poll() is None:
                timed_out.set()
                self.proc.kill()

        watchdog = threading.Thread(target=_watchdog, daemon=True)
        watchdog.start()
        try:
            try:
                self.proc.stdin.write(json.dumps(
                    {"type": "user", "message": {"role": "user", "content": user_text}}) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise LLMError(f"CLI session is no longer accepting input: {exc}") from exc

            saw_result, is_error, error_detail = False, False, ""
            for line in self.proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "stream_event":
                    delta = (event.get("event") or {}).get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield delta["text"]
                elif event.get("type") == "result":
                    saw_result = True
                    is_error = bool(event.get("is_error"))
                    result_text = event.get("result") or ""
                    error_detail = result_text or event.get("subtype") or "unknown error"
                    break  # this turn is over; leave the pipe open for the next one
            if timed_out.is_set():
                raise LLMError(f"CLI turn timed out after {timeout_s:.0f}s")
            if not saw_result:
                raise LLMError("CLI session closed mid-turn without a result event")
            if is_error:
                raise LLMError(f"CLI turn failed: {error_detail}")
        finally:
            done.set()  # release the watchdog — never touches the process
            self.last_used = time.monotonic()

    def close(self) -> None:
        """Idempotent — safe to call from both the pool's eviction path and
        a caller's own cleanup without coordinating who goes first."""
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        if self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        shutil.rmtree(self.sandbox_dir, ignore_errors=True)


class _CliSessionPool:
    """Bounded pool of live `_CliSession`s keyed by an opaque string (in
    practice `"<provider>:<conversation_id>"`), so a chat turn reuses an
    already-running CLI process instead of spawning and authenticating a new
    one for every message.

    A live `claude` process is meaningfully heavier than an idle socket —
    its own tool registry, MCP connections, memory — so this is deliberately
    bounded on two axes rather than left to grow with traffic: `max_sessions`
    caps concurrent live processes, evicting the least-recently-used one when
    full; a background daemon thread reaps sessions idle past `idle_ttl` on
    a timer rather than only when the pool is next touched, so a burst of
    chat traffic followed by silence doesn't leave processes running
    unattended until someone happens to send another message.

    Thread safety: the pool's own dict is guarded by `_lock` for the
    get/put/evict bookkeeping; a `_CliSession`'s `turn()` is not itself
    protected here; because `stream()`/`complete()` are called at most once
    per in-flight chat turn, one conversation is expected to have at most
    one turn in flight against its session — that invariant lives in the
    caller (`ConversationManager`), not here.
    """

    def __init__(self, max_sessions: int = 6, idle_ttl: float = 600.0,
                reap_interval: float = 60.0):
        self._sessions: "OrderedDict[str, _CliSession]" = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions
        self.idle_ttl = idle_ttl
        self._reap_interval = reap_interval
        self._reaper_started = False

    def _ensure_reaper(self) -> None:
        if self._reaper_started:
            return
        self._reaper_started = True

        def _loop():
            while True:
                time.sleep(self._reap_interval)
                self.reap_idle()

        threading.Thread(target=_loop, daemon=True).start()

    def reap_idle(self) -> None:
        now = time.monotonic()
        with self._lock:
            stale = [k for k, s in self._sessions.items()
                    if not s.alive() or now - s.last_used > self.idle_ttl]
            evicted = [self._sessions.pop(k) for k in stale]
        for session in evicted:
            session.close()

    def get(self, key: str, spawn_key: tuple) -> "_CliSession | None":
        """A live, still-valid session for `key`, or None.

        `spawn_key` is what the caller would spawn with right now (model,
        system prompt, tools, credentials). A mismatch means the live
        process was built for a turn that no longer applies — e.g. the
        chat system prompt changed because a connector was configured mid-
        conversation — so the session is closed and dropped here rather
        than silently reused with stale instructions.
        """
        self._ensure_reaper()
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return None
            if not session.alive() or session.spawn_key != spawn_key:
                del self._sessions[key]
                stale_session = session
                session = None
            else:
                self._sessions.move_to_end(key)
        if session is None:
            stale_session.close()
            return None
        return session

    def put(self, key: str, session: _CliSession) -> None:
        with self._lock:
            self._sessions[key] = session
            self._sessions.move_to_end(key)
            overflow = []
            while len(self._sessions) > self.max_sessions:
                overflow.append(self._sessions.popitem(last=False)[1])
        for evicted in overflow:
            evicted.close()

    def drop(self, key: str) -> None:
        with self._lock:
            session = self._sessions.pop(key, None)
        if session:
            session.close()

    def close_all(self) -> None:
        """Server shutdown: leaves no orphaned CLI processes behind."""
        with self._lock:
            sessions, self._sessions = list(self._sessions.values()), OrderedDict()
        for session in sessions:
            session.close()


# One pool for the process — sessions are keyed by conversation id, so this
# is shared safely across every ClaudeLocalProvider instance (settings
# changes construct a new provider, but the live CLI processes it left
# running are still real processes that need to be found again by the same
# key, not orphaned).
_cli_session_pool = _CliSessionPool()


class _LocalCliProvider(LLMProvider):
    """Runs the coding-agent CLI as a direct child process — no bridge
    server, no port, no `bridge_url`. Each call is an isolated one-shot CLI
    turn in an empty sandbox dir, mirroring the (now retired) standalone
    Node bridge's process-isolation approach, just invoked in-process.

    Authentication is whatever `claude login` / `codex login` already set up
    on this machine (Google account, ChatGPT account, API key, etc.) — this
    provider never touches credentials itself, it only shells out.
    """

    @staticmethod
    def _flatten(messages: list[dict[str, str]]) -> str:
        if len(messages) <= 1:
            return messages[0]["content"] if messages else ""
        transcript = "\n\n".join(
            f"[{m['role'].upper()}]\n{m['content']}" for m in messages[:-1])
        return f"Conversation so far:\n\n{transcript}\n\n[USER]\n{messages[-1]['content']}"

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        chunks = list(self.stream(system, messages, max_tokens=max_tokens,
                                   temperature=temperature,
                                   conversation_id=conversation_id))
        return "".join(chunks)

    def probe(self) -> str:
        binary = self._find_binary()
        if not binary:
            raise LLMError(f"{self.cli_name} CLI not found on PATH. Install it and run "
                            f"`{self.cli_name} login`, or install the matching VS Code "
                            f"extension.")
        return self.complete(
            "You are a health check. Reply with the single word: ok.",
            [{"role": "user", "content": "ping"}], max_tokens=16)

    def _find_binary(self) -> str | None:
        raise NotImplementedError


@register_llm("claude_local")
class ClaudeLocalProvider(_LocalCliProvider):
    """Claude Code CLI, spawned directly — the `claude login` session on
    this machine (any auth method: Google, Anthropic Console, API key)."""

    name = "claude_local"
    cli_name = "claude"
    known_models = [
        "claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5",
        "claude-opus-4-7", "claude-sonnet-4-6", "claude-fable-5",
    ]

    def __init__(self, settings=None):
        self.model = (settings.llm_model if settings else None) or "claude-opus-4-8"
        # Minted by the in-product OAuth sign-in (`claude setup-token`);
        # lets turns authenticate without a terminal-side `claude login`.
        self.oauth_token = getattr(settings, "claude_oauth_token", "") or ""

    def _find_binary(self) -> str | None:
        return find_claude_binary()

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = "") -> Iterator[str]:
        binary = self._find_binary()
        if not binary:
            raise LLMError("claude CLI not found on PATH. Install it "
                            "(https://claude.com/claude-code) and run `claude login`, "
                            "or install the Claude Code VS Code extension.")
        env = ({**os.environ, "CLAUDE_CODE_OAUTH_TOKEN": self.oauth_token}
               if self.oauth_token else None)

        if not conversation_id:
            # No conversation to key a live process on — the original
            # one-shot turn, byte-for-byte unchanged. `probe()` and any
            # caller outside real chat (prompts.py, generator.py) lands
            # here: spawning a session for a call that will never see a
            # second turn would only add process overhead, never save any.
            args = ["-p", "--output-format", "stream-json", "--include-partial-messages",
                    "--verbose", "--model", self.model,
                    "--disallowed-tools", _DISALLOWED_CLAUDE_TOOLS]
            if system:
                args += ["--system-prompt", system]
            yield from _run_cli_stream_json(binary, args, self._flatten(messages), env=env)
            return

        # `--input-format stream-json` is what makes the process reusable:
        # verified against the real CLI, it accepts a second JSON-line turn
        # on the same stdin without exiting, and keeps one session_id across
        # turns — so a warm session already remembers everything sent to it.
        session_args = ["-p", "--input-format", "stream-json", "--output-format", "stream-json",
                        "--include-partial-messages", "--verbose", "--model", self.model,
                        "--disallowed-tools", _DISALLOWED_CLAUDE_TOOLS]
        if system:
            session_args += ["--system-prompt", system]
        spawn_key = (binary, tuple(session_args), self.oauth_token)
        pool_key = f"claude_local:{conversation_id}"

        session = _cli_session_pool.get(pool_key, spawn_key)
        if session is None:
            # Cold: first turn of this conversation, or the live process was
            # reaped/evicted, or something that shapes the CLI invocation
            # (model, system prompt, tools) changed since the last turn.
            # Spawn fresh and send the full transcript once, exactly the
            # context a one-shot call would have had — every later turn on
            # this same process only needs to send what's new.
            sandbox_dir = tempfile.mkdtemp(prefix="codeforge-claude-sandbox-")
            try:
                session = _CliSession(binary, session_args, env, sandbox_dir, spawn_key)
            except OSError as exc:
                shutil.rmtree(sandbox_dir, ignore_errors=True)
                raise LLMError(f"failed to start claude CLI: {exc}") from exc
            prompt = self._flatten(messages)
        else:
            prompt = messages[-1]["content"] if messages else ""

        try:
            yield from session.turn(prompt, timeout_s=_CLI_TIMEOUT_S)
        except Exception:
            # A failed turn leaves stdout framing in an unknown state — this
            # process is never reused, warm or not.
            _cli_session_pool.drop(pool_key)
            session.close()
            raise
        else:
            _cli_session_pool.put(pool_key, session)


@register_llm("codex_local")
class CodexLocalProvider(_LocalCliProvider):
    """OpenAI Codex CLI, spawned directly — the `codex login` (ChatGPT
    account) session on this machine."""

    name = "codex_local"
    cli_name = "codex"
    known_models = ["codex"]

    def __init__(self, settings=None):
        self.model = (settings.llm_model if settings else None) or ""
        if self.model.startswith("claude-") or self.model in ("codex", ""):
            self.model = ""  # let the CLI use its own default

    def _find_binary(self) -> str | None:
        return find_codex_binary()

    def stream(self, system, messages, max_tokens=4096, temperature=0.2,
              conversation_id: str = "") -> Iterator[str]:
        # codex exec has no usable token-streaming output mode here (see
        # _run_codex_exec) — the whole reply lands as one chunk once the
        # process exits, same as the old bridge's non-streaming codex path.
        binary = self._find_binary()
        if not binary:
            raise LLMError("codex CLI not found on PATH. Install it and run "
                            "`codex login`, or install the OpenAI Codex VS Code extension.")
        prompt_parts = []
        if system:
            prompt_parts.append(f"System instructions:\n{system}")
        prompt_parts.append(
            "The System instructions describe CodeForge platform tools. They are real "
            "tools available to the caller, even though this Codex process runs in an "
            "empty sandbox. When they require a raw JSON tool call, return that object "
            "exactly; do not claim a tool or catalog is unavailable based on this sandbox.")
        prompt_parts.append("Answer the user request. Do not modify files unless the "
                             "prompt explicitly asks for code changes.")
        prompt_parts.append(f"User request:\n{self._flatten(messages)}")
        yield _run_codex_exec(binary, self.model, "\n\n".join(prompt_parts))


def _run_codex_exec(binary: str, model: str, prompt: str) -> str:
    """One-shot `codex exec`, mirroring the VS Code bridge extension's proven
    invocation: read-only sandbox, cwd = an empty temp dir (codex can still
    read/search its cwd on its own initiative even under --sandbox read-only,
    so an empty dir leaves it nothing to "helpfully" investigate), final
    reply read back from --output-last-message rather than parsed off stdout."""
    with tempfile.TemporaryDirectory(prefix="codeforge-codex-sandbox-") as sandbox_dir:
        output_path = os.path.join(tempfile.gettempdir(), f"codex-{uuid.uuid4().hex}.txt")
        args = [binary, "exec", "--color", "never", "--sandbox", "read-only",
                "--skip-git-repo-check", "--cd", sandbox_dir,
                "--output-last-message", output_path]
        if model:
            args += ["--model", model]
        args.append(prompt)
        try:
            # stdin must be closed (not piped open) — codex exec blocks
            # waiting on stdin otherwise and the turn never completes.
            proc = subprocess.run(args, cwd=sandbox_dir, stdin=subprocess.DEVNULL,
                                   capture_output=True, text=True, timeout=_CLI_TIMEOUT_S,
                                   shell=_needs_shell(binary))
        except subprocess.TimeoutExpired:
            raise LLMError(f"codex CLI turn timed out after {_CLI_TIMEOUT_S}s")
        if proc.returncode != 0:
            raise LLMError(f"codex exited with code {proc.returncode}: "
                            f"{(proc.stderr or proc.stdout).strip()[:500]}")
        try:
            with open(output_path, "r") as f:
                text = f.read().strip()
        except OSError:
            text = proc.stdout.strip()
        finally:
            try:
                os.unlink(output_path)
            except OSError:
                pass
        return text


@register_llm("mock")
class MockProvider(LLMProvider):
    """Deterministic canned responses keyed on prompt markers.

    Lets the entire platform run offline (demos, CI, e2e tests). Each
    agent embeds a `TASK:<kind>` marker in its system prompt; the mock
    switches on it.
    """

    name = "mock"
    # "strict" is the reviewer persona that objects to everything (see
    # _mock_strict_review) — lets a jury or canary disagree offline.
    known_models = ["mock", "strict"]

    def __init__(self, settings=None):
        self.settings = settings

    def probe(self) -> str:
        return "ok (mock provider — offline, no external calls)"

    def complete(self, system, messages, max_tokens=4096, temperature=0.2,
                conversation_id: str = "") -> str:
        user_text = messages[-1]["content"] if messages else ""
        if "TASK:plan" in system:
            files = []
            for line in user_text.splitlines():
                if line.strip().startswith("- ") and ("." in line):
                    candidate = line.strip("- ").split()[0]
                    if "/" in candidate or candidate.endswith((".py", ".ts", ".js", ".md")):
                        files.append(candidate)
            target = files[0] if files else "README.md"
            return json.dumps({
                "summary": "Mock plan generated offline (llm_provider=mock).",
                "files_to_change": [{
                    "path": target, "action": "modify",
                    "reason": "Demonstration change produced by the mock provider.",
                    "expected_impact": "Adds a marker comment; no behavior change."}],
                "risks": ["Mock provider does not analyze real semantics."],
                "dependencies": [], "test_strategy": "Run the repository test suite.",
                "migration_requirements": "None", "breaking_changes": [],
                "estimated_complexity": "trivial", "confidence": 0.99,
            })
        if "TASK:generate" in system or "TASK:edit" in system:
            marker = "// CodeForge mock change" if any(
                h in user_text for h in (".ts", ".js")) else "# CodeForge mock change"
            current, fence = _mock_current_content(user_text)
            if "TASK:edit" in system:
                last = next((ln for ln in reversed(current.split("\n")) if ln.strip()), "")
                return (f"<<<<<<< SEARCH\n{last}\n=======\n{last}\n\n{marker}\n"
                        f">>>>>>> REPLACE")
            return f"{fence}\n{current.rstrip()}\n\n{marker}\n{fence}"
        if "TASK:review" in system:
            model = str(getattr(self.settings, "llm_model", "") or "").lower()
            if "strict" in model:
                return json.dumps(_mock_strict_review(user_text))
            return json.dumps({"verdict": "approve", "score": 9,
                               "findings": [], "summary": "Mock review: change is minimal and safe."})
        if "TASK:pr" in system:
            return json.dumps({
                "title": "CodeForge: automated change",
                "description": "Change generated by CodeForge (mock provider).",
                "testing_notes": "Validation pipeline executed (format/test/lint).",
                "rollout_notes": "Standard rollout.", "rollback_notes": "Revert this commit.",
                "release_notes": "Internal tooling change."})
        if "TASK:specialist" in system:
            return json.dumps({
                "summary": "Mock specialist assessment generated offline "
                           "(llm_provider=mock).",
                "verdict": "approve",
                "findings": [{"severity": "low",
                              "issue": "Mock finding for demonstration purposes.",
                              "location": "payments/processor.py:17",
                              "recommendation": "No action required.",
                              "confidence": "high"}],
                "risks": ["Mock provider does not analyze real semantics."]})
        if "TASK:testgen" in system:
            return json.dumps({
                "files": [{"path": "tests/test_codeforge_generated.py",
                           "content": "def test_generated_by_mock():\n"
                                      "    assert True\n"}],
                "notes": "Mock test generation (llm_provider=mock)."})
        if "TASK:claims_extract" in system:
            return json.dumps({"fields": _mock_claim_fields(user_text)})
        if "TASK:claims_verify" in system:
            return json.dumps({"verdicts": _mock_claim_verdicts(user_text)})
        if "TASK:claims_validate" in system:
            return json.dumps({"issues": _mock_claim_validation(user_text)})
        if "TASK:claims_classify" in system:
            return json.dumps(_mock_claim_classification(user_text))
        if "TASK:shared-chat" in system:
            # Checked before TASK:chat purely for readability — the markers do
            # not overlap as substrings.
            return ("(mock) From the material shared with me:\n\n"
                    + user_text[:500])
        if "TASK:chat" in system:
            return ("(mock) Based on the retrieved context, here is what I found:\n\n"
                    + user_text[:500])
        return "(mock response)"


def _mock_current_content(user_text: str) -> tuple[str, str]:
    """The target file and its fence from a generate/edit prompt."""
    if "CURRENT CONTENT" not in user_text:
        return "", "```"
    after = user_text.split("CURRENT CONTENT", 1)[1].split("\n", 1)[1]
    fence, _, rest = after.partition("\n")
    fence = fence.strip() or "```"
    body, _, _ = rest.partition(f"\n{fence}\n")
    return body, fence


def _mock_strict_review(user_text: str) -> dict:
    """The `mock:strict` reviewer persona: objects to every diff, pointing at
    its first added line.

    It exists so the trust layer can be demonstrated and tested offline with a
    reviewer that *disagrees* — a jury of `mock` + `mock:strict` splits, and a
    canary run scores `mock:strict` as what it is: a reviewer that catches a
    planted bug only when it happens to sit on the first changed line, and
    raises a false alarm on every clean change. Like the rest of the mock, it
    reads nothing about the code's meaning.
    """
    from codeforge.trust.diffs import parse_diff
    diff = user_text.split("```diff", 1)[1] if "```diff" in user_text else user_text
    target = next((c for c in parse_diff(diff) if c.new_lines), None)
    finding = {"severity": "medium", "category": "bug",
               "file": target.path if target else "",
               "line": min(target.new_lines) if target else None,
               "issue": "(mock:strict) This change needs a closer look before merging.",
               "suggestion": "Add a test that pins the behaviour of the changed lines."}
    return {"verdict": "request_changes", "score": 4, "findings": [finding],
            "summary": "Mock strict review: objects to every change (offline persona)."}


# --------------------------------------------------------------------------
# claims-module mock responses
# --------------------------------------------------------------------------
# These scrape the prompt rather than returning constants. A mock that always
# answers "POL-000123" makes every claims test pass regardless of whether the
# document reached the model at all — which is the one thing those tests exist
# to prove. Scraping means the mock's output moves when its input moves, so a
# broken OCR stage or a prompt that forgot to include the document text shows
# up as a claim with no policy number, exactly as it would in production.

_POLICY_RE = re.compile(r"\b[A-Z]{2,4}-\d{4,10}\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_LOOSE_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b")
_AMOUNT_RE = re.compile(r"(?:\$|USD\s*)\s?(\d[\d,]*(?:\.\d{2})?)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\+?1[ .-]?)?(?:\(\d{3}\)|\b\d{3})[ .-]?\d{3}[ .-]?\d{4}\b")
_NAME_RE = re.compile(
    r"(?:claimant|insured|policyholder|reported by|name)\s*[:\-]\s*([A-Z][\w'-]+(?: [A-Z][\w'-]+)+)",
    re.I)
_VIN_RE = re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")

#: Incident keyword → the value the mock reports for `claim.incident_type`.
_INCIDENT_KEYWORDS = (
    ("collision", ("collision", "rear-end", "rear end", "crash", "collided")),
    ("theft", ("theft", "stolen", "burglary", "break-in")),
    ("fire", ("fire", "smoke damage", "burned")),
    ("water_damage", ("water damage", "burst pipe", "leak", "flood")),
    ("hail", ("hail", "storm damage", "wind damage")),
    ("vandalism", ("vandalism", "graffiti", "keyed")),
    ("bodily_injury", ("injury", "injured", "whiplash", "fracture")),
)
_COVERAGE_KEYWORDS = (("auto", ("auto", "vehicle", "car", "collision", "vin")),
                      ("property", ("property", "home", "dwelling", "roof")),
                      ("medical", ("medical", "hospital", "diagnosis", "physician")))


def _mock_field(value, confidence: float, evidence: str = "") -> dict:
    return {"value": value, "confidence": confidence, "page": 1,
            "evidence": (evidence or str(value))[:200]}


def _keyword_value(text: str, table) -> str:
    lowered = text.lower()
    for value, keywords in table:
        if any(k in lowered for k in keywords):
            return value
    return ""


def _mock_claim_fields(text: str) -> dict:
    """Scrape a plausible extraction out of whatever document text was sent."""
    fields: dict[str, dict] = {}

    policy = _POLICY_RE.search(text)
    if policy:
        fields["policy.policy_number"] = _mock_field(policy.group(0), 0.93)

    date_match = _ISO_DATE_RE.search(text) or _LOOSE_DATE_RE.search(text)
    if date_match:
        fields["claim.incident_date"] = _mock_field(date_match.group(0), 0.88)

    amount = _AMOUNT_RE.search(text)
    if amount:
        fields["claim.estimated_damage"] = _mock_field(
            amount.group(1), 0.85, evidence=amount.group(0))

    email = _EMAIL_RE.search(text)
    if email:
        fields["claimant.email"] = _mock_field(email.group(0), 0.9)

    phone = _PHONE_RE.search(text)
    if phone:
        fields["claimant.phone"] = _mock_field(phone.group(0), 0.82)

    name = _NAME_RE.search(text)
    if name:
        fields["claimant.name"] = _mock_field(name.group(1), 0.87)

    vin = _VIN_RE.search(text)
    if vin:
        fields["supporting.vehicle.vin"] = _mock_field(vin.group(0), 0.9)

    incident = _keyword_value(text, _INCIDENT_KEYWORDS)
    if incident:
        fields["claim.incident_type"] = _mock_field(incident, 0.86)
    coverage = _keyword_value(text, _COVERAGE_KEYWORDS)
    if coverage:
        fields["policy.coverage_type"] = _mock_field(coverage, 0.8)

    # First line of the document body, not of the prompt: the extractor
    # prefixes a "Document: …" header, and reporting that back as the claim
    # description would be the mock describing the harness rather than the
    # claim.
    _, _, document = text.partition("---")
    first_line = next((ln.strip() for ln in (document or text).splitlines() if ln.strip()), "")
    if first_line:
        fields["claim.description"] = _mock_field(first_line[:300], 0.7)
    return fields


def _mock_claim_verdicts(text: str) -> dict:
    """Support each field only when its value actually appears in the source.

    The verify prompt is `Source text:\n<corpus>\n\nFields:\n- path: 'value'`,
    so the mock can do a genuine (if crude) groundedness check rather than
    rubber-stamping — which means the self-validation stage is exercised for
    real offline, including the confidence halving on a rejected field.
    """
    source, _, listing = text.partition("Fields:")
    verdicts: dict[str, dict] = {}
    for line in listing.splitlines():
        match = re.match(r"\s*-\s*([\w.\[\]]+):\s*(.*)$", line)
        if not match:
            continue
        path, value = match.group(1), match.group(2).strip().strip("'\"")
        supported = bool(value) and value.lower() in source.lower()
        verdicts[path] = {"supported": supported,
                          "note": "" if supported else "value not found in the source text"}
    return verdicts


def _mock_claim_validation(text: str) -> list[dict]:
    """Only ever the two codes the layer is permitted to raise, and only when
    the prompt itself contains a contradiction marker — so the offline path
    exercises both the 'model found something' and 'model found nothing'
    branches without inventing issues on every claim."""
    lowered = text.lower()
    if any(marker in lowered for marker in ("however", "contradict", "actually occurred",
                                            "correction:", "disagree")):
        return [{"code": "CONFLICTING_INFO", "field": "claim.description",
                 "severity": "warning",
                 "message": "the narrative appears to contradict the structured fields"}]
    return []


def _mock_claim_classification(text: str) -> dict:
    amount_match = _AMOUNT_RE.search(text)
    amount = float(amount_match.group(1).replace(",", "")) if amount_match else 0.0
    claim_type = _keyword_value(text, _COVERAGE_KEYWORDS) or "other"
    incident = _keyword_value(text, _INCIDENT_KEYWORDS)
    severity = ("critical" if amount >= 100_000 else "high" if amount >= 25_000
                else "medium" if amount >= 5_000 else "low")
    urgency = "urgent" if incident == "bodily_injury" else "routine"
    return {
        "claim_type": claim_type,
        "severity": severity,
        "urgency": urgency,
        "complexity": "complex" if amount >= 50_000 else "moderate",
        "fraud_indicators": [],
        "fraud_score": 0.0,
        "review_level": "standard",
        "confidence": 0.8,
        "reasoning": (f"Mock triage (llm_provider=mock): read as a {claim_type} claim"
                      + (f" involving {incident}" if incident else "")
                      + f" with an estimated loss of {amount:,.2f}, so severity is "
                      f"{severity} and urgency {urgency}."),
        "evidence": [amount_match.group(0)] if amount_match else [],
    }
