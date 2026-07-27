"""Built-in LLM providers: Anthropic, OpenAI, Gemini, Ollama (local),
Bridge/Codex (VS Code), local_cli (direct subprocess), Mock (offline)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import uuid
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

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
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

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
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

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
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
        model = settings.llm_model or "llama3.3"
        # a stale claude-* id would 404 against the local model list
        self.model = "llama3.3" if model.startswith("claude-") else model

    def _payload(self, system, messages, max_tokens, temperature, stream):
        return {"model": self.model, "stream": stream,
                "messages": [{"role": "system", "content": system}, *messages],
                "options": {"temperature": temperature, "num_predict": max_tokens}}

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
        def call() -> str:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=self._payload(system, messages, max_tokens, temperature, False),
                timeout=600,   # local inference can be slow on big models
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        return with_retries(call)

    def stream(self, system, messages, max_tokens=4096, temperature=0.2) -> Iterator[str]:
        with httpx.stream(
            "POST", f"{self.base_url}/api/chat",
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

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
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

    def stream(self, system, messages, max_tokens=4096, temperature=0.2) -> Iterator[str]:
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

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
        chunks = list(self.stream(system, messages, max_tokens=max_tokens,
                                   temperature=temperature))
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

    def stream(self, system, messages, max_tokens=4096, temperature=0.2) -> Iterator[str]:
        binary = self._find_binary()
        if not binary:
            raise LLMError("claude CLI not found on PATH. Install it "
                            "(https://claude.com/claude-code) and run `claude login`, "
                            "or install the Claude Code VS Code extension.")
        args = ["-p", "--output-format", "stream-json", "--include-partial-messages",
                "--verbose", "--model", self.model,
                "--disallowed-tools", _DISALLOWED_CLAUDE_TOOLS]
        if system:
            args += ["--system-prompt", system]
        env = ({**os.environ, "CLAUDE_CODE_OAUTH_TOKEN": self.oauth_token}
               if self.oauth_token else None)
        yield from _run_cli_stream_json(binary, args, self._flatten(messages),
                                        env=env)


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

    def stream(self, system, messages, max_tokens=4096, temperature=0.2) -> Iterator[str]:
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
    known_models = ["mock"]

    def __init__(self, settings=None):
        self.settings = settings

    def probe(self) -> str:
        return "ok (mock provider — offline, no external calls)"

    def complete(self, system, messages, max_tokens=4096, temperature=0.2) -> str:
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
        if "TASK:generate" in system:
            marker = "// CodeForge mock change" if any(
                h in user_text for h in (".ts", ".js")) else "# CodeForge mock change"
            current = ""
            if "CURRENT CONTENT" in user_text:
                current = user_text.split("CURRENT CONTENT", 1)[1].split("```", 2)[1]
                current = current.split("\n", 1)[1] if "\n" in current else current
            return f"```\n{current.rstrip()}\n\n{marker}\n```"
        if "TASK:review" in system:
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
        if "TASK:shared-chat" in system:
            # Checked before TASK:chat purely for readability — the markers do
            # not overlap as substrings.
            return ("(mock) From the material shared with me:\n\n"
                    + user_text[:500])
        if "TASK:chat" in system:
            return ("(mock) Based on the retrieved context, here is what I found:\n\n"
                    + user_text[:500])
        return "(mock response)"
