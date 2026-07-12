"""Built-in LLM providers: Anthropic, OpenAI, Gemini, Ollama (local),
Bridge/Codex (VS Code), Mock (offline)."""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from codeforge.llm.base import LLMError, LLMProvider, register_llm, with_retries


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
        if "TASK:chat" in system:
            return ("(mock) Based on the retrieved context, here is what I found:\n\n"
                    + user_text[:500])
        return "(mock response)"
