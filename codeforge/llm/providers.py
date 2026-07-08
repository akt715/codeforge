"""Built-in LLM providers: Anthropic, OpenAI, Bridge (VS Code), Mock (offline)."""

from __future__ import annotations

import json

import httpx

from codeforge.llm.base import LLMProvider, register_llm, with_retries


@register_llm("anthropic")
class AnthropicProvider(LLMProvider):
    name = "anthropic"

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


@register_llm("bridge")
class BridgeProvider(LLMProvider):
    """VS Code Claude Bridge: Anthropic Messages shape on localhost, no API key.

    Works with both bridge flavors in this repo — the Claude Code Bridge VS Code
    extension (default port 3999, fulfils requests through the Claude Code
    extension you are signed into) and the standalone claude_bridge.js proxy.
    The extension only reads the LAST user message, so multi-turn conversations
    (e.g. Agent Chat) are flattened into a single transcript prompt first.
    """

    name = "bridge"

    def __init__(self, settings=None):
        self.base_url = (settings.bridge_url or "http://localhost:3999").rstrip("/")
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
            resp.raise_for_status()
            blocks = resp.json().get("content", [])
            return "".join(b["text"] for b in blocks if b.get("type") == "text")
        return with_retries(call)


@register_llm("mock")
class MockProvider(LLMProvider):
    """Deterministic canned responses keyed on prompt markers.

    Lets the entire platform run offline (demos, CI, e2e tests). Each
    agent embeds a `TASK:<kind>` marker in its system prompt; the mock
    switches on it.
    """

    name = "mock"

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
                              "recommendation": "No action required."}],
                "risks": ["Mock provider does not analyze real semantics."]})
        if "TASK:chat" in system:
            return ("(mock) Based on the retrieved context, here is what I found:\n\n"
                    + user_text[:500])
        return "(mock response)"
