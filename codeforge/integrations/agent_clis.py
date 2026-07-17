"""Account-login coding-agent connectors: Claude Code, Codex, Copilot.

These surface the local CLI agents in the connector catalog so they are
discoverable and testable from the UI like any other integration. None of
them take an API key or a URL to configure — each CLI authenticates with the
user's own account session (`claude login`, `codex login`, `gh auth login`
for Copilot), stored by the CLI itself (e.g. the OS keychain), independent
of any editor. Claude Code and Codex are spawned directly by CodeForge's
backend as a subprocess (codeforge.integrations.local_agents finds the
binary; codeforge.llm.providers.ClaudeLocalProvider/CodexLocalProvider run
it) — no bridge server, no port, nothing to run separately. Copilot has no
standalone CLI story yet, so it still goes through the VS Code Claude Bridge
extension (ConfigField("bridge_url")) until Copilot ships one.

These classes only carry the manifests and the metadata the Connectors/
Agents UI hangs off; provider selection per agent role is an AgentProfiles
concern (provider + model on the role's profile).
"""

from __future__ import annotations

from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector

# Maps an LLM provider name (Settings.llm_provider or an agent profile's
# provider) to the connector that represents it in the catalog.
PROVIDER_CONNECTORS = {"claude_local": "claude_code", "codex_local": "codex",
                       "bridge": "claude_code", "codex": "codex",
                       "copilot": "copilot"}


def _claude_detected() -> bool:
    from codeforge.integrations.local_agents import find_claude_binary
    return find_claude_binary() is not None


def _codex_detected() -> bool:
    from codeforge.integrations.local_agents import find_codex_binary
    return find_codex_binary() is not None


@connector(ConnectorManifest(
    "claude_code", "agents", "Claude Code (Claude account login)",
    ("chat", "workflow_agents", "specialists", "streaming"),
    (), detect=_claude_detected))
class ClaudeCodeAgent:
    """Anthropic's Claude Code CLI, spawned directly — `claude login`
    session (any auth method the CLI supports, e.g. Google-linked accounts).
    """
    provider = "claude_local"


@connector(ConnectorManifest(
    "codex", "agents", "OpenAI Codex (ChatGPT account login)",
    ("chat", "workflow_agents", "specialists"),
    (), detect=_codex_detected))
class CodexAgent:
    """OpenAI's codex CLI, spawned directly — `codex login` (ChatGPT
    account) session."""
    provider = "codex_local"


@connector(ConnectorManifest(
    "copilot", "agents", "GitHub Copilot (GitHub account login)",
    ("chat",),
    (ConfigField("bridge_url", required=False),)))
class CopilotAgent:
    """GitHub Copilot CLI — GitHub account session. No standalone CLI
    invocation yet; routes through the VS Code Claude Bridge extension."""
    provider = "copilot"
