"""Account-login coding-agent connectors: Claude Code, Codex, Copilot.

These surface the local CLI agents in the connector catalog so they are
discoverable and testable from the UI like any other integration. None of
them take an API key — each CLI authenticates with the user's own account
session (`claude login`, `codex login` / the ChatGPT VS Code extension,
`gh auth login` for Copilot) and is reached through the bundled bridge
(`codeforge bridge`, claude_service.js) or the VS Code Claude Bridge.

The runtime implementations live in codeforge.llm.providers (provider names
`bridge`, `codex`, `copilot`); these classes only carry the manifests and the
metadata the Connectors/Agents UI hangs off. Selecting one per agent role is
an AgentProfiles concern (provider + model on the role's profile).
"""

from __future__ import annotations

from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector

# Maps an LLM provider name (Settings.llm_provider or an agent profile's
# provider) to the connector that represents it in the catalog. The bridge
# provider defaults to Claude models, so it counts as Claude Code.
PROVIDER_CONNECTORS = {"bridge": "claude_code", "codex": "codex",
                       "copilot": "copilot"}


@connector(ConnectorManifest(
    "claude_code", "agents", "Claude Code (Claude account login)",
    ("chat", "workflow_agents", "specialists", "streaming"),
    (ConfigField("bridge_url"),)))
class ClaudeCodeAgent:
    """Anthropic's Claude Code CLI via the bridge — `claude login` session."""
    provider = "bridge"


@connector(ConnectorManifest(
    "codex", "agents", "OpenAI Codex (ChatGPT account login)",
    ("chat", "workflow_agents", "specialists"),
    (ConfigField("bridge_url"),)))
class CodexAgent:
    """OpenAI's codex CLI via the bridge — ChatGPT account session."""
    provider = "codex"


@connector(ConnectorManifest(
    "copilot", "agents", "GitHub Copilot (GitHub account login)",
    ("chat",),
    (ConfigField("bridge_url"),)))
class CopilotAgent:
    """GitHub Copilot CLI — GitHub account session. The standalone bridge
    routes Copilot to the VS Code Claude Bridge extension."""
    provider = "copilot"
