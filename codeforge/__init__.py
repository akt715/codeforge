"""CodeForge — embeddable coding-agent platform.

Public SDK surface:

    from codeforge import CodingAgent

    agent = CodingAgent()
    repo = agent.ingest("https://github.com/org/repo")
    agent.chat(repo.id, "How does auth work?")
    wf = agent.plan(repo.id, "Fix ticket ABC-123")
    agent.approve_plan(wf.id)
    agent.approve_diff(wf.id)
    agent.raise_pr(wf.id)
"""

from codeforge.sdk import CodingAgent, CodingAgentClient

__version__ = "0.1.0"
__all__ = ["CodingAgent", "CodingAgentClient", "__version__"]
