"""PR manager: generates PR content (title/description/testing/rollout/
rollback/release notes) and creates the pull request via a GitProvider —
only after explicit user approval, enforced by the orchestrator state
machine."""

from __future__ import annotations

from codeforge.integrations.base import GitProvider
from codeforge.llm.base import LLMProvider

PR_SYSTEM = """TASK:pr
You write excellent pull requests. Given the plan, diff summary, and
validation results, reply with ONLY a JSON object:

{
  "title": "<conventional, <70 chars>",
  "description": "<markdown body: what/why/how>",
  "testing_notes": "<how this was tested / how to test>",
  "rollout_notes": "<deploy considerations>",
  "rollback_notes": "<how to roll back>",
  "release_notes": "<one user-facing line>"
}"""


class PRManager:
    def __init__(self, llm: LLMProvider, git_provider: GitProvider | None):
        self.llm = llm
        self.git_provider = git_provider

    def draft(self, plan: dict, diff: str, validation: dict) -> dict:
        changed = "\n".join(line for line in diff.splitlines()
                            if line.startswith(("+++", "---")))[:3000]
        user = (f"PLAN: {plan.get('summary', '')}\nGOAL: {plan.get('goal', '')}\n"
                f"CHANGED FILES:\n{changed}\n"
                f"VALIDATION PASSED: {validation.get('passed')}\n"
                f"DIFF (truncated):\n```diff\n{diff[:20000]}\n```")
        content = self.llm.complete_json(PR_SYSTEM, [{"role": "user", "content": user}],
                                         max_tokens=3000)
        if not isinstance(content, dict) or "title" not in content:
            content = {"title": plan.get("goal", "CodeForge change")[:70],
                       "description": plan.get("summary", "")}
        for key in ("testing_notes", "rollout_notes", "rollback_notes", "release_notes"):
            content.setdefault(key, "")
        return content

    def create(self, repo_url: str, branch: str, base: str, pr_content: dict) -> dict:
        if self.git_provider is None:
            raise RuntimeError("no git provider configured (set CODEFORGE_GITHUB_TOKEN)")
        body = (
            f"{pr_content['description']}\n\n"
            f"## Testing\n{pr_content['testing_notes']}\n\n"
            f"## Rollout\n{pr_content['rollout_notes']}\n\n"
            f"## Rollback\n{pr_content['rollback_notes']}\n\n"
            f"## Release notes\n{pr_content['release_notes']}\n\n"
            + (f"{pr_content['trust_report']}\n\n" if pr_content.get("trust_report") else "")
            + "---\n*Opened by CodeForge after human approval of plan and diff.*"
        )
        return self.git_provider.create_pull_request(
            repo_url=repo_url, title=pr_content["title"], body=body,
            head_branch=branch, base_branch=base)
