"""Built-in workflow templates. Installing one copies it into the flow store,
where it becomes an ordinary (editable, versioned) flow definition.

Templates reference run inputs via {{start.<param>}}; `inputs` documents the
parameters each template expects when run.
"""

from __future__ import annotations


def _n(nid: str, ntype: str, label: str, x: int, y: int, **config) -> dict:
    return {"id": nid, "type": ntype, "label": label, "x": x, "y": y, "config": config}


def _e(source: str, target: str, when: str = "") -> dict:
    return {"source": source, "target": target, "when": when}


TEMPLATES: list[dict] = [
    {
        "id": "github-issue-to-pr",
        "name": "GitHub issue → PR",
        "description": "Paste an issue link — the fix is implemented via the "
                       "coding workflow and the team notified when the PR is up. "
                       "Attach repos/docs in the Context section for grounding.",
        "inputs": ["issue_url"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 160),
            _n("issue", "fetch_resource", "Fetch issue", 240, 160,
               url="{{start.issue_url}}"),
            _n("code", "coding_workflow", "Fix & raise PR", 470, 160,
               auto_approve=True),
            _n("notify", "notify", "Notify", 700, 160,
               message="PR ready for {{issue.key}}: {{code.summary}}",
               url="{{code.pr_url}}"),
            _n("end", "end", "Done", 900, 160, output="{{code.pr_url}}"),
        ],
        "edges": [_e("start", "issue"), _e("issue", "code"),
                  _e("code", "notify"), _e("notify", "end")],
    },
    {
        "id": "jira-story-to-pr",
        "name": "Jira story → PR → notify → update Jira",
        "description": "Fetches a ticket, implements it via the coding workflow, "
                       "raises the PR, notifies the team, and comments the PR link "
                       "back on the ticket.",
        "inputs": ["repo_id", "ticket_key"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 200),
            _n("ticket", "fetch_resource", "Fetch story", 240, 200,
               url="{{start.ticket_key}}"),
            _n("code", "coding_workflow", "Implement & raise PR", 460, 200,
               repo_id="{{start.repo_id}}", auto_approve=True),
            _n("notify", "notify", "Notify team", 720, 100,
               message="PR ready for {{ticket.key}}: {{code.summary}} — "
                       "workflow {{code.workflow_id}} finished in state "
                       "{{code.state}}.",
               url="{{code.pr_url}}"),
            _n("comment", "ticket_update", "Update ticket", 720, 300,
               key="{{start.ticket_key}}", action="comment",
               comment="CodeForge implemented this story on branch {{code.branch}}. "
                       "PR: {{code.pr_url}}{{code.pr_note}}"),
            _n("end", "end", "Done", 940, 200, output="{{code.pr_url}}"),
        ],
        "edges": [_e("start", "ticket"), _e("ticket", "code"), _e("code", "notify"),
                  _e("code", "comment"), _e("notify", "end"), _e("comment", "end")],
    },
    {
        "id": "build-feature",
        "name": "Build feature",
        "description": "Grounds the goal in org knowledge, implements it via the "
                       "coding workflow, and notifies when the PR is up.",
        "inputs": ["repo_id", "goal"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 160),
            _n("kb", "kb_search", "Consult knowledge", 240, 160,
               query="{{start.goal}}", k=4),
            _n("code", "coding_workflow", "Implement", 460, 160,
               repo_id="{{start.repo_id}}",
               instructions="RELEVANT KNOWLEDGE:\n{{kb.context}}",
               auto_approve=True),
            _n("notify", "notify", "Notify", 720, 160,
               message="Feature PR ready: {{code.summary}}",
               url="{{code.pr_url}}"),
            _n("end", "end", "Done", 920, 160, output="{{code.pr_url}}"),
        ],
        "edges": [_e("start", "kb"), _e("kb", "code"), _e("code", "notify"),
                  _e("notify", "end")],
    },
    {
        "id": "fix-bug",
        "name": "Fix bug (human-gated)",
        "description": "Implements a bug fix but pauses for human approval before "
                       "the coding workflow starts.",
        "inputs": ["repo_id", "goal"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 160),
            _n("gate", "approval", "Approve fix plan", 240, 160,
               message="Start an automated fix for: {{start.goal}}?"),
            _n("code", "coding_workflow", "Fix & raise PR", 460, 160,
               repo_id="{{start.repo_id}}", auto_approve=True),
            _n("notify", "notify", "Notify", 720, 160,
               message="Bug fix PR ready: {{code.summary}}", url="{{code.pr_url}}"),
            _n("end", "end", "Done", 920, 160, output="{{code.pr_url}}"),
        ],
        "edges": [_e("start", "gate"), _e("gate", "code"), _e("code", "notify"),
                  _e("notify", "end")],
    },
    {
        "id": "code-review-board",
        "name": "Code review board",
        "description": "Architect, Security, and Performance specialists review the "
                       "same subject in parallel; the combined report is saved to "
                       "org knowledge.",
        "inputs": ["repo_id", "goal"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 240),
            _n("scan", "code_search", "Gather code context", 230, 240,
               repo_id="{{start.repo_id}}", query="{{start.goal}}", k=8),
            _n("arch", "agent.architect", "Architect", 450, 80,
               subject="{{start.goal}}", context="{{scan.context}}"),
            _n("sec", "agent.security", "Security", 450, 240,
               subject="{{start.goal}}", context="{{scan.context}}"),
            _n("perf", "agent.performance", "Performance", 450, 400,
               subject="{{start.goal}}", context="{{scan.context}}"),
            _n("combine", "transform", "Combine reports", 680, 240,
               template="# Review board: {{start.goal}}\n\n"
                        "## Architect ({{arch.verdict}})\n{{arch.summary}}\n\n"
                        "## Security ({{sec.verdict}})\n{{sec.summary}}\n\n"
                        "## Performance ({{perf.verdict}})\n{{perf.summary}}"),
            _n("save", "kb_save", "Save to org knowledge", 890, 240,
               scope="org", title="Review board: {{start.goal}}",
               content="{{combine.text}}"),
            _n("end", "end", "Done", 1080, 240, output="{{combine.text}}"),
        ],
        "edges": [_e("start", "scan"), _e("scan", "arch"), _e("scan", "sec"),
                  _e("scan", "perf"), _e("arch", "combine"), _e("sec", "combine"),
                  _e("perf", "combine"), _e("combine", "save"), _e("save", "end")],
    },
    {
        "id": "security-review",
        "name": "Security review",
        "description": "Security specialist assesses a change; a human signs off "
                       "before the verdict is announced.",
        "inputs": ["repo_id", "goal"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 160),
            _n("scan", "code_search", "Gather code context", 240, 160,
               repo_id="{{start.repo_id}}", query="{{start.goal}}", k=8),
            _n("sec", "agent.security", "Security assessment", 460, 160,
               subject="{{start.goal}}", context="{{scan.context}}"),
            _n("gate", "approval", "Sign off", 680, 160,
               message="Security verdict: {{sec.verdict}} — {{sec.summary}}"),
            _n("notify", "notify", "Announce", 880, 160,
               title="Security review: {{sec.verdict}}", message="{{sec.summary}}"),
            _n("end", "end", "Done", 1080, 160, output="{{sec.verdict}}"),
        ],
        "edges": [_e("start", "scan"), _e("scan", "sec"), _e("sec", "gate"),
                  _e("gate", "notify"), _e("notify", "end")],
    },
    {
        "id": "release-readiness",
        "name": "Release readiness check",
        "description": "Release and DevOps specialists assess a release; the flow "
                       "branches on the release verdict.",
        "inputs": ["goal"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 200),
            _n("rel", "agent.release", "Release manager", 240, 120,
               subject="{{start.goal}}"),
            _n("ops", "agent.devops", "DevOps", 240, 280,
               subject="{{start.goal}}"),
            _n("ok", "condition", "Ready?", 470, 200,
               left="{{rel.verdict}}", op="equals", right="approve"),
            _n("go", "notify", "Announce go", 690, 120,
               title="Release GO: {{start.goal}}",
               message="Release: {{rel.summary}}\nOps: {{ops.summary}}"),
            _n("hold", "notify", "Announce hold", 690, 280,
               title="Release HOLD: {{start.goal}}",
               message="Release verdict {{rel.verdict}}: {{rel.summary}}"),
            _n("end", "end", "Done", 900, 200, output="{{rel.verdict}}"),
        ],
        "edges": [_e("start", "rel"), _e("start", "ops"), _e("rel", "ok"),
                  _e("ops", "ok"), _e("ok", "go", when="true"),
                  _e("ok", "hold", when="false"), _e("go", "end"), _e("hold", "end")],
    },
    {
        "id": "knowledge-refresh",
        "name": "Keep documents fresh",
        "description": "Re-pulls a document connector into a knowledge scope and "
                       "reports what changed. Put this on a weekly schedule so "
                       "answers keep matching the current documents instead of "
                       "the versions indexed at onboarding.",
        "inputs": ["connector", "scope"],
        "nodes": [
            _n("start", "start", "Inputs", 40, 160),
            _n("sync", "kb_sync", "Sync documents", 260, 160,
               connector="{{start.connector}}", scope="{{start.scope}}",
               fail_on_empty="yes"),
            # Only worth an inbox entry when something actually moved; an
            # unchanged corpus is the normal weekly outcome and mailing it
            # every time trains the client to ignore the notification.
            _n("changed", "condition", "Anything change?", 480, 160,
               left="{{sync.changed}}", op="gte", right="1"),
            _n("notify", "notify", "Report changes", 700, 100,
               title="Knowledge base updated: {{sync.connector}}",
               message="Synced {{sync.fetched}} document(s) into "
                       "{{sync.scope}} — {{sync.added}} new, "
                       "{{sync.updated}} updated, {{sync.unchanged}} unchanged."),
            _n("end", "end", "Done", 920, 160,
               output="{{sync.added}} added / {{sync.updated}} updated"),
        ],
        "edges": [_e("start", "sync"), _e("sync", "changed"),
                  _e("changed", "notify", when="true"),
                  _e("changed", "end", when="false"), _e("notify", "end")],
    },
]


def list_templates() -> list[dict]:
    return [{k: t[k] for k in ("id", "name", "description", "inputs")}
            | {"node_count": len(t["nodes"])} for t in TEMPLATES]


def get_template(template_id: str) -> dict:
    for t in TEMPLATES:
        if t["id"] == template_id:
            return t
    raise KeyError(f"unknown template {template_id!r}")


def install_template(flows, template_id: str) -> dict:
    """Copy a template into the flow store as a new editable definition."""
    t = get_template(template_id)
    return flows.create(t["name"], t["nodes"], t["edges"],
                        description=t["description"], tags=["template", t["id"]])
