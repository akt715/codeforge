"""Flow node types: a declarative spec (palette metadata + config fields) and
an executor per type. Executors receive the rendered config, the run context
(prior node outputs), and the platform services — they never reach around the
composition root. New node types are one `@node(...)` registration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from codeforge.agents.specialists import ROLES


def field(name: str, label: str, kind: str = "text", default: Any = "",
          required: bool = False, help: str = "") -> dict:
    return {"name": name, "label": label, "kind": kind, "default": default,
            "required": required, "help": help}


@dataclass(frozen=True)
class NodeSpec:
    type: str
    title: str
    category: str                 # flow | agent | code | knowledge | connector
    description: str
    fields: tuple[dict, ...] = ()
    gate: bool = False            # pauses the run for human approval


NODE_SPECS: dict[str, NodeSpec] = {}
EXECUTORS: dict[str, Callable] = {}


def node(spec: NodeSpec):
    def deco(fn):
        NODE_SPECS[spec.type] = spec
        EXECUTORS[spec.type] = fn
        return fn
    return deco


def describe_node_types() -> list[dict]:
    """Palette metadata for the designer UI."""
    return [{"type": s.type, "title": s.title, "category": s.category,
             "description": s.description, "fields": list(s.fields), "gate": s.gate}
            for s in NODE_SPECS.values()]


# ---------------- flow control ------------------------------------------------

@node(NodeSpec("start", "Start", "flow",
               "Entry point; its output is the run's input parameters."))
def _start(config, ctx, svc, node_def):
    return dict(ctx.get("start", {}))


@node(NodeSpec("end", "End", "flow",
               "Terminal node; renders the flow's final output.",
               (field("output", "Output", "textarea",
                      help="Template for the run result, e.g. {{code.pr_url}}"),)))
def _end(config, ctx, svc, node_def):
    return {"output": config.get("output", "")}


@node(NodeSpec("approval", "Human approval", "flow",
               "Pauses the run until a human approves or rejects.",
               (field("message", "Message to the approver", "textarea"),), gate=True))
def _approval(config, ctx, svc, node_def):
    # the runner intercepts gate nodes before execution; this runs on approve
    return {"approved": True}


@node(NodeSpec("condition", "Condition", "flow",
               "Compares two values; edges labeled true/false pick the branch.",
               (field("left", "Left value", required=True),
                field("op", "Operator", "select", default="equals",
                      help="equals | not_equals | contains | not_empty | gte | lte"),
                field("right", "Right value"))))
def _condition(config, ctx, svc, node_def):
    left, right = str(config.get("left", "")), str(config.get("right", ""))
    op = config.get("op", "equals")
    if op == "equals":
        result = left == right
    elif op == "not_equals":
        result = left != right
    elif op == "contains":
        result = right in left
    elif op == "not_empty":
        result = bool(left.strip())
    elif op in ("gte", "lte"):
        try:
            l, r = float(left), float(right)
        except ValueError as exc:
            raise ValueError(f"condition {op} needs numeric values, got {left!r}/{right!r}") from exc
        result = l >= r if op == "gte" else l <= r
    else:
        raise ValueError(f"unknown condition operator {op!r}")
    return {"result": result, "left": left, "right": right, "op": op}


@node(NodeSpec("transform", "Transform", "flow",
               "Builds a text from earlier outputs with {{placeholders}}.",
               (field("template", "Template", "textarea", required=True),)))
def _transform(config, ctx, svc, node_def):
    return {"text": config.get("template", "")}


@node(NodeSpec("delay", "Delay", "flow", "Waits a number of seconds (max 300).",
               (field("seconds", "Seconds", "number", default=1),)))
def _delay(config, ctx, svc, node_def):
    seconds = min(max(float(config.get("seconds") or 0), 0), 300)
    time.sleep(seconds)
    return {"slept": seconds}


# ---------------- connectors ---------------------------------------------------

@node(NodeSpec("ticket_fetch", "Fetch ticket", "connector",
               "Reads an issue from the configured tracker (Jira/Linear).",
               (field("key", "Ticket key", required=True,
                      help="e.g. ABC-123 or {{start.ticket_key}}"),)))
def _ticket_fetch(config, ctx, svc, node_def):
    tracker = svc.get_tracker()
    if tracker is None:
        raise RuntimeError("no issue tracker configured (Settings → Connectors)")
    return tracker.get_issue(str(config["key"]))


@node(NodeSpec("ticket_comment", "Comment on ticket", "connector",
               "Writes a comment back to the issue tracker.",
               (field("key", "Ticket key", required=True),
                field("comment", "Comment", "textarea", required=True))))
def _ticket_comment(config, ctx, svc, node_def):
    tracker = svc.get_tracker()
    if tracker is None:
        raise RuntimeError("no issue tracker configured (Settings → Connectors)")
    tracker.add_comment(str(config["key"]), str(config["comment"]))
    return {"ok": True, "key": str(config["key"])}


@node(NodeSpec("notify", "Notify", "connector",
               "Sends a message via every configured notifier (Slack/Teams).",
               (field("title", "Title", required=True),
                field("message", "Message", "textarea"),
                field("url", "Link URL"))))
def _notify(config, ctx, svc, node_def):
    notifiers = svc.get_notifiers()
    sent = [n.name for n in notifiers
            if n.notify(str(config.get("title", "")), str(config.get("message", "")),
                        url=str(config.get("url", "")))]
    return {"sent": len(sent), "notifiers": sent,
            **({} if notifiers else {"note": "no notifiers configured"})}


@node(NodeSpec("webhook", "Webhook", "connector",
               "POSTs a JSON payload to an external URL.",
               (field("url", "URL", required=True),
                field("payload", "JSON payload", "textarea", default="{}"))))
def _webhook(config, ctx, svc, node_def):
    import json as _json
    import httpx
    payload = config.get("payload", "{}")
    body = _json.loads(payload) if isinstance(payload, str) else payload
    resp = httpx.post(str(config["url"]), json=body, timeout=30)
    return {"status": resp.status_code, "ok": resp.status_code < 300}


# ---------------- knowledge & prompts -----------------------------------------

@node(NodeSpec("kb_search", "Search knowledge", "knowledge",
               "Semantic search over the personal/team/org knowledge stores.",
               (field("query", "Query", required=True),
                field("k", "Max results", "number", default=6))))
def _kb_search(config, ctx, svc, node_def):
    query = str(config["query"])
    k = int(config.get("k") or 6)
    return {"hits": svc.knowledge.search(query, k=k),
            "context": svc.knowledge.as_context(query, k=k)}


@node(NodeSpec("kb_save", "Save to knowledge", "knowledge",
               "Writes an entry into a knowledge scope.",
               (field("scope", "Scope", default="org", help="personal | team | org"),
                field("title", "Title", required=True),
                field("content", "Content", "textarea", required=True))))
def _kb_save(config, ctx, svc, node_def):
    entry = svc.knowledge.add(str(config.get("scope") or "org"), str(config["title"]),
                              str(config["content"]), tags=["flow"])
    return {"id": entry["id"], "scope": entry["scope"], "title": entry["title"]}


@node(NodeSpec("prompt", "Run prompt", "knowledge",
               "Renders a prompt-library template and runs it against the LLM.",
               (field("name", "Prompt name", required=True,
                      help="name or id of a prompt in the library"),
                field("variables", "Variables (JSON)", "textarea", default="{}"))))
def _prompt(config, ctx, svc, node_def):
    import json as _json
    ref = str(config["name"])
    try:
        head = svc.prompts.get(ref)
    except KeyError:
        matches = [p for p in svc.prompts.list() if p["name"] == ref]
        if not matches:
            raise KeyError(f"prompt {ref!r} not found in the library") from None
        head = matches[0]
    variables = config.get("variables", "{}")
    if isinstance(variables, str):
        variables = _json.loads(variables or "{}")
    return svc.prompts.test(head["id"], {k: str(v) for k, v in variables.items()})


# ---------------- code ----------------------------------------------------------

@node(NodeSpec("code_search", "Search code", "code",
               "Hybrid graph+vector retrieval over an indexed repository.",
               (field("repo_id", "Repository id", required=True,
                      help="usually {{start.repo_id}}"),
                field("query", "Query", required=True),
                field("k", "Max results", "number", default=8))))
def _code_search(config, ctx, svc, node_def):
    rctx = svc.retriever.retrieve(str(config["repo_id"]), str(config["query"]),
                                  k=int(config.get("k") or 8))
    return {"context": rctx.as_prompt(max_chars=10000), "files": rctx.file_list(),
            "snippets": rctx.snippets[:8]}


@node(NodeSpec("coding_workflow", "Coding workflow", "code",
               "Runs the full plan→edit→validate→review→PR engine.",
               (field("repo_id", "Repository id", required=True),
                field("goal", "Goal", "textarea", required=True),
                field("ticket_text", "Ticket text", "textarea"),
                field("auto_approve", "Auto-approve gates", "bool", default=True,
                      help="off: the run pauses at the engine's own approval gates"),
                field("timeout_s", "Timeout (s)", "number", default=600))))
def _coding_workflow(config, ctx, svc, node_def):
    wf = svc.workflows.create(str(config["repo_id"]), str(config["goal"]),
                              ticket_text=str(config.get("ticket_text", "")))
    auto = config.get("auto_approve", True) in (True, "true", "True", 1, "1")
    deadline = time.time() + float(config.get("timeout_s") or 600)
    approve = {"AWAITING_PLAN_APPROVAL": svc.workflows.approve_plan,
               "AWAITING_DIFF_APPROVAL": svc.workflows.approve_diff,
               "AWAITING_PR_APPROVAL": svc.workflows.approve_pr}
    while time.time() < deadline:
        wf = svc.workflows.get(wf["id"])
        state = wf["state"]
        if state in ("COMPLETED", "REJECTED", "FAILED", "CANCELLED"):
            break
        if state in approve:
            if not auto:
                break                      # leave it gated in the Workflows page
            approve[state](wf["id"])
        time.sleep(0.2)
    else:
        raise RuntimeError(f"coding workflow {wf['id']} timed out in state {wf['state']}")
    if wf["state"] == "FAILED":
        raise RuntimeError(f"coding workflow {wf['id']} failed: {wf.get('error', '')}")
    created = (wf.get("pr") or {}).get("created") or {}
    return {"workflow_id": wf["id"], "state": wf["state"], "branch": wf["branch"],
            "pr_url": created.get("url", ""), "pr_note": created.get("note", ""),
            "summary": (wf.get("plan") or {}).get("summary", "")}


# ---------------- specialist agents --------------------------------------------

def _make_specialist(role: str, title: str, focus: str):
    spec = NodeSpec(
        f"agent.{role}", title, "agent",
        f"{title} assessment — {focus}.",
        (field("subject", "Subject", "textarea", required=True,
               help="what to assess, e.g. {{start.goal}}"),
         field("context", "Context", "textarea",
               help="supporting material, e.g. {{scan.context}}"),
         field("instructions", "Extra instructions", "textarea")))

    @node(spec)
    def _specialist(config, ctx, svc, node_def, _role=role):
        return svc.specialists.run(_role, str(config["subject"]),
                                   context=str(config.get("context", "")),
                                   instructions=str(config.get("instructions", "")))
    return _specialist


for _role, (_title, _focus) in ROLES.items():
    _make_specialist(_role, _title, _focus)
