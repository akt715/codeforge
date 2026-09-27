"""Flow node types: a declarative spec (palette metadata + config fields) and
an executor per type. Executors receive the rendered config, the run context
(prior node outputs), and the platform services — they never reach around the
composition root. New node types are one `@node(...)` registration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from codeforge.agents.specialists import (ROLE_GUIDES, ROLE_TOOLS, ROLES,
                                          SPECIALIST_SYSTEM)


def field(name: str, label: str, kind: str = "text", default: Any = "",
          required: bool = False, help: str = "",
          options: list | None = None, advanced: bool = False,
          show_when: dict | None = None, source: str = "") -> dict:
    """One designer config field. `options` makes a select a real dropdown;
    `advanced` tucks the field under Advanced settings regardless of
    `required`; `show_when` ({other_field: value}) hides the field until the
    sibling field holds that value; `source` names a platform collection
    ("repos", "prompts", "notify_channels") the UI offers as choices."""
    return {"name": name, "label": label, "kind": kind, "default": default,
            "required": required, "help": help, "options": options or [],
            "advanced": advanced, "show_when": show_when or {},
            "source": source}


@dataclass(frozen=True)
class NodeSpec:
    type: str
    title: str
    category: str                 # flow | agent | code | knowledge | connector
    description: str
    fields: tuple[dict, ...] = ()
    gate: bool = False            # pauses the run for human approval
    hidden: bool = False          # executable (old flows/API) but off the palette
    consumes_context: bool = False  # receives the flow's Context section sources
    agent: dict | None = None     # capability-card metadata for agent shapes


NODE_SPECS: dict[str, NodeSpec] = {}
EXECUTORS: dict[str, Callable] = {}


def node(spec: NodeSpec):
    def deco(fn):
        NODE_SPECS[spec.type] = spec
        EXECUTORS[spec.type] = fn
        return fn
    return deco


# Reliability knobs the ENGINE honors on any node whose work can transiently
# fail (network, LLM, CI). Appended in the palette metadata rather than on
# each NodeSpec so every current and future node in these categories gets
# them without re-declaring; pure flow-control nodes (condition, transform,
# delay, gates) have nothing worth retrying.
_RETRYABLE_CATEGORIES = {"connector", "agent", "knowledge", "code"}
_RELIABILITY_FIELDS = (
    field("retries", "Retries", advanced=True,
          help="re-run this step up to N extra times if it fails "
               "(0 = fail the run on first error)"),
    field("retry_delay_s", "Retry delay (s)", advanced=True,
          help="seconds to wait between attempts (default 5)"),
)


def describe_node_types() -> list[dict]:
    """Palette metadata for the designer UI. Hidden specs (shapes merged into
    a successor) are included so flows saved against them stay editable, but
    the designer keeps them off the palette."""
    return [{"type": s.type, "title": s.title, "category": s.category,
             "description": s.description,
             "fields": list(s.fields) + (list(_RELIABILITY_FIELDS)
                                         if s.category in _RETRYABLE_CATEGORIES
                                         and not s.gate else []),
             "gate": s.gate, "hidden": s.hidden,
             "consumes_context": s.consumes_context,
             **({"agent": s.agent} if s.agent else {})}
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
                      options=["equals", "not_equals", "contains",
                               "not_empty", "gte", "lte"]),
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

def _ticket_key(value) -> str:
    """A bare key passes through; a pasted tracker URL (…/browse/ABC-123,
    linear.app/…/issue/ENG-42/…) yields its key."""
    from codeforge.resolver import extract_ticket_key
    raw = str(value)
    return (extract_ticket_key(raw) or raw) if "://" in raw else raw


def _tracker(svc):
    tracker = svc.get_tracker()
    if tracker is None:
        raise RuntimeError("no issue tracker configured (Settings → Connectors)")
    return tracker


# Superseded by fetch_resource (auto-detects tickets vs GitHub issues/PRs);
# hidden but executable so flows saved against it keep running.
@node(NodeSpec("ticket_fetch", "Fetch ticket", "connector",
               "Reads an issue from the configured tracker (Jira/Linear).",
               (field("key", "Ticket key or URL", required=True,
                      help="e.g. ABC-123, a pasted issue URL, or "
                           "{{start.ticket_key}}"),), hidden=True))
def _ticket_fetch(config, ctx, svc, node_def):
    return _tracker(svc).get_issue(_ticket_key(config["key"]))


@node(NodeSpec("ticket_update", "Update ticket", "connector",
               "Comments on a tracker issue, edits its fields, or moves its "
               "status — pick the action.",
               (field("key", "Ticket key or URL", required=True),
                field("action", "Action", "select", default="comment",
                      options=["comment", "edit_fields", "change_status"]),
                field("comment", "Comment", "textarea", required=True,
                      show_when={"action": "comment"}),
                field("fields", "Fields (JSON)", "textarea", required=True,
                      show_when={"action": "edit_fields"},
                      help='e.g. {"title": "New summary", '
                           '"description": "{{code.summary}}"}'),
                field("transition", "New status", required=True,
                      show_when={"action": "change_status"},
                      help="name or id — e.g. Done, In Progress, Resolved"),
                field("status_note", "Note", "textarea",
                      show_when={"action": "change_status"},
                      help="optional comment added with the status change"))))
def _ticket_update(config, ctx, svc, node_def):
    import json as _json
    tracker = _tracker(svc)
    key = _ticket_key(config["key"])
    # flows saved before the action selector existed carry only the payload
    # field — infer what they meant rather than defaulting blindly
    action = str(config.get("action") or "")
    if not action:
        action = ("edit_fields" if config.get("fields")
                  else "change_status" if config.get("transition") else "comment")
    if action == "comment":
        tracker.add_comment(key, str(config["comment"]))
        return {"ok": True, "key": key, "action": action}
    if action == "edit_fields":
        fields = config.get("fields", "{}")
        if isinstance(fields, str):
            fields = _json.loads(fields or "{}")
        if not isinstance(fields, dict) or not fields:
            raise ValueError("fields must be a non-empty JSON object")
        return tracker.update_issue(key, fields)
    if action == "change_status":
        return tracker.transition_issue(key, str(config["transition"]),
                                        comment=str(config.get("status_note", "")))
    raise ValueError(f"unknown ticket action {action!r}")


# Folded into ticket_update's action selector; hidden for saved flows.
@node(NodeSpec("ticket_comment", "Comment on ticket", "connector",
               "Writes a comment back to the issue tracker.",
               (field("key", "Ticket key or URL", required=True),
                field("comment", "Comment", "textarea", required=True)),
               hidden=True))
def _ticket_comment(config, ctx, svc, node_def):
    key = _ticket_key(config["key"])
    _tracker(svc).add_comment(key, str(config["comment"]))
    return {"ok": True, "key": key}


@node(NodeSpec("ticket_transition", "Transition ticket", "connector",
               "Moves the issue to a new status (e.g. In Progress → Done).",
               (field("key", "Ticket key or URL", required=True),
                field("transition", "Target status / transition", required=True),
                field("comment", "Comment", "textarea")), hidden=True))
def _ticket_transition(config, ctx, svc, node_def):
    key = _ticket_key(config["key"])
    return _tracker(svc).transition_issue(key, str(config["transition"]),
                                          comment=str(config.get("comment", "")))


def _cicd(svc):
    provider = svc.get_cicd()
    if provider is None:
        raise RuntimeError("no CI/CD provider configured (Settings → Connectors)")
    return provider


def _repo_url(svc, repo_ref: str) -> str:
    """Remote URL for a repo reference; a pasted URL passes through."""
    if not repo_ref:
        return ""
    if "://" in repo_ref and "github.com" in repo_ref:
        return repo_ref
    if svc.resolver is not None:
        repo = svc.resolver.repo_reference(repo_ref)
        if repo and repo.get("url"):
            return repo["url"]
    if svc.get_repo is not None:
        try:
            return svc.get_repo(repo_ref).get("url", "")
        except Exception:  # noqa: BLE001 — unknown ref falls through as-is
            pass
    return repo_ref


def _poll_ci(provider, run_id: str, repo_url: str, timeout_s: float,
             interval_s: float) -> dict:
    interval = min(max(interval_s, 1), 120)
    deadline = time.time() + timeout_s
    while True:
        status = provider.run_status(run_id, repo_url=repo_url)
        if status.get("status") == "completed" or status.get("result"):
            status["result"] = status.get("result") or "unknown"
            return status
        if time.time() >= deadline:
            raise RuntimeError(f"CI run {run_id} timed out "
                               f"(last status: {status.get('status', '?')})")
        time.sleep(interval)


@node(NodeSpec("ci_trigger", "Run CI pipeline", "connector",
               "Starts a CI/CD run (GitHub Actions workflow or Jenkins job) "
               "and, by default, waits for it — `result` (success/failure) "
               "drives labeled edges, the build gate.",
               (field("pipeline", "Pipeline", required=True,
                      help="workflow file (ci.yml) for GitHub Actions, "
                           "job name for Jenkins"),
                field("wait", "Wait for completion", "bool", default=True,
                      help="off: the node returns immediately with the run id"),
                field("repo_id", "Repository", advanced=True,
                      help="required for GitHub Actions — blank uses "
                           "start.repo_id or the repo in the flow's Context "
                           "section"),
                field("ref", "Git ref", default="main", advanced=True,
                      help="branch/tag to run against, e.g. {{code.branch}}"),
                field("inputs", "Inputs (JSON)", "textarea", default="{}",
                      advanced=True),
                field("timeout_s", "Timeout (s)", "number", default=1800,
                      advanced=True))))
def _ci_trigger(config, ctx, svc, node_def):
    import json as _json
    inputs = config.get("inputs", "{}")
    if isinstance(inputs, str):
        inputs = _json.loads(inputs or "{}")
    provider = _cicd(svc)
    repo_url = _repo_url(svc, _node_repo_ref_optional(config, ctx))
    run = provider.trigger(str(config["pipeline"]),
                           ref=str(config.get("ref", "") or ""),
                           inputs={k: str(v) for k, v in inputs.items()},
                           repo_url=repo_url)
    if config.get("wait", True) not in (True, "true", "True", 1, "1"):
        return run
    return _poll_ci(provider, str(run["run_id"]), repo_url,
                    float(config.get("timeout_s") or 1800), 10)


# Folded into Run CI pipeline's "wait" toggle; hidden for saved flows and for
# the advanced pattern of gating on a run triggered elsewhere.
@node(NodeSpec("ci_wait", "Wait for CI run", "connector",
               "Polls a CI/CD run to completion; its `result` "
               "(success/failure) drives labeled edges — the build gate.",
               (field("run_id", "Run id", required=True),
                field("repo_id", "Repository"),
                field("timeout_s", "Timeout (s)", "number", default=1800),
                field("interval_s", "Poll interval (s)", "number", default=10)),
               hidden=True))
def _ci_wait(config, ctx, svc, node_def):
    return _poll_ci(_cicd(svc), str(config["run_id"]),
                    _repo_url(svc, _node_repo_ref_optional(config, ctx)),
                    float(config.get("timeout_s") or 1800),
                    float(config.get("interval_s") or 10))


def _repo_id(svc, value) -> str:
    """Repo id for a pasted reference: an id passes through; a remote URL or
    repo name resolves to the registered repository."""
    ref = str(value)
    if svc.resolver is not None:
        repo = svc.resolver.find_repo(ref)
        if repo:
            return repo["id"]
    return ref


def _node_repo_ref_optional(config, ctx) -> str:
    """Target repository for a node, same fallback order as _node_repo_ref
    (shape field -> start.repo_id -> flow Context's first repo) but returns
    '' instead of raising when none is set — for nodes where a repo is only
    conditionally required (e.g. ci_trigger's Jenkins path needs none)."""
    ref = str(config.get("repo_id") or "").strip()
    if ref:
        return ref
    ref = str((ctx or {}).get("start", {}).get("repo_id") or "").strip()
    if ref:
        return ref
    for s in (ctx or {}).get("flow", {}).get("context_sources", []):
        if s.get("kind") == "repo" and s.get("ref"):
            return str(s["ref"])
    return ""


def _node_repo_ref(config, ctx) -> str:
    """Target repository for a node. The shape's own repo_id is optional —
    when blank, fall back to the run input (start.repo_id), then to the
    first repo attached to the flow's Context section, so shapes need no
    repo configuration when the flow already says which repo it is about."""
    ref = _node_repo_ref_optional(config, ctx)
    if ref:
        return ref
    raise ValueError(
        "no repository: set the node's Repository field, pass a repo_id "
        "run input, or attach a repo to the flow's Context section")


def _github(svc, repo_ref: str) -> tuple[dict, object]:
    gh = svc.get_github()
    if gh is None:
        raise RuntimeError("GitHub is not configured (Settings → Connectors)")
    # A pasted URL works even for unregistered repos (issue browsing only
    # needs the remote); ids/names go through the registered-repo lookup.
    repo = svc.resolver.repo_reference(repo_ref) if svc.resolver is not None else None
    if repo is None:
        if svc.get_repo is None:
            raise RuntimeError("repository lookup unavailable")
        repo = svc.get_repo(repo_ref)
    if not repo.get("url"):
        raise RuntimeError(f"repository {repo_ref} has no remote URL")
    return repo, gh


@node(NodeSpec("github_issues", "List GitHub issues", "connector",
               "Lists issues from the repository's GitHub remote.",
               (field("state", "State", "select", default="open",
                      options=["open", "closed", "all"]),
                field("labels", "Labels", help="comma-separated label filter"),
                field("repo_id", "Repository", advanced=True,
                      help="blank uses start.repo_id or the repo in the "
                           "flow's Context section"),
                field("limit", "Max issues", "number", default=20,
                      advanced=True))))
def _github_issues(config, ctx, svc, node_def):
    repo, gh = _github(svc, _node_repo_ref(config, ctx))
    issues = gh.list_issues(repo["url"], state=str(config.get("state") or "open"),
                            labels=str(config.get("labels") or ""),
                            limit=int(config.get("limit") or 20))
    return {"issues": issues, "count": len(issues)}


# Superseded by fetch_resource; hidden but executable for saved flows.
@node(NodeSpec("github_issue_fetch", "Fetch GitHub issue", "connector",
               "Reads one GitHub issue; feed its title/description into a "
               "coding workflow to fix it.",
               (field("repo_id", "Repository"),
                field("number", "Issue number or URL", required=True)),
               hidden=True))
def _github_issue_fetch(config, ctx, svc, node_def):
    from codeforge.resolver import parse_github_issue
    repo_ref, raw = str(config.get("repo_id", "")), str(config["number"])
    parsed = parse_github_issue(raw) if "://" in raw else None
    if parsed:
        repo_ref, number = repo_ref or parsed[0], parsed[1]
    else:
        number = int(raw)
    repo, gh = _github(svc, repo_ref)
    issue = gh.get_issue(repo["url"], number)
    if not issue.get("title"):
        raise RuntimeError(f"issue #{number} not found or inaccessible")
    return issue


@node(NodeSpec("fetch_resource", "Fetch issue / PR", "connector",
               "One shape for anything work starts from: paste a GitHub "
               "issue or PR URL, a tracker key (ABC-123), or a repository "
               "link — the type is detected and every relevant detail "
               "fetched automatically.",
               (field("url", "URL or key", required=True,
                      help="GitHub issue/PR link, Jira/Linear key or link, "
                           "or a repository URL — e.g. {{start.resource}}"),
                field("instructions", "Additional instructions", "textarea",
                      help="optional guidance passed to downstream shapes "
                           "alongside the fetched details"))))
def _fetch_resource(config, ctx, svc, node_def):
    """Auto-detecting fetch. Output always carries `resource` (issue | pr |
    ticket | repo), `title`, `description`, and `url`, so downstream shapes
    (coding workflow, agents) can consume it without caring which kind it was."""
    from codeforge.resolver import extract_ticket_key, parse_github_issue, parse_repo_url
    raw = str(config["url"]).strip()
    instructions = str(config.get("instructions", "")).strip()
    if not raw:
        raise ValueError("paste an issue/PR/ticket URL or key, or a repo link")

    out: dict
    gh_ref = parse_github_issue(raw)
    ticket_key = extract_ticket_key(raw)
    if gh_ref:
        repo_url, number = gh_ref
        repo, gh = _github(svc, repo_url)
        is_pr = "/pull/" in raw
        if is_pr and hasattr(gh, "get_pull_request"):
            out = gh.get_pull_request(repo["url"], number)
        else:
            out = gh.get_issue(repo["url"], number)
        if not out.get("title"):
            raise RuntimeError(f"#{number} not found or inaccessible")
        out["resource"] = "pr" if is_pr else "issue"
        out["repo_id"] = repo.get("id", "")
    elif ticket_key:
        out = _tracker(svc).get_issue(ticket_key)
        out["resource"] = "ticket"
    elif parse_repo_url(raw):
        repo = svc.resolver.repo_reference(raw) if svc.resolver is not None else None
        if repo is None:
            raise RuntimeError(f"repository {raw} is not registered — paste it "
                               "into the flow's Context section first")
        out = {"resource": "repo", "repo_id": repo.get("id", ""),
               "title": repo.get("name", raw), "description": "",
               "url": repo.get("url", raw)}
    else:
        raise ValueError(
            f"could not detect a resource in {raw!r} — expected a GitHub "
            "issue/PR URL, a ticket key like ABC-123, or a repository link")
    out["instructions"] = instructions
    return out


def _report_link_url(svc) -> str:
    """Signed 30-day link to THIS run's client-facing HTML report — the same
    page opened by the Report button and the deliver=True scheduler path
    (both go through the API's report/link endpoint; this reproduces it
    in-process). '' if the run id or signer isn't available (e.g. a manual
    node.run() call outside a real flow run, or no public_base_url set)."""
    from codeforge.flows.engine import current_run_id
    from codeforge.flows.report import REPORT_CLAIM
    run_id = current_run_id()
    if not run_id or svc.approval_tokens is None or svc.public_url is None:
        return ""
    token = svc.approval_tokens.sign(run_id, REPORT_CLAIM, ttl_s=30 * 24 * 3600)
    return svc.public_url(f"/api/reports/{token}")


@node(NodeSpec("notify", "Notify", "connector",
               "Sends a message through a configured communication provider "
               "(Slack, Teams, Google Chat, email) — no webhook URLs to paste.",
               (field("channel", "Send via", "select", default="all",
                      source="notify_channels",
                      options=["all", "slack", "teams", "google_chat", "email"],
                      help="providers are configured once under Settings → "
                           "Connectors"),
                field("message", "Message", "textarea", required=True),
                field("title", "Title", advanced=True,
                      help="blank uses the first line of the message"),
                field("url", "Link URL", advanced=True,
                      help="optional link attached to the notification; "
                           "ignored if Attach report link is on"),
                field("report_link", "Attach report link", "bool", default=False,
                      advanced=True,
                      help="attach a signed 30-day link to THIS run's client-"
                           "facing HTML report (findings, verdict, cost) — the "
                           "same page the Report button opens, not the plain "
                           "text in Message above"))))
def _notify(config, ctx, svc, node_def):
    channel = str(config.get("channel") or "all")
    message = str(config.get("message", ""))
    title = str(config.get("title", "")).strip()
    if not title:
        lines = message.strip().splitlines()
        title = lines[0][:120] if lines else "Workflow notification"
    url = str(config.get("url", ""))
    if config.get("report_link"):
        url = _report_link_url(svc) or url
    notifiers = svc.get_notifiers()
    if channel != "all":
        notifiers = [n for n in notifiers if n.name == channel]
        if not notifiers:
            raise RuntimeError(f"notifier '{channel}' is not configured "
                               "(Settings → Connectors)")
    sent, failed = [], []
    for n in notifiers:
        if n.notify(title, message, url=url):
            sent.append(n.name)
        else:
            failed.append({"notifier": n.name,
                           "error": getattr(n, "last_error", "") or "send failed"})
    # A specifically-requested channel that failed to deliver is a node
    # failure, not a quiet {"sent": 0} — the whole point of channel=email is
    # that the mail arrives, and the SMTP/webhook error must reach the run.
    if channel != "all" and not sent:
        raise RuntimeError(
            f"{channel} notification failed: {failed[0]['error']}" if failed
            else f"{channel} notification failed")
    return {"sent": len(sent), "notifiers": sent,
            **({"failed": failed} if failed else {}),
            **({} if notifiers else {"note": "no notifiers configured"})}


@node(NodeSpec("webhook", "Webhook", "connector",
               "Calls an external system: POSTs a JSON payload to a URL. For "
               "team notifications use Notify instead.",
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

def _parse_context_sources(config, svc, ctx=None) -> list[dict]:
    """Attached context sources for a node: the workflow's Context section
    first, then a saved preset (context_config_id), then an inline JSON list.
    Duplicate (kind, ref) pairs collapse to the most specific entry — node
    config overrides preset overrides workflow context.

    context_config_id / sources are intentionally NOT declared as designer
    fields on any node spec (the flow's Context section replaced them as the
    primary UI) but stay supported here for API/template callers that still
    pass them explicitly — e.g. {{...}} binding a preset per-run. Removing
    them would break that path silently."""
    import json as _json
    sources: list[dict] = list((ctx or {}).get("flow", {}).get("context_sources", []))
    config_id = str(config.get("context_config_id") or "").strip()
    if config_id:
        if svc.context_configs is None:
            raise RuntimeError("context configs service unavailable")
        sources.extend(svc.context_configs.get(config_id)["sources"])
    inline = config.get("sources", "")
    if isinstance(inline, str):
        inline = _json.loads(inline) if inline.strip() else []
    if not isinstance(inline, list):
        raise ValueError("sources must be a JSON list of context-source objects")
    sources.extend(inline)
    merged = {(s.get("kind"), s.get("ref")): s for s in sources}
    return list(merged.values())


# Removed from the palette: the flow's Context section (bottom panel) is THE
# way to attach context, and context-consuming shapes receive it implicitly —
# a standalone gather step duplicated that. Hidden but executable for flows
# saved against it.
@node(NodeSpec("context_gather", "Gather context", "knowledge",
               "Hybrid retrieval across the repo plus the flow's Context "
               "section — superseded by implicit context delivery.",
               (field("repo_id", "Repository"),
                field("query", "Query", required=True),
                field("k", "Max results", "number", default=10)),
               hidden=True, consumes_context=True))
def _context_gather(config, ctx, svc, node_def):
    if svc.context_aggregator is None:
        raise RuntimeError("context aggregator unavailable")
    sources = _parse_context_sources(config, svc, ctx)
    actx = svc.context_aggregator.gather(_repo_id(svc, _node_repo_ref(config, ctx)),
                                         str(config["query"]),
                                         sources, k=int(config.get("k") or 10))
    return {"context": actx.as_prompt(max_chars=10000), "files": actx.file_list(),
            "sources_consulted": actx.sources_consulted,
            "confidence": actx.confidence}


@node(NodeSpec("kb_search", "Search knowledge", "knowledge",
               "Semantic search over the personal/team/org knowledge stores.",
               (field("query", "Query", required=True),
                field("k", "Max results", "number", default=6, advanced=True))))
def _kb_search(config, ctx, svc, node_def):
    query = str(config["query"])
    k = int(config.get("k") or 6)
    return {"hits": svc.knowledge.search(query, k=k),
            "context": svc.knowledge.as_context(query, k=k)}


@node(NodeSpec("kb_save", "Save to knowledge", "knowledge",
               "Writes an entry into a knowledge scope.",
               (field("title", "Title", required=True),
                field("content", "Content", "textarea", required=True),
                field("scope", "Scope", "select", default="org",
                      options=["personal", "team", "org"]))))
def _kb_save(config, ctx, svc, node_def):
    entry = svc.knowledge.add(str(config.get("scope") or "org"), str(config["title"]),
                              str(config["content"]), tags=["flow"])
    return {"id": entry["id"], "scope": entry["scope"], "title": entry["title"]}


@node(NodeSpec("kb_sync", "Sync documents", "knowledge",
               "Re-pulls a document connector into a knowledge scope. Put this on "
               "a schedule so answers keep matching the current documents.",
               (field("connector", "Connector", required=True,
                      source="doc_connectors",
                      help="a configured document connector, e.g. confluence"),
                field("scope", "Scope", "select", default="org",
                      options=["personal", "team", "org"]),
                field("options", "Fetch options (JSON)", "textarea", default="{}",
                      advanced=True,
                      help="passed to the connector, e.g. "
                           '{"space_key": "ENG"} — {} uses its configured defaults'),
                field("fail_on_empty", "Fail if nothing was returned", "select",
                      default="no", options=["no", "yes"], advanced=True,
                      help="treat a zero-document fetch as a failure so a broken "
                           "credential surfaces instead of passing quietly"))))
def _kb_sync(config, ctx, svc, node_def):
    """Deliberately reports `added`/`updated`/`unchanged` separately.

    A sync that returns 200 documents and updates none is the normal healthy
    case, but it is indistinguishable from a broken one unless the counts are
    visible — and "the assistant is answering from last quarter's policy" is
    the failure this node exists to prevent.
    """
    import json as _json

    name = str(config["connector"]).strip()
    connectors = list(svc.get_doc_connectors() if svc.get_doc_connectors else [])
    conn = next((d for d in connectors if d.name == name), None)
    if conn is None:
        available = ", ".join(sorted(d.name for d in connectors)) or "none"
        raise RuntimeError(
            f"document connector '{name}' is not configured or is disabled by "
            f"policy (available: {available})")

    raw = config.get("options") or "{}"
    try:
        options = _json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"fetch options must be a JSON object: {exc}") from exc
    if not isinstance(options, dict):
        raise RuntimeError("fetch options must be a JSON object")

    docs = conn.fetch(**options)
    scope = str(config.get("scope") or "org")
    result = svc.knowledge.sync_documents(scope, docs, connector=name)
    fetched = len(docs)
    if fetched == 0 and str(config.get("fail_on_empty") or "no") == "yes":
        raise RuntimeError(
            f"{name} returned no documents — check its credentials and scope")
    added, updated = result.get("added", 0), result.get("updated", 0)
    return {"connector": name, "scope": scope, "fetched": fetched,
            "added": added, "updated": updated,
            "unchanged": result.get("unchanged", 0),
            "skipped": result.get("skipped", 0),
            # Pre-summed because the condition node compares two values and has
            # no arithmetic — without this, "did anything change?" is not
            # expressible in a flow.
            "changed": added + updated,
            "result": "success" if fetched else "empty"}


@node(NodeSpec("prompt", "Run prompt", "knowledge",
               "Renders a prompt-library template and runs it against the LLM.",
               (field("name", "Prompt", required=True, source="prompts",
                      help="pick from the prompt library"),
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
               (field("query", "Query", required=True),
                field("repo_id", "Repository", advanced=True,
                      help="blank uses start.repo_id or the repo in the "
                           "flow's Context section"),
                field("k", "Max results", "number", default=8, advanced=True))))
def _code_search(config, ctx, svc, node_def):
    rctx = svc.retriever.retrieve(_repo_id(svc, _node_repo_ref(config, ctx)), str(config["query"]),
                                  k=int(config.get("k") or 8))
    return {"context": rctx.as_prompt(max_chars=10000), "files": rctx.file_list(),
            "snippets": rctx.snippets[:8]}


@node(NodeSpec("repo_map", "Repository map", "code",
               "Whole-repo architecture digest from the code graph: EVERY "
               "indexed file and dependency edge aggregated to package level "
               "— sizes, cross-package dependencies, hotspots, cycles. "
               "Structural coverage is total; pair with agent tools for "
               "line-level drill-down.",
               (field("repo_id", "Repository", advanced=True,
                      help="blank uses start.repo_id or the repo in the "
                           "flow's Context section"),
                field("depth", "Package depth", "number", default=2, advanced=True,
                      help="directory levels that define a package (2 = "
                           "'src/utils'; raise for monorepos with deep trees"))))
def _repo_map(config, ctx, svc, node_def):
    from codeforge.graph.repomap import build_repo_map, render_repo_map
    repo_id = _repo_id(svc, _node_repo_ref(config, ctx))
    m = build_repo_map(svc.retriever.graph, repo_id,
                       depth=int(config.get("depth") or 2))
    return {"map": render_repo_map(m), **m["coverage"],
            "packages": len(m["packages"]),
            "cycles": len(m["package_cycles"])}


def _derive_objective(config, ctx) -> tuple[str, str]:
    """(goal, ticket_text) for the coding engine — there is no Goal field to
    type. Precedence: explicit config values (API/legacy flows) → the nearest
    upstream fetched issue/PR/ticket output → the run's goal input → this
    shape's own Additional instructions."""
    goal = str(config.get("goal", "")).strip()
    ticket = str(config.get("ticket_text", "")).strip()
    instructions = str(config.get("instructions", "")).strip()
    if not goal or not ticket:
        resource = None
        for key, value in (ctx or {}).items():
            if key in ("start", "flow"):
                continue
            # a fetched work item: fetch_resource / ticket_fetch /
            # github_issue_fetch outputs all carry title+description; plain
            # repo references carry no work description and are skipped
            if isinstance(value, dict) and value.get("title") \
                    and "description" in value and value.get("resource") != "repo":
                resource = value      # later entries win — nearest upstream
        if resource is not None:
            label = str(resource.get("key") or "").strip()
            if not goal:
                goal = (f"Resolve {label}: {resource['title']}" if label
                        else str(resource["title"]))
            if not ticket:
                parts = [str(resource.get("description", ""))]
                if str(resource.get("instructions", "")).strip():
                    parts.append("ADDITIONAL INSTRUCTIONS:\n"
                                 f"{resource['instructions']}")
                ticket = "\n\n".join(p for p in parts if p.strip())
    goal = goal or str((ctx or {}).get("start", {}).get("goal", "")).strip()
    if instructions:
        if goal:
            ticket = (f"{ticket}\n\n" if ticket else "") \
                + f"ADDITIONAL INSTRUCTIONS:\n{instructions}"
        else:
            goal = instructions
    if not goal:
        raise ValueError(
            "no objective: connect a Fetch issue / PR shape upstream, pass a "
            "`goal` run input, or write Additional instructions on this shape")
    return goal, ticket


@node(NodeSpec("coding_workflow", "Coding workflow", "code",
               "Runs the full plan→edit→validate→review→PR engine. The "
               "objective comes from the connected issue/PR/ticket (or the "
               "run's goal input); context comes from the flow's Context "
               "section — nothing to re-type.",
               (field("instructions", "Additional instructions", "textarea",
                      help="optional — add guidance on top of the fetched "
                           "issue/PR, or the whole ask when nothing is "
                           "connected upstream"),
                field("repo_id", "Repository", advanced=True,
                      help="blank uses start.repo_id or the repo in the "
                           "flow's Context section"),
                field("auto_approve", "Auto-approve gates", "bool", default=True,
                      advanced=True,
                      help="off: the engine pauses at its approval gates — "
                           "approve them from the run monitor"),
                field("timeout_s", "Timeout (s)", "number", default=600,
                      advanced=True)),
               consumes_context=True))
def _coding_workflow(config, ctx, svc, node_def):
    # Deferred import: engine.py imports this module, so this must stay lazy
    # to avoid a circular import.
    from codeforge.flows.engine import current_run_id, register_child_workflow
    terminal = ("COMPLETED", "REJECTED", "FAILED", "CANCELLED")
    # A resumed run re-executes this node with the previous attempt's child
    # workflow id in context — re-attach to it if it is still alive (e.g. it
    # was parked at an approval gate when the node timed out) instead of
    # starting the whole plan→edit→review pipeline over from scratch.
    prior = ctx.get(node_def["id"]) or {}
    wf = None
    if isinstance(prior, dict) and prior.get("workflow_id"):
        try:
            candidate = svc.workflows.get(str(prior["workflow_id"]))
            if candidate["state"] not in terminal:
                wf = candidate
        except KeyError:
            pass
    if wf is None:
        goal, ticket_text = _derive_objective(config, ctx)
        wf = svc.workflows.create(_repo_id(svc, _node_repo_ref(config, ctx)), goal,
                                  ticket_text=ticket_text,
                                  context_sources=_parse_context_sources(config, svc, ctx))
    # Register with the flow engine so cancelling the run also cancels this
    # child workflow, and so the run monitor / resume can find the child
    # while this node is still executing.
    run_id = current_run_id()
    if run_id:
        register_child_workflow(run_id, wf["id"], node_id=node_def["id"])
    auto = config.get("auto_approve", True) in (True, "true", "True", 1, "1")
    deadline = time.time() + float(config.get("timeout_s") or 600)
    approve = {"AWAITING_PLAN_APPROVAL": svc.workflows.approve_plan,
               "AWAITING_DIFF_APPROVAL": svc.workflows.approve_diff,
               "AWAITING_PR_APPROVAL": svc.workflows.approve_pr}
    from codeforge.trust.gates import GatePolicyError
    escalated: set[str] = set()
    while time.time() < deadline:
        wf = svc.workflows.get(wf["id"])
        state = wf["state"]
        if state in terminal:
            break
        if state in approve:
            if not auto:
                break     # leave it gated — approve via this node in the run monitor
            # Recorded as an automated decision, never as a person: evidence
            # packs distinguish human oversight from a flow's auto-approval.
            try:
                approve[state](wf["id"], actor=f"flow-run:{run_id or 'unknown'}",
                               role="automation", note="auto_approve")
            except GatePolicyError as exc:
                # High-risk change under the gate policy: automation may not
                # pass this gate. Wait for a person to (the run keeps going
                # once they do) instead of failing or skipping the gate.
                if state not in escalated:
                    escalated.add(state)
                    svc.workflows.bus.publish(
                        "workflow.progress", workflow_id=wf["id"],
                        detail=f"waiting for a person: {exc}")
        time.sleep(0.2)
    else:
        # Re-read before reporting: the engine runs in its own threads, so the
        # state from the last poll may already be stale (e.g. DRAFTING_PR that
        # reached AWAITING_PR_APPROVAL right as the deadline hit). The child
        # keeps running — resuming the run re-attaches to it.
        wf = svc.workflows.get(wf["id"])
        raise RuntimeError(
            f"coding workflow {wf['id']} timed out after "
            f"{int(float(config.get('timeout_s') or 600))}s in state {wf['state']} "
            "— the child workflow is still alive; resume the run to re-attach, "
            "or raise the node's timeout_s")
    if wf["state"] == "FAILED":
        raise RuntimeError(f"coding workflow {wf['id']} failed: {wf.get('error', '')}")
    created = (wf.get("pr") or {}).get("created") or {}
    return {"workflow_id": wf["id"], "state": wf["state"], "branch": wf["branch"],
            "pr_url": created.get("url", ""), "pr_note": created.get("note", ""),
            "summary": (wf.get("plan") or {}).get("summary", "")}


# ---------------- specialist agents --------------------------------------------

def _llm_override_fields() -> tuple[dict, ...]:
    return (field("provider", "LLM provider", advanced=True,
                  help="override for this node only, e.g. anthropic / bridge "
                       "— blank inherits the agent's profile"),
            field("model", "LLM model", advanced=True,
                  help="override for this node only, e.g. claude-fable-5"))


def _overrides(config) -> dict:
    return {k: str(config.get(k, "") or "") for k in ("provider", "model")}


_TOOL_LABELS = {
    "search_code": "Code search",
    "read_file": "Read repository files",
    "neighbors": "Code graph traversal",
    "kb_search": "Knowledge base search",
}


def _agent_card(role: str, title: str, focus: str, tools: tuple[str, ...],
                system_prompt: str) -> dict:
    """Capability-card metadata the designer renders for an agent shape: what
    it is for, what it can touch, and what it is allowed to do — readable at
    a glance instead of buried in a config form."""
    permissions = ["LLM calls (metered per role)"]
    if any(t in tools for t in ("search_code", "read_file", "neighbors")):
        permissions.append("Read-only repository access")
    if "kb_search" in tools:
        permissions.append("Read knowledge base (personal/team/org)")
    permissions.append("No file edits, shell, or network")
    memory = ("Reads the personal/team/org knowledge stores; keeps no "
              "memory between runs" if "kb_search" in tools
              else "Stateless — keeps no memory between runs")
    return {"role": role, "purpose": focus,
            "tools": [{"id": t, "label": _TOOL_LABELS.get(t, t)} for t in tools],
            "permissions": permissions, "memory": memory,
            "system_prompt": system_prompt,
            "prompt_override_name": f"specialist/{role}"}


def _make_specialist(role: str, title: str, focus: str):
    spec = NodeSpec(
        f"agent.{role}", title, "agent",
        f"{title} assessment — {focus}. Out-of-domain subjects return "
        f"verdict `out_of_domain` instead of an answer.",
        (field("subject", "Subject", "textarea", required=True,
               help="what to assess, e.g. {{start.goal}}"),
         field("context", "Context", "textarea", advanced=True,
               help="supporting material, e.g. {{scan.context}}"),
         field("instructions", "Extra instructions", "textarea", advanced=True),
         field("repo_id", "Repository", advanced=True,
               help="lets the agent investigate the code with its tools "
                    "(search/read/graph) — blank uses start.repo_id or the "
                    "repo in the flow's Context section"),
         field("max_steps", "Investigation turns", "number", advanced=True,
               help="tool calls the agent may spend investigating before its "
                    "final report — raise for broader repo coverage; blank "
                    "inherits the agent profile (default 6, max 32)"),
         field("coverage", "Coverage", "select", default="focused",
               options=["focused", "sweep"], advanced=True,
               help="focused: one bounded pass — fast, samples the repo | "
                    "sweep: partition EVERY indexed file into package units, "
                    "assess each unit, merge with a verifiable coverage "
                    "ledger; costs one pass per unit, unchanged units replay "
                    "from cache on re-runs"),
         field("max_units", "Sweep unit cap", "number", advanced=True,
               show_when={"coverage": "sweep"},
               help="assess at most this many units (production packages "
                    "first, biggest first) — blank sweeps everything"),
         *_llm_override_fields()),
        agent=_agent_card(role, title, focus, ROLE_TOOLS.get(role, ()),
                          SPECIALIST_SYSTEM.format(
                              title=title, focus=focus,
                              guide=ROLE_GUIDES.get(role, ""))))

    @node(spec)
    def _specialist(config, ctx, svc, node_def, _role=role):
        repo_ref = _node_repo_ref_optional(config, ctx)
        repo_id = _repo_id(svc, repo_ref) if repo_ref else ""
        kwargs = dict(context=str(config.get("context", "")),
                      instructions=str(config.get("instructions", "")),
                      llm_overrides=_overrides(config), repo_id=repo_id,
                      max_steps=int(config.get("max_steps") or 0))
        if str(config.get("coverage") or "focused") == "sweep":
            if not repo_id:
                raise RuntimeError(
                    "sweep coverage needs a repository — set the node's "
                    "Repository field or add a repo to the flow's Context")
            return svc.specialists.run_sweep(
                _role, str(config["subject"]),
                max_units=int(config.get("max_units") or 0), **kwargs)
        return svc.specialists.run(_role, str(config["subject"]), **kwargs)
    return _specialist


for _role, (_title, _focus) in ROLES.items():
    _make_specialist(_role, _title, _focus)


@node(NodeSpec("agent.test", "Test Engineer", "agent",
               "Detects the repo's test setup and runs it; writes test cases "
               "with the LLM when none exist (or when asked). `result` is "
               "success / failure / no_tests for edge branching.",
               (field("mode", "Mode", "select", default="auto",
                      options=["auto", "run", "generate"],
                      help="auto: run detected tests, generate if none | "
                           "run: existing tests only | generate: write new "
                           "tests and run them"),
                field("target", "What to test", "textarea",
                      help="feature/file/function to cover when generating, "
                           "e.g. {{start.goal}}"),
                field("repo_id", "Repository", advanced=True,
                      help="blank uses start.repo_id or the repo in the "
                           "flow's Context section"),
                field("command", "Test command", advanced=True,
                      help="override, e.g. pytest tests/unit — blank "
                           "auto-detects (pytest/npm/go/cargo/make)"),
                field("timeout_s", "Timeout (s)", "number", default=600,
                      advanced=True),
                *_llm_override_fields()),
               agent={"role": "test",
                      "purpose": "detects, writes, and runs test suites",
                      "tools": [{"id": "detect_test_suite", "label": "Detect test setup"},
                                {"id": "run_tests", "label": "Run tests in a sandbox"},
                                {"id": "generate_tests", "label": "Write test cases (LLM)"}],
                      "permissions": ["Read repository", "Run test commands",
                                      "Write test files only",
                                      "LLM calls (metered per role)"],
                      "memory": "Stateless — keeps no memory between runs",
                      "system_prompt": "", "prompt_override_name": ""}))
def _agent_test(config, ctx, svc, node_def):
    if svc.test_agent is None:
        raise RuntimeError("test agent unavailable")
    if svc.agent_profiles is not None \
            and not svc.agent_profiles.get("test").get("enabled", True):
        raise RuntimeError("agent 'test' is disabled (Settings → Agents)")
    return svc.test_agent.run(_repo_id(svc, _node_repo_ref(config, ctx)),
                              mode=str(config.get("mode") or "auto"),
                              target=str(config.get("target", "")),
                              command=str(config.get("command", "")),
                              timeout_s=int(config.get("timeout_s") or 600),
                              llm_overrides=_overrides(config))
