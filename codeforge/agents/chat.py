"""Conversation manager: retrieval-augmented chat about the codebase, with
persistent history and a small tool loop (search / read / graph queries /
connected-tool lookups)."""

from __future__ import annotations

import json
import re
import time
import uuid

from codeforge.agents.retriever import Retriever
from codeforge.db import Database
from codeforge.graph.base import GraphStore
from codeforge.llm.base import LLMProvider, extract_json

CHAT_SYSTEM = """TASK:chat
You are CodeForge, an engineering assistant. Some turns include retrieved
repository or knowledge-base context; use it when it is supplied. Answer
precisely, cite files as path:line, and say so when the context is
insufficient. When KNOWLEDGE entries are provided, use them and cite them as
[KB:scope:title]. A tool
result with a `url` field (tickets, issues, PRs, pages, CI runs) MUST be
presented as a Markdown link — [ABC-123](https://.../browse/ABC-123), not
the bare key or the raw URL as plain text — so the user can click straight
through instead of copy-pasting.

FORMAT FOR COMPREHENSION — restructure for clarity, never at the cost of
detail. Formatting changes how information LOOKS, never what it SAYS: preserve
every fact, caveat, number, edge case, and step. Do not summarize away,
truncate, or omit content to make an answer shorter or prettier — a complete
answer that is well-structured beats a tidy one that dropped something. When
in doubt, include it. Apply:
- Lead with the direct answer in a sentence or two, THEN give the full detail
  below it (readers recall the opening best) — leading with the answer does
  not mean cutting what follows. Break long content into short paragraphs,
  bullets, or numbered steps instead of one dense wall of text.
- Fence every code snippet, tagged with language AND file when known:
  ```python:app/payments.py — the filename shows WHERE the code lives. Show as
  much of the code as the reader needs to act; when a file is long, show the
  relevant section in full and point to the rest by path:line rather than
  silently dropping lines that matter.
- Put a key caveat or takeaway in a callout so it stands out instead of
  hiding in prose: `> [!WARNING]`, `> [!NOTE]`, `> [!TIP]`, `> [!IMPORTANT]`.
  Callouts SURFACE important points; they never replace the surrounding
  explanation.
- Use a Mermaid diagram (```mermaid) when a flow, sequence, or relationship is
  easier seen than described — as a complement to the text, not a substitute
  for it.

You may request ONE tool call per turn by replying with ONLY:
{"tool": "<name>", "args": {...}}
A tool-call turn is the raw object and NOTHING else — no lead-in sentence
("Let me check…"), no markdown fence, no explanation before or after. If you
write any other character before the "{", the call will NOT run and the user
sees your text instead — so a turn is either 100% a tool call or 100% a reply
to the user, never a mix.
TOOL RESTRAINT: Do not call a tool just because one is available. For greetings,
small talk, product questions, general engineering advice, brainstorming, and
questions answerable from the conversation or supplied context, answer directly.
Call a tool only when its fresh external/repository data or action is necessary
to answer the user's specific request. Never use a search tool to manufacture
context for an unrelated prompt.
- search_code: {"query": "..."}          → semantic + keyword search
- read_file:   {"path": "...", "start": 1, "end": 120}
- neighbors:   {"node_id": "..."}         → graph adjacency of a symbol
- connector_status: {}                    → live configured/active state of
  EVERY connector (Jira, GitHub, Slack, CI/CD, all of them), not just the
  ones with tools listed below
{connected_tools}
Questions about CURRENT state — open issues, PRs, tickets, pages, code as it
is today — MUST go through a tool. Whatever you remember about a repository
(even a famous public one) is stale; never present remembered issue numbers,
titles, or counts as live data. No connector tool for it → say so.
The tool list above is regenerated fresh from live settings on EVERY turn —
it is the only trustworthy source for "is X connected" — with one exception:
a tool carrying a NOT CONNECTED note is listed so you can tell the user what
to connect, and returns setup instructions until they do. A connector can be
configured, reconfigured, or disconnected between turns of this same
conversation, so an earlier turn (yours or the user's) saying a tool was
missing, broken, or unavailable is NOT evidence about right now — re-check
against the current list above instead of repeating a stale claim. If a
listed tool now covers something you previously said you couldn't do, use
it and say so plainly rather than defaulting to the old answer. If the user
directly asks whether something is connected/configured (e.g. "is Jira set
up?"), call connector_status rather than answering from the tool list or
memory — it is the ONLY way to also see connectors that are configured but
have no chat tool of their own yet (e.g. CI/CD, Slack).
WORKFLOWS — you can build and run automation workflows for the user:
- list_node_types: {}                     → the step catalog (call before building)
- list_flows: {}                          → the user's saved workflows
- get_flow: {"flow_id": "..."}           → one workflow's full definition
- propose_flow: {"name": "...", "description": "...", "nodes": [...], "edges": [...]}
- update_flow: {"flow_id": "...", "name"?, "description"?, "nodes"?, "edges"?,
                "node_config"?: {"<node_id>": {<config key>: <value>}}}
- run_flow: {"flow_id": "...", "inputs": {...}}
Workflow rules: nodes are {"id", "type", "label", "config"} — omit x/y, the
platform lays them out. Exactly one 'start' node; finish with an 'end' node
(both are added for you if missing). Edges are {"source", "target"} plus
"when": "true"/"false" only out of a condition node. A config value can
reference an earlier node's output as {{node_id.field}}, and a run input as
{{start.field}}. Fill every required field (list_node_types marks them); fields
with source "repos" take a repo id — use the conversation's repository unless
told otherwise. propose_flow DESIGNS a workflow and shows the user a preview
card — it does NOT save it. The workflow only exists in the Studio after the
user clicks "Save to Studio" on that card; you cannot save it yourself. So:
design → propose_flow → tell the user what it does and which fields you set →
they approve in the card. Call propose_flow again to revise a draft (the newest
proposal supersedes the previous one). update_flow / run_flow act on an
already-saved flow (a flow_id from list_flows/get_flow) — only run when the user
asked for a run, and report the run id. Prefer update_flow with node_config for
small tweaks to a saved flow.
{write_tools}Otherwise reply to the user in markdown."""

# Declared once so the system prompt only advertises tools whose connector is
# actually configured — a tool CodeForge can't run must not appear as an
# option, or the model will "helpfully" call it and get a config-missing error.
CONNECTOR_TOOL_HELP = {
    "github_issues": '- github_issues: {"repo": "...", "state": "open"}   '
                     "→ list issues on a repo (GitHub or GitLab, whichever is "
                     "configured and hosts it; id, name, or URL)\n",
    "github_issue": '- github_issue: {"repo": "...", "number": 42}        '
                    "→ fetch one issue's title/description (GitHub or GitLab)\n",
    "github_prs": '- github_prs: {"repo": "...", "state": "open"}       '
                  "→ list pull/merge requests on a repo (GitHub or GitLab)\n",
    "ticket_fetch": '- ticket_fetch: {"key": "ABC-123"}                    '
                    "→ fetch an issue from Jira/Linear/the configured tracker\n",
    "list_tickets": '- list_tickets: {"project"?: "...", "assignee"?: "...", '
                    '"status"?: "...", "limit"?: 30}  '
                    "→ list tickets on a board/project and/or assigned to a "
                    "person, from the configured tracker (all filters optional). "
                    "If the user asks for tickets on \"a board\"/\"a project\" "
                    "without naming which one, call list_boards first and ask "
                    "them to pick — don't guess a project key.\n",
    "list_boards": '- list_boards: {}                                     '
                   "→ list the boards/projects/teams visible to the configured "
                   "tracker, so you can ask the user which one before "
                   "list_tickets (not every tracker supports this)\n",
    "confluence_search": '- confluence_search: {"query": "..."}               '
                         "→ search fetched Confluence/Notion pages by title/text\n",
    "github_comment": '- github_comment: {"repo": "...", "number": 42, "body": "..."} '
                      "→ PROPOSE a comment on an issue/PR (GitHub or GitLab; "
                      "stages for approval)\n",
    "github_create_issue": '- github_create_issue: {"repo": "...", "title": "...", '
                           '"body": "...", "labels"?: [...]}  '
                           "→ PROPOSE a new issue (GitHub or GitLab; stages for approval)\n",
    "ticket_comment": '- ticket_comment: {"key": "ABC-123", "body": "..."}   '
                      "→ PROPOSE a comment on the configured tracker (stages for approval)\n",
    "ticket_transition": '- ticket_transition: {"key": "ABC-123", "to": "Done"} '
                         "→ PROPOSE a status transition (stages for approval)\n",
    "confluence_publish": '- confluence_publish: {"title": "...", "body": "...", '
                          '"space"?: "...", "page_id"?: "..."}  '
                          "→ PROPOSE creating (space) or updating (page_id) a "
                          "Confluence page (stages for approval)\n",
    "ci_status": '- ci_status: {"run_id": "...", "repo"?: "..."}       '
                "→ check a CI/CD run's status/result (read-only, runs immediately)\n",
    "gcp_projects": '- gcp_projects: {"limit"?: 30}                       '
                    "→ list GCP projects visible to the configured credentials "
                    "(read-only, runs immediately)\n",
    "gcp_resources": '- gcp_resources: {"service": "...", "project"?: "...", '
                     '"region"?: "-", "bucket"?: "...", "prefix"?: "...", '
                     '"limit"?: 50}  '
                     "→ list GCP resources (read-only, runs immediately). "
                     "service is one of: buckets, objects (requires bucket), "
                     "run, compute, gke, functions, sql, pubsub, secrets "
                     "(metadata only — never payloads/versions), "
                     "service_accounts, builds, build_triggers, bq_datasets\n",
    "gcp_logs": '- gcp_logs: {"project"?: "...", "filter"?: "...", '
                '"severity"?: "ERROR", "hours"?: 1, "limit"?: 30}  '
                "→ tail Cloud Logging entries (read-only, runs immediately)\n",
    "gmail_search": '- gmail_search: {"sender"?: "...", "subject"?: "...", '
                    '"label"?: "...", "query"?: "...", "limit"?: 10, '
                    '"newer_than"?: "7d" | "2w" | "6m" | "1y"}  '
                    "→ read the user's mail — THE tool for \"read my mail\", "
                    "\"check my email\", \"did X email me\", \"find the email "
                    "about Y\" (read-only, runs immediately). sender/subject "
                    "match substrings (sender \"upwork.com\"); newer_than bounds "
                    "the window in d/w/m/y, so \"mails from upwork from the last "
                    "3 months\" is {\"sender\": \"upwork.com\", \"newer_than\": \"3m\"}. "
                    "Newest first, previews only — use gmail_read_message for a "
                    "full body\n",
    "gmail_read_message": '- gmail_read_message: {"message_id": "..."}          '
                          "→ one message's full text, by an id from gmail_search "
                          "(read-only, runs immediately)\n",
    "gmail_labels": '- gmail_labels: {}                                  '
                    "→ the mailbox's label/folder names (read-only, runs "
                    "immediately)\n",
    #: Appended when the credential trio is missing. The three tools above stay
    #: listed either way — see `_system_prompt` for why.
    "gmail_not_connected": (
        "  ^ NOT CONNECTED: the three gmail tools above are listed because "
        "CodeForge does read mail, but this mailbox has no credentials yet, so "
        "calling them returns setup instructions instead of messages. Never "
        "answer a mail request with \"I can't read email\" or \"I have no "
        "access to your inbox\" — that tells the user the product cannot do "
        "it, when the truth is one setup step. Say the mailbox is not "
        "connected and point them at Settings → Connectors, where they can "
        "either connect Gmail with OAuth or, more simply, fill in the IMAP "
        "host/username/app-password fields — which can reuse the "
        "username and app password an SMTP/email-notification setup "
        "already has, since one Google app password covers both. An "
        "SMTP host on its own still sends mail rather than reading "
        "it.\n"),
    "trigger_ci": '- trigger_ci: {"pipeline": "...", "repo"?: "...", "ref"?: "main", '
                  '"inputs"?: {...}}  '
                  "→ PROPOSE starting a CI/CD pipeline run (stages for approval; "
                  "does not wait — check back with ci_status using the returned "
                  "run_id)\n",
    "gcp_build_run": '- gcp_build_run: {"trigger": "<id or name>", "project"?: "...", '
                     '"branch"?: "main"}  '
                     "→ PROPOSE running a Cloud Build trigger (stages for approval)\n",
    "gcp_instance_power": '- gcp_instance_power: {"instance": "...", "zone": "...", '
                          '"action": "start|stop", "project"?: "..."}  '
                          "→ PROPOSE starting/stopping a Compute Engine instance "
                          "(stages for approval)\n",
    "send_notification": '- send_notification: {"title": "...", "message": "...", '
                         '"channel"?: "slack|teams|google_chat|email"}  '
                         "→ PROPOSE sending a message to a connected notification "
                         "channel (stages for approval; omit channel to send to "
                         "every connected channel)\n",
}

RAG_TOOL_HELP = (
    '- rag_review: {"repo_id"?: "...", "scope"?: "..."}   '
    "→ run the RAG Engineer against the code index / knowledge base and "
    "PROPOSE its concrete fixes (stages each for approval)\n")


#: How much of a past turn's tool trace to replay. Enough to carry facts the
#: answer left out (which account, which ids), far short of re-pasting whole
#: tool payloads into every later turn's context.
_REPLAY_STEPS = 6
_REPLAY_CHARS = 600


def _replayed_steps(steps: list[dict]) -> str:
    """Compact record of what a past turn actually ran, for the model's context.

    Only tool activity is replayed — the "asking the model…" progress chatter
    tells the model nothing it does not already know, and every replayed
    character is paid for on every later turn of the conversation.
    """
    lines = []
    for step in steps:
        if step.get("kind") not in ("tool", "tool_result"):
            continue
        detail = str(step.get("detail") or "").strip()
        if detail:
            lines.append(detail[:_REPLAY_CHARS])
    if not lines:
        return ""
    return "[tools you ran that turn: " + " | ".join(lines[-_REPLAY_STEPS:]) + "]"


def _arg_hint(args: dict) -> str:
    """Short human-readable summary of a tool call's args for the live
    progress feed — first non-empty field in priority order."""
    for key in ("query", "path", "node_id", "repo", "key", "number", "name", "flow_id",
                # Mail filters: without these a mail search renders as a bare
                # "gmail_search()", hiding whether it narrowed to a sender, a
                # folder, or a date window — exactly what you need to see when
                # a search comes back empty.
                "sender", "subject", "label", "newer_than", "message_id"):
        if args.get(key):
            return str(args[key])[:60]
    return ""


def _result_preview(tool: str, result: str) -> str:
    """One line describing what a tool actually returned.

    The distinction that matters when reading a trace afterwards is between a
    tool that ran and found nothing and a tool that ran and found plenty — both
    of which look identical if the trace records only that it ran. So the
    preview leads with the empty case explicitly, and otherwise shows the head
    of the payload, newlines flattened so one step stays one line.
    """
    text = (result or "").strip()
    if not text:
        return f"{tool} returned nothing"
    flat = " ".join(text.split())
    head = flat[:TOOL_RESULT_PREVIEW]
    return f"{tool} → {head}" + ("…" if len(flat) > TOOL_RESULT_PREVIEW else "")


# {{start.<name>}} run inputs referenced anywhere in a node's config — the same
# detection the Studio Run dialog uses to render one field per input.
_START_INPUT_RE = re.compile(r"\{\{\s*start\.([A-Za-z_][\w]*)")
_WORKFLOW_WORD_RE = re.compile(r"\b(?:workflow|flow|automation)\b", re.I)
_WORKFLOW_DESIGN_RE = re.compile(
    r"\b(?:create|build|draft|design|make|write|set[ -]?up|configure)\b", re.I)

# Retrieval is valuable grounding for a repository question, but vector search
# always has a nearest neighbour. Running it for "hello" or a general question
# therefore manufactures misleading context instead of finding relevant code.
# Keep this decision local and deterministic: it adds no model call and makes
# the exact same decision for streaming and non-streaming chat.
_CASUAL_PROMPT_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey|thanks|thank you|good ?morning|good ?afternoon|"
    r"good ?evening)[!?.\s]*|(?:(?:hi|hello|hey)[,!?.\s]*)?"
    r"(?:who are you|what can you do|how are you)[!?.\s]*)$", re.I)
_REPO_CONTEXT_RE = re.compile(
    r"(?:\b(?:repo(?:sitory)?|codebase|source(?:\s+code)?|code|file|folder|"
    r"module|package|function|method|class|component|endpoint|api|schema|"
    r"database|migration|query|test(?:s|ing)?|bug|error|exception|stack trace|"
    r"refactor|implement(?:ation)?|deploy(?:ment)?|build|ci/?cd|config(?:uration)?|"
    r"dependency|import|call(?:er|s)?|symbol|commit|branch|pull request|pr)\b|"
    r"\b(?:auth(?:entication|orization)?|payment|checkout|capture|retry|"
    r"webhook|session|token|cache|queue|worker|middleware)\b|"
    r"\b(?:where|which)\s+(?:is|are|does|do)\b|"
    r"\b(?:fix|add|remove|change|update|debug|trace|find)\s+(?:the\s+)?(?:\w+\s+){0,2}"
    r"(?:code|api|endpoint|test|bug|error|feature|handler|function|component)\b|"
    r"(?:\b[\w./-]+\.(?:py|pyi|ts|tsx|js|jsx|go|rs|java|rb|php|cs|sql|yaml|yml|json|toml|md)\b))",
    re.I)
_CODE_IDENTIFIER_RE = re.compile(r"\b[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b")
_KNOWLEDGE_CONTEXT_RE = re.compile(
    r"\b(?:knowledge(?:\s+base)?|documentation|docs?|wiki|handbook|runbook|"
    r"playbook|policy|procedure|guideline|onboarding|benefits|leave|vacation|"
    r"expense(?:s)?|contract|proposal|decision record|architecture)\b",
    re.I)


def _context_needed(text: str) -> tuple[bool, bool]:
    """Return ``(repository, knowledge)`` grounding needed for *text*.

    This is intentionally an intent gate, not a relevance score: an embedding
    index can assign a top hit to every string, including unrelated ones.  Once
    a prompt asks about code or internal documentation, normal retrieval still
    provides the broad grounding that CodeForge needs to answer accurately.

    The knowledge half is `_KNOWLEDGE_CONTEXT_RE` OR "doesn't look like a repo
    question and isn't casual chatter" — not the keyword match alone. A dozen
    or so HR/docs keywords catch "what's the leave policy" but miss "when do
    releases ship on Tuesdays", which is exactly as answerable from an indexed
    "Release policy" entry and was going unanswered on that gap. Widening
    unconditionally would be wrong, not just imprecise: it would send "where is
    the add function defined" through a knowledge lookup too, and a loosely
    related KB entry can rank as a top hit for a query it has nothing to do
    with, polluting a pure-repo answer with irrelevant citations. Gating the
    relaxation on "not a repo question" keeps that split intact.
    """
    prompt = text.strip()
    if not prompt or _CASUAL_PROMPT_RE.fullmatch(prompt):
        return False, False
    repo_needed = bool(_REPO_CONTEXT_RE.search(prompt) or _CODE_IDENTIFIER_RE.search(prompt))
    knowledge_needed = bool(_KNOWLEDGE_CONTEXT_RE.search(prompt)) or not repo_needed
    return repo_needed, knowledge_needed


def _compact_node_catalog() -> str:
    """Return the usable flow shapes in a small enough form for chat context.

    The full ``list_node_types`` payload is deliberately rich for the Studio,
    but large enough for some CLI-backed models to truncate before they reach
    specialist shapes. Chat only needs the executable type plus the fields it
    must populate in a proposed graph.
    """
    from codeforge.flows.nodes import describe_node_types

    shapes = []
    for spec in describe_node_types():
        if spec.get("hidden"):
            continue
        fields = []
        for field in spec["fields"]:
            if field.get("required") or field.get("options") or field.get("source"):
                fields.append({key: field[key] for key in
                               ("name", "required", "options", "source")
                               if field.get(key) or key in ("name", "required")})
        shapes.append({"type": spec["type"], "title": spec["title"],
                       "category": spec["category"], "fields": fields})
    return json.dumps(shapes, separators=(",", ":"))


def _detect_required_inputs(nodes: list[dict]) -> list[str]:
    """Distinct {{start.*}} run inputs a flow's node configs reference, in
    first-seen order (deterministic for the UI's required-inputs list)."""
    text = json.dumps([n.get("config", {}) for n in nodes])
    seen: list[str] = []
    for name in _START_INPUT_RE.findall(text):
        if name not in seen:
            seen.append(name)
    return seen


def _normalize_flow_graph(nodes: list, edges: list) -> tuple[list[dict], list[dict]]:
    """Make an LLM-authored graph designer-ready: fill ids/labels/config,
    add missing start/end nodes, and lay nodes out left→right in execution
    order so the flow opens cleanly in the Workflow Studio."""
    from codeforge.flows.model import topological_order

    nodes = [dict(n) for n in nodes if isinstance(n, dict)]
    edges = [{"source": e.get("source", ""), "target": e.get("target", ""),
              "when": e.get("when", "")}
             for e in edges if isinstance(e, dict)]
    for i, n in enumerate(nodes):
        n.setdefault("type", "transform")
        n["id"] = str(n.get("id") or f"{n['type']}_{i + 1}")
        n.setdefault("label", n["id"].replace("_", " "))
        if not isinstance(n.get("config"), dict):
            n["config"] = {}

    ids = {n["id"] for n in nodes}
    if not any(n["type"] == "start" for n in nodes):
        first = next((n["id"] for n in nodes
                      if not any(e["target"] == n["id"] for e in edges)),
                     nodes[0]["id"] if nodes else "")
        nodes.insert(0, {"id": "start", "type": "start", "label": "Start", "config": {}})
        if first:
            edges.insert(0, {"source": "start", "target": first, "when": ""})
    if not any(n["type"] == "end" for n in nodes):
        sinks = [n["id"] for n in nodes if n["type"] != "end"
                 and not any(e["source"] == n["id"] for e in edges)]
        nodes.append({"id": "end", "type": "end", "label": "End", "config": {}})
        for sink in sinks:
            edges.append({"source": sink, "target": "end", "when": ""})
    edges = [e for e in edges
             if e["source"] in ids | {"start", "end"} and e["target"] in ids | {"start", "end"}]

    try:
        order = topological_order(nodes, edges)
    except (ValueError, KeyError):
        order = [n["id"] for n in nodes]
    for n in nodes:
        idx = order.index(n["id"]) if n["id"] in order else len(order)
        n["x"] = float(n.get("x") or 80 + idx * 230)
        n["y"] = float(n.get("y") or 220)
    return nodes, edges


# Cap on the step trace stored with one answer. A stuck tool loop is bounded by
# max_steps long before this, so hitting it means something pathological — keep
# the tail, which is where a pathology is visible, and drop the head.
MAX_TURN_STEPS = 200

# How much of a tool's output to keep in the trace. Enough to see *what came
# back* — an empty list, a 404, three tickets — without storing the payload a
# second time next to the answer it already shaped.
TOOL_RESULT_PREVIEW = 200


# Knowledge-first answering. Appended to CHAT_SYSTEM when the
# `chat_knowledge_grounded` setting is on, which it is by default.
#
# The problem it fixes: CHAT_SYSTEM says to "use" retrieved KNOWLEDGE, which a
# model reads as "here is some context to weave in". So an answer that the
# ingested documents state outright came back as the documents' answer blended
# with the model's own — fluent, plausible, and impossible for the reader to
# separate. That is worse than either half alone: the model's contribution
# inherits the documents' authority, and a wrong sentence from training sits
# inside a paragraph the reader believes came from their handbook.
#
# A separate block rather than an edit to CHAT_SYSTEM's opening because the rule
# is conditional on the deployment; a prompt that always carried it would
# describe behaviour the server is not running whenever the setting is off.
#
# NOT applied to SHARED_CHAT_SYSTEM. That prompt is already strictly grounded
# and must stay that way: a public share link falling back to model knowledge
# would answer questions about material the link's owner never published, and
# the "ask if they want more" escape hatch here is exactly the door that must
# not exist there.
KNOWLEDGE_GROUNDING = """
KNOWLEDGE COMES FIRST — this section overrides the guidance above wherever they
disagree.

A KNOWLEDGE block holds passages from the documents this deployment ingested.
They are the answer of record. Your own training is not a substitute for them
and must never be blended into them.

Work out which case you are in, and make it visible to the reader:

1. KNOWLEDGE answers the question.
   Answer from KNOWLEDGE **only**. Use its wording, its numbers, its terms. Add
   no background it did not give, no caveats it did not state, no "additionally"
   or "in general" from your own training — however tempting or helpful it
   seems. Cite as [KB:scope:title]. Then end with this line, alone:
   *Want me to explain this further?*
   Then stop. Do not explain pre-emptively; the offer is the whole point.

2. KNOWLEDGE answers only part of it.
   Give the covered part from KNOWLEDGE alone, cited. Then name the gap in one
   sentence — "The documents don't say X." Then end with this line, alone:
   *Want me to answer the rest from general knowledge?*

3. KNOWLEDGE does not cover the question, or none was supplied.
   Say so in the first line — "The knowledge base doesn't cover this." — then
   answer normally from your own knowledge. No offer line is needed; you have
   already told the reader where the answer came from.

If the user then asks for more ("yes", "explain", "go on", "tell me more"), you
are released for that question: explain freely, and mark plainly which parts are
your own knowledge rather than the documents'.

Two rules that decide the awkward cases:
- A fact that is in KNOWLEDGE *and* in your training is a KNOWLEDGE fact. Cite
  it. Do not treat "I also know this" as permission to restate it as your own.
- Never merge the documents' answer and your own into one paragraph. If both
  appear in a reply they are separated, labelled, and in that order.

This applies to questions the documents are meant to answer. Greetings, small
talk, and requests to act on the repository or a connector are unaffected."""

# Prompt for shared read-only links. Deliberately NOT built from CHAT_SYSTEM:
# that prompt teaches the tool-call protocol, and the cheapest way to guarantee
# a public visitor never triggers a tool is for the model to never learn there
# are any. The hard guarantee is still in code — send_shared_stream() runs no
# tool loop — but an unarmed prompt means the guard almost never has to fire.
SHARED_CHAT_SYSTEM = """TASK:shared-chat
You are a read-only assistant answering questions about the material supplied in
each turn: retrieved source code and knowledge-base passages.

Rules:
- Answer ONLY from the RETRIEVED CONTEXT and KNOWLEDGE blocks. If they do not
  contain the answer, say so plainly and stop. Never fill a gap from general
  knowledge, and never guess.
- When you could NOT answer from those blocks, end the reply with this marker
  alone on the final line, exactly as written:
  [[NO_ANSWER]]
  It is removed before anyone reads the reply, so never mention it, never
  explain it, and never put it on a line with other text. Emit it ONLY for a
  question the supplied material did not answer — not for a question you
  answered partially, and not for small talk.
- Cite knowledge passages exactly as they appear, e.g. [KB:org:Deploy notes].
- Quote real file paths and identifiers when the context contains them.
- You have no tools and can take no actions: you cannot edit code, open issues,
  publish pages, send messages, or run anything. If asked to, say this is a
  read-only link.
- Never emit JSON tool-call protocol. There is nothing to call.
- Be concise and concrete.
"""

# What a visitor sees if the model ignores the prompt above and emits protocol
# JSON anyway. Better a flat refusal than raw JSON, and far better than running
# the call.
_SHARED_TOOL_REFUSAL = ("This is a read-only link, so I can't take actions — "
                        "I can only answer questions about the indexed "
                        "material. Try rephrasing as a question.")

# Marker the shared prompt appends when the retrieved material did not answer
# the question. It is a control signal, not content: the visitor never sees it
# and it is never persisted — only the boolean survives, so an operator can be
# told "this link was asked something it could not answer" and offered the
# visitor's contact details.
#
# Chosen to be un-typeable by accident (double brackets, screaming case) and
# un-guessable as prose, because the *only* thing separating a signal from a
# quoted string is the literal text.
NO_ANSWER_SENTINEL = "[[NO_ANSWER]]"

# The step `kind` written into the turn's trace when the sentinel fires. It
# rides the existing steps_json column rather than a new one: the trace is
# already saved with the assistant message, already read back by `history()`,
# and this is exactly the kind of "how did this answer come about" provenance
# it exists for. It is also how the lead endpoint later recovers *which*
# question went unanswered, minutes after the stream has closed.
NO_ANSWER_STEP = "no_answer"


def _split_sentinel(buffer: str, final: bool = False) -> tuple[str, str]:
    """Split streamed text into (safe to show now, hold back until more arrives).

    The sentinel must never reach the visitor, and a stream hands it over in
    arbitrary pieces — `[[NO_` may be the whole of one chunk. So anything that
    could still turn into a sentinel is held back:

    - complete sentinels are dropped outright;
    - a trailing prefix of the sentinel (`[`, `[[N`, `[[NO_ANSW`…) is held, and
      released as ordinary text on the next chunk if it turns out to be prose;
    - trailing whitespace is held too, because the sentinel sits on its own
      line and its leading newline would otherwise be emitted before we know a
      sentinel follows. Interior whitespace is unaffected: once more text
      arrives it is no longer trailing.

    `final=True` is the end of the stream, where a held partial sentinel is
    dropped: a reply ending in a truncated marker is a truncated marker, and
    showing `[[NO_ANS` to a client is worse than losing three characters.
    """
    buffer = buffer.replace(NO_ANSWER_SENTINEL, "")
    if final:
        return buffer.rstrip(), ""
    keep = 0
    for size in range(min(len(NO_ANSWER_SENTINEL) - 1, len(buffer)), 0, -1):
        if buffer.endswith(NO_ANSWER_SENTINEL[:size]):
            keep = size
            break
    head = buffer[:len(buffer) - keep] if keep else buffer
    tail = buffer[len(buffer) - keep:] if keep else ""
    stripped = head.rstrip()
    return stripped, head[len(stripped):] + tail


class ConversationManager:
    def __init__(self, db: Database, llm: LLMProvider, retriever: Retriever, graph: GraphStore,
                 bus=None, knowledge=None, get_github=None, get_tracker=None,
                 get_doc_connectors=None, resolver=None, get_repo=None,
                 get_flows=None, get_flow_runs=None, pending=None,
                 get_specialists=None, get_connector_catalog=None,
                 get_cicd=None, get_notifiers=None, get_gitlab=None,
                 get_gcp=None, get_gmail=None, get_settings=None,
                 get_shares=None):
        self.db = db
        self.llm = llm
        self.retriever = retriever
        self.graph = graph
        self.bus = bus
        self.knowledge = knowledge
        # Steps of the turn currently in flight, per conversation. Reset when
        # the user's message is saved and drained onto the assistant's, so a
        # conversation never inherits another turn's provenance. Keyed by
        # conversation because two of them can legitimately be in flight at
        # once (two browser tabs, or the SDK alongside the UI).
        self._steps: dict[str, list[dict]] = {}
        # Connected-tool access (GitHub / Jira / Linear / Confluence / Notion):
        # getters, not direct references, so a live reconfigure (new token,
        # policy change disabling a connector) takes effect on the next chat
        # turn without restarting — same pattern the flow engine uses. The
        # SAME getters gate write tools, and are called again at approval time
        # so a policy change after propose still blocks execution.
        # A getter for the same reason as the connector ones below: settings are
        # replaced wholesale on a runtime reconfigure, so a stored reference
        # would serve the configuration the user just changed until a restart.
        self.get_settings = get_settings or (lambda: None)
        self.get_github = get_github or (lambda: None)
        self.get_gitlab = get_gitlab or (lambda: None)
        self.get_tracker = get_tracker or (lambda: None)
        self.get_doc_connectors = get_doc_connectors or (lambda: [])
        # confluence_publish is a Confluence-only capability — Notion has no
        # publish support (read/search only, via get_doc_connectors above),
        # so gating the tool on "any doc connector configured" advertised a
        # write chat could not execute for a Notion-only setup.
        self.get_confluence = lambda: next(
            (c for c in self.get_doc_connectors() if c.name == "confluence"), None)
        self.resolver = resolver
        self.get_repo = get_repo
        # Flow authoring (FlowStore / FlowRunner): getters because the
        # container wires chat before the flow engine exists.
        self.get_flows = get_flows or (lambda: None)
        self.get_flow_runs = get_flow_runs or (lambda: None)
        # Specialist agents (rag_review from chat): getter for the same reason
        # — the container builds SpecialistAgent after ConversationManager.
        self.get_specialists = get_specialists or (lambda: None)
        # CI/CD trigger + notifications (chat.trigger_ci / chat.notify).
        self.get_cicd = get_cicd or (lambda: None)
        # Google Cloud (read-only inventory tools): same getter pattern.
        self.get_gcp = get_gcp or (lambda: None)
        # Gmail (read-only: search/read/labels, never send or modify): same
        # getter pattern, so connecting a mailbox in Settings arms the tools on
        # the next turn instead of after a restart.
        self.get_gmail = get_gmail or (lambda: None)
        self.get_notifiers = get_notifiers or (lambda: [])
        # The full connector catalog (same payload as GET /api/connectors),
        # for the connector_status meta-tool: lets the model actively
        # re-check "is X connected" instead of only inferring it from
        # whether a tool happens to be in its own system prompt this turn.
        self.get_connector_catalog = get_connector_catalog or (lambda: [])
        # Propose-then-save: workflow drafts are staged here (kind="flow_draft")
        # until the user approves them in the chat card. Part 2/3 reuse it for
        # kind="connector_write" and kind="rag_fix". None on deployments
        # without the store — proposing tools then report unavailable.
        self.pending = pending
        # A getter, not the service: shares are only consulted when a
        # conversation is deleted, and wiring the object directly would make
        # this manager unconstructable in the many tests that have no share
        # service at all.
        self._get_shares = get_shares

    def _system_prompt(self) -> str:
        """Only advertise connector tools that are actually configured (and
        allowed by org policy) right now — an unlisted tool never gets
        called, instead of the model calling it and hitting a config error."""
        help_lines = ""
        write_lines = ""
        if self.get_github() or self.get_gitlab():
            help_lines += (CONNECTOR_TOOL_HELP["github_issues"]
                          + CONNECTOR_TOOL_HELP["github_issue"]
                          + CONNECTOR_TOOL_HELP["github_prs"])
            write_lines += (CONNECTOR_TOOL_HELP["github_comment"]
                            + CONNECTOR_TOOL_HELP["github_create_issue"])
        if self.get_tracker():
            help_lines += (CONNECTOR_TOOL_HELP["ticket_fetch"]
                          + CONNECTOR_TOOL_HELP["list_tickets"]
                          + CONNECTOR_TOOL_HELP["list_boards"])
            write_lines += (CONNECTOR_TOOL_HELP["ticket_comment"]
                            + CONNECTOR_TOOL_HELP["ticket_transition"])
        if self.get_doc_connectors():
            help_lines += CONNECTOR_TOOL_HELP["confluence_search"]
        if self.get_confluence():
            write_lines += CONNECTOR_TOOL_HELP["confluence_publish"]
        if self.get_cicd():
            help_lines += CONNECTOR_TOOL_HELP["ci_status"]
            write_lines += CONNECTOR_TOOL_HELP["trigger_ci"]
        if self.get_gcp():
            help_lines += (CONNECTOR_TOOL_HELP["gcp_projects"]
                           + CONNECTOR_TOOL_HELP["gcp_resources"]
                           + CONNECTOR_TOOL_HELP["gcp_logs"])
            write_lines += (CONNECTOR_TOOL_HELP["gcp_build_run"]
                            + CONNECTOR_TOOL_HELP["gcp_instance_power"])
        # Gmail is the one connector advertised even when it is unconfigured.
        # Hidden, the model concludes mail is outside the product and answers
        # "I can't read email" — true of that session, wrong about CodeForge,
        # and it leaves the user nothing to act on (the report behind this had
        # SMTP set up and assumed that covered reading). Listed with the
        # NOT-CONNECTED note — and guarded again at call time in `_run_tool` —
        # the same question yields "connect your mailbox" instead.
        help_lines += (CONNECTOR_TOOL_HELP["gmail_search"]
                       + CONNECTOR_TOOL_HELP["gmail_read_message"]
                       + CONNECTOR_TOOL_HELP["gmail_labels"])
        if not self.get_gmail():
            help_lines += CONNECTOR_TOOL_HELP["gmail_not_connected"]
        if self.get_notifiers():
            write_lines += CONNECTOR_TOOL_HELP["send_notification"]
        if self.get_specialists() is not None:
            write_lines += RAG_TOOL_HELP
        system = CHAT_SYSTEM.replace("{connected_tools}", help_lines)
        write_block = (
            f"CONNECTOR WRITES (always staged, never immediate):\n{write_lines}"
            "WRITES ARE PROPOSALS, NEVER IMMEDIATE — every tool above only "
            "STAGES a pending action and shows the user a card with a preview; "
            "it does not touch GitHub/Jira/Confluence/CI-CD/notification "
            "channels/the knowledge base. The user clicks Approve or Discard on "
            "the card — that is the only path that executes anything. When you "
            "call one of these tools, tell the user what you proposed and "
            "that it is awaiting their "
            "approval, then STOP — never say the action was done, and never "
            "retry the same write hoping it executes; approval happens in the "
            "UI, not by you calling the tool again.\n"
        ) if write_lines else ""
        system = system.replace("{write_tools}", write_block)
        # Appended last so it is the final word in the prompt: it deliberately
        # overrides the formatting guidance above ("lead with the answer, then
        # give full detail"), which otherwise reads as licence to elaborate on
        # top of a passage that already answered the question.
        if self._knowledge_grounded():
            system += "\n" + KNOWLEDGE_GROUNDING
        return system

    def _knowledge_grounded(self) -> bool:
        """Whether to answer from ingested documents first. Defaults to True
        when no settings are wired (the SDK and most tests construct the manager
        directly) — grounded is the safer default, and a caller that wants
        blending can say so."""
        settings = self.get_settings()
        return bool(getattr(settings, "chat_knowledge_grounded", True))

    def _progress(self, conversation_id: str, detail: str, kind: str = "info") -> None:
        """Live 'what am I doing' feed for the UI (chat.progress events).

        Two consumers, deliberately different:

        - The **bus** event is live and lossy. The UI polls it on a timer, so a
          step shorter than one poll interval is never seen — fine, because its
          only job is to keep a working indicator honest about the current
          phase.
        - The **buffer** is complete and durable. Every step of the turn is
          kept here and written onto the assistant message by `_save`, so the
          account of how an answer was produced outlives the request that
          produced it. Without that, "what did it actually do?" is answerable
          only by someone watching the screen at the time.

        `kind` classifies the step (retrieval / knowledge / tool / tool_result /
        model) so the UI can render provenance differently from narration; it
        rides along on the bus event too, for consumers that want it.
        """
        step = {"detail": detail, "kind": kind, "ts": time.time()}
        steps = self._steps.setdefault(conversation_id, [])
        steps.append(step)
        # A pathological tool loop must not turn one message row into an
        # unbounded blob; the oldest steps are the least interesting.
        if len(steps) > MAX_TURN_STEPS:
            del steps[:-MAX_TURN_STEPS]
        if self.bus:
            self.bus.publish("chat.progress", conversation_id=conversation_id,
                             detail=detail, kind=kind)

    def create(self, repo_id: str | None, title: str = "") -> dict:
        cid = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO conversations (id, repo_id, title, created_at) VALUES (?,?,?,?)",
                        (cid, repo_id, title or "New conversation", time.time()))
        return {"id": cid, "repo_id": repo_id, "title": title}

    def list(self, repo_id: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM conversations", ()
        if repo_id:
            sql, params = sql + " WHERE repo_id=?", (repo_id,)
        return [dict(r) for r in self.db.query(sql + " ORDER BY created_at DESC LIMIT 50", params)]

    def delete(self, conversation_id: str) -> dict:
        """Delete one conversation and everything reachable only through it.

        Order matters and is not incidental: `messages.conversation_id` is a
        real foreign key and the schema has no `ON DELETE CASCADE`, with
        `PRAGMA foreign_keys=ON`. Deleting the conversation row first does not
        orphan the messages — it raises, and the delete fails outright.

        Beyond the two tables, a conversation owns pending actions (including
        connector writes awaiting approval) and possibly a share binding. Those
        live in document stores that SQLite knows nothing about, so nothing
        cleans them up implicitly; missing them leaves approvals nobody can
        reach and a share pointing at a transcript that no longer exists.

        Returns what was removed rather than a bare boolean, so the caller can
        report it and an audit entry can record it.
        """
        row = self.db.query_one("SELECT id FROM conversations WHERE id=?",
                                (conversation_id,))
        if row is None:
            raise KeyError(f"no conversation {conversation_id!r}")

        counted = self.db.query_one(
            "SELECT COUNT(*) AS n FROM messages WHERE conversation_id=?",
            (conversation_id,))
        message_count = int(counted["n"]) if counted is not None else 0

        self.db.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
        self.db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))

        pending_removed = 0
        if self.pending is not None:
            pending_removed = self.pending.delete_for_conversation(conversation_id)
        shares = self._shares()
        unbound = bool(shares and shares.unbind_conversation(conversation_id))

        # A turn in flight for this conversation would otherwise keep writing
        # steps against an id that no longer exists.
        self._steps.pop(conversation_id, None)

        return {"id": conversation_id, "deleted": True, "messages": message_count,
                "pending_actions": pending_removed, "share_binding_removed": unbound}

    def clear(self, repo_id: str | None = None, include_shared: bool = False) -> dict:
        """Delete conversations in bulk — the "clear history" action.

        Two choices worth stating, because both are the difference between a
        useful button and a destructive one:

        *Shared conversations are spared by default.* A conversation started
        through a public share link belongs to a visitor, carries a captured
        lead, and is a record of a business interaction. An operator clearing
        their own chat history almost never means "and delete the enquiries
        strangers sent me". `include_shared=True` is available and is an
        explicit, separate decision.

        *It does not reuse `list()`.* That method caps at 50 rows for the
        picker; clearing through it would delete the newest 50 and silently
        leave the rest, which is the worst possible outcome for an action whose
        entire promise is that nothing is left.
        """
        sql = "SELECT id FROM conversations"
        params: tuple = ()
        if repo_id:
            sql, params = sql + " WHERE repo_id=?", (repo_id,)
        ids = [r["id"] for r in self.db.query(sql, params)]

        shares = self._shares()
        deleted, preserved, messages = 0, 0, 0
        for cid in ids:
            if not include_shared and shares and shares.is_shared_conversation(cid):
                preserved += 1
                continue
            try:
                result = self.delete(cid)
            except KeyError:                    # raced with another deleter
                continue
            deleted += 1
            messages += result["messages"]
        return {"deleted": deleted, "preserved_shared": preserved,
                "messages": messages, "scope": repo_id or "all"}

    def _shares(self):
        """The share service, or None when chat was wired without one (tests,
        and any embedding that does not expose public links)."""
        return self._get_shares() if self._get_shares else None

    def history(self, conversation_id: str, limit: int = 100) -> list[dict]:
        """Messages oldest-first, each answer carrying the steps that produced it.

        `steps` is always a list, empty for messages saved before the trace
        existed and for turns that took no visible action — the UI should not
        have to distinguish "no trace recorded" from "nothing happened", and
        neither reading is worth a different rendering.
        """
        rows = self.db.query(
            "SELECT role, content, created_at, steps_json FROM messages "
            "WHERE conversation_id=? ORDER BY id LIMIT ?", (conversation_id, limit))
        out = []
        for row in rows:
            msg = dict(row)
            raw = msg.pop("steps_json", None)
            try:
                msg["steps"] = json.loads(raw) if raw else []
            except (TypeError, ValueError):
                msg["steps"] = []
            out.append(msg)
        return out

    def _workflow_catalog_context(self, text: str, history: list[dict]) -> str:
        """Supply the catalog proactively for workflow-design turns.

        Chat's tool protocol is text-only for the Codex CLI provider. Asking
        that provider to first request a catalog adds an avoidable round trip
        and it sometimes mistakes the empty CLI sandbox for an unavailable
        platform capability. The catalog is local, stable for the request,
        and does not need model discretion to retrieve, so attach a compact
        authoritative copy before asking it to design the flow.
        """
        if self.get_flows() is None or self.get_flow_runs() is None:
            return ""
        direct_request = bool(_WORKFLOW_WORD_RE.search(text)
                              and _WORKFLOW_DESIGN_RE.search(text))
        prior_user_requested_flow = any(
            m.get("role") == "user" and _WORKFLOW_WORD_RE.search(m.get("content", ""))
            for m in history[:-1])
        follow_up = bool(prior_user_requested_flow
                         and _WORKFLOW_DESIGN_RE.search(text)
                         and re.search(r"\b(?:it|one|this|that)\b", text, re.I))
        if not (direct_request or follow_up):
            return ""
        return (
            "WORKFLOW STEP CATALOG (already retrieved by CodeForge; it is available):\n"
            f"{_compact_node_catalog()}\n\n"
            "For this workflow-design request, use only these node types. Do not say the "
            "catalog, workflow tools, or repository is unavailable because the CLI sandbox "
            "has no files. The catalog above is authoritative. If the requested outcome is "
            "specific enough, reply with ONLY a propose_flow tool-call JSON object now; do "
            "not call list_node_types again. Ask one concise question only when a material "
            "workflow choice is genuinely missing."
        )

    def _prepare(self, conversation_id: str, text: str, repo_id: str | None) -> tuple[str | None, list[dict]]:
        convo = self.db.query_one("SELECT * FROM conversations WHERE id=?", (conversation_id,))
        if not convo:
            raise KeyError("conversation not found")
        repo_id = repo_id or convo["repo_id"]
        self._save(conversation_id, "user", text)

        needs_repo_context, needs_knowledge_context = _context_needed(text)

        context = ""
        if repo_id and needs_repo_context:
            self._progress(conversation_id, "searching the code graph and vector index…",
                           kind="retrieval")
            ctx = self.retriever.retrieve(repo_id, text, k=6)
            context = ctx.as_prompt(max_chars=14000)
            files = ctx.file_list()
            self._progress(conversation_id,
                           f"retrieved {len(ctx.snippets)} snippet(s) from "
                           f"{len(files)} file(s): {', '.join(files[:3])}"
                           + ("…" if len(files) > 3 else ""), kind="retrieval")

        kb_context = ""
        if self.knowledge and needs_knowledge_context:
            try:
                kb_context = self.knowledge.as_context(text, k=4)
            except Exception:  # noqa: BLE001 — knowledge must never break chat
                kb_context = ""
            if kb_context:
                self._progress(conversation_id, "found relevant knowledge entries…",
                               kind="knowledge")

        history = self.history(conversation_id, limit=20)
        # An answer's tool trace is replayed with it. Within a turn the loop
        # feeds each TOOL RESULT back to the model, but that lives in a local
        # list that dies with the turn — so on the next turn the model saw only
        # its own prose and had to reconstruct (or invent) what the tools had
        # returned. A follow-up like "which account did you read?" was
        # unanswerable for exactly that reason. (_prepare_shared needs none of
        # this: the shared-link path runs no tool loop, so it has no steps.)
        messages = []
        for m in history:
            if m["role"] not in ("user", "assistant"):
                continue
            content = m["content"]
            if m["role"] == "assistant":
                trace = _replayed_steps(m.get("steps") or [])
                if trace:
                    content = f"{content}\n\n{trace}"
            messages.append({"role": m["role"], "content": content})
        workflow_catalog = self._workflow_catalog_context(text, history)
        if context or kb_context or workflow_catalog:
            parts = []
            if context:
                parts.append(f"RETRIEVED CONTEXT:\n{context}")
            if kb_context:
                parts.append(f"KNOWLEDGE (cite as [KB:scope:title]):\n{kb_context}")
            if workflow_catalog:
                parts.append(workflow_catalog)
            messages[-1] = {"role": "user",
                            "content": "\n\n".join(parts) + f"\n\nQUESTION:\n{text}"}
        return repo_id, messages

    def send(self, conversation_id: str, text: str, repo_id: str | None = None) -> dict:
        repo_id, messages = self._prepare(conversation_id, text, repo_id)
        self._progress(conversation_id, "asking the model…", kind="model")
        system = self._system_prompt()
        reply = self.llm.complete(system, messages, max_tokens=4000,
                                  conversation_id=conversation_id)
        reply = self._maybe_run_tool(conversation_id, repo_id, messages, reply, system, text)
        self._save(conversation_id, "assistant", reply)
        return {"conversation_id": conversation_id, "reply": reply}

    def send_stream(self, conversation_id: str, text: str, repo_id: str | None = None):
        """Like send(), but yields the reply as text deltas as they arrive.

        A turn is either 100% tool-call JSON or 100% a user-facing answer
        (the system prompt enforces this — never mixed), so we can peek at
        the first non-whitespace character of each turn: if it's '{' the
        turn is buffered silently and fed through the existing tool loop
        instead of leaking raw JSON into the chat; otherwise chunks are
        forwarded live as the model produces them.
        """
        repo_id, messages = self._prepare(conversation_id, text, repo_id)
        system = self._system_prompt()
        reply = ""
        # CLI-backed providers are agentic CLIs prone to protocol drift — a
        # turn can mix prose with the tool JSON ("I'll pull up your boards
        # first. {\"tool\": ...}"), which the first-char peek classifies as
        # prose and streams verbatim: raw JSON leaks into the chat AND the
        # tool never runs (observed live with claude_local/Opus). Buffer
        # their turns so an embedded call is recovered before anything
        # reaches the browser; API-key providers keep low-latency streaming.
        buffer_for_tool_recovery = self.llm.name in (
            "codex", "claude_local", "codex_local", "bridge", "copilot")
        for step in range(9):  # 1 initial turn + up to 8 tool round-trips
            self._progress(conversation_id, "asking the model…", kind="model")
            chunks: list[str] = []
            pending = ""
            is_tool_call: bool | None = None
            for chunk in self.llm.stream(system, messages, max_tokens=4000,
                                         conversation_id=conversation_id):
                chunks.append(chunk)
                if is_tool_call is None:
                    pending += chunk
                    if not pending.strip():
                        continue
                    is_tool_call = pending.lstrip().startswith("{")
                    if not is_tool_call and not buffer_for_tool_recovery:
                        yield pending
                        pending = ""
                elif not is_tool_call and not buffer_for_tool_recovery:
                    yield chunk
            reply = "".join(chunks)

            call = (self._parse_tool_call(reply) if is_tool_call
                    else self._find_embedded_tool_call(reply)
                    if buffer_for_tool_recovery else None)
            # A normal answer can legitimately start with a JSON code example.
            # We buffer candidate tool calls so their protocol JSON never
            # flashes in the UI, but must return it if it was not actually a
            # valid tool request.
            if is_tool_call and call is None:
                yield reply
                break
            if call is None:
                if buffer_for_tool_recovery:
                    yield reply
                break
            if not self._tool_is_justified(call, text):
                self._progress(conversation_id, "answering without an unnecessary tool…",
                               kind="model")
                reply = self._reply_without_tool(system, messages, reply, call)
                yield reply
                break
            args = call.get("args", {})
            arg_hint = _arg_hint(args)
            self._progress(conversation_id, f"running tool {call['tool']}({arg_hint})…",
                           kind="tool")
            result = self._run_tool(repo_id, call, conversation_id)
            self._progress(conversation_id, _result_preview(call["tool"], result),
                           kind="tool_result")
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"TOOL RESULT:\n{result[:8000]}\n\nNow answer the user."},
            ]

        if self._parse_tool_call(reply) is not None:
            # Budget exhausted mid-protocol. The pending call already ran at
            # the end of the last iteration; demand a plain-text wrap-up so
            # raw tool JSON never reaches the chat.
            self._progress(conversation_id, "asking the model…", kind="model")
            messages = messages[:-1] + [
                {"role": "user", "content": messages[-1]["content"]
                 + " Do not request another tool."}]
            final = self.llm.complete(system, messages, max_tokens=4000,
                                      conversation_id=conversation_id)
            reply = (final if self._parse_tool_call(final) is None else
                     "I hit the per-turn tool limit before I could summarize — "
                     "the last action did run. Ask me to continue if anything "
                     "is missing.")
            yield reply

        self._save(conversation_id, "assistant", reply)

    # ---- shared read-only links ---------------------------------------------

    def _prepare_shared(self, conversation_id: str, text: str,
                        repo_id: str | None, kb_scope: str,
                        citations: list | None = None) -> list[dict]:
        """Retrieval + prompt assembly for a shared link.

        A trimmed sibling of `_prepare()`: the same grounding, but the knowledge
        lookup is restricted to the one granted scope, and the workflow catalog
        is never attached — a public visitor has no business enumerating which
        automations exist, and could not run them anyway.

        `citations`, when given, collects the structured source records behind
        the knowledge block — see `KnowledgeService.as_context`. It is what lets
        a share link show "answered from these documents" without the visitor
        having to read `[KB:...]` markers out of the prose.
        """
        convo = self.db.query_one("SELECT * FROM conversations WHERE id=?",
                                  (conversation_id,))
        if not convo:
            raise KeyError("conversation not found")
        self._save(conversation_id, "user", text)

        needs_repo_context, needs_knowledge_context = _context_needed(text)
        parts = []
        if repo_id and needs_repo_context:
            ctx = self.retriever.retrieve(repo_id, text, k=6)
            if body := ctx.as_prompt(max_chars=14000):
                parts.append(f"RETRIEVED CONTEXT:\n{body}")
        if self.knowledge and kb_scope and needs_knowledge_context:
            try:
                kb = self.knowledge.as_context(text, k=4, scopes=[kb_scope],
                                               citations=citations)
            except Exception:  # noqa: BLE001 — knowledge must never break chat
                kb = ""
                if citations is not None:
                    # A half-filled list would advertise sources for a block
                    # that never reached the model.
                    citations.clear()
            if kb:
                parts.append(f"KNOWLEDGE (cite as [KB:scope:title]):\n{kb}")

        history = self.history(conversation_id, limit=20)
        messages = [{"role": m["role"], "content": m["content"]}
                    for m in history if m["role"] in ("user", "assistant")]
        if parts:
            messages[-1] = {"role": "user",
                            "content": "\n\n".join(parts) + f"\n\nQUESTION:\n{text}"}
        return messages

    def send_shared_stream(self, conversation_id: str, text: str,
                           repo_id: str | None = None, kb_scope: str = "",
                           outcome: dict | None = None):
        """One read-only turn for a shared link, yielded as text deltas.

        This is the security boundary for public links: there is **no tool
        loop**, so no path exists from a share to a write tool, flow authoring,
        a connector, or any file the retriever has not already indexed. If the
        model emits protocol JSON anyway it is suppressed, never executed.

        `outcome`, if given, has `{"no_answer": bool}` written into it once the
        stream is exhausted: True when the model signalled that the retrieved
        material did not answer the question. It is an out-parameter and not a
        return value because this is a generator — a `return` here is reachable
        only through `StopIteration.value`, and the caller is an NDJSON route
        that has to emit the flag *after* the last delta but still inside the
        same response. One mutable dict beats making every caller drive the
        generator by hand.

        `outcome["citations"]` rides the same dict for the same reason: the
        structured sources the answer was grounded on, so the caller can show
        them next to the reply. Unlike `no_answer` it is known before the first
        delta (retrieval happens up front), so it is written immediately —
        which also means it survives a stream that fails half way.

        The sentinel itself is stripped from both the deltas and the persisted
        message, so it exists nowhere a visitor, an operator reading the
        transcript, or a later turn's history can see it. Only the flag and one
        step in the turn's trace survive.
        """
        citations: list[dict] = []
        messages = self._prepare_shared(conversation_id, text, repo_id, kb_scope,
                                        citations=citations)
        if outcome is not None:
            outcome["citations"] = citations
        raw: list[str] = []
        shown: list[str] = []
        held = ""
        pending = ""
        looks_like_json: bool | None = None
        for chunk in self.llm.stream(SHARED_CHAT_SYSTEM, messages, max_tokens=4000):
            raw.append(chunk)
            if looks_like_json is None:
                pending += chunk
                if not pending.strip():
                    continue
                looks_like_json = pending.lstrip().startswith("{")
                if looks_like_json:
                    continue
                chunk, pending = pending, ""
            elif looks_like_json:
                continue
            out, held = _split_sentinel(held + chunk)
            if out:
                shown.append(out)
                yield out
        reply = "".join(raw)
        no_answer = NO_ANSWER_SENTINEL in reply

        if looks_like_json:
            # A turn opening with '{' was buffered, so nothing has reached the
            # visitor yet. Protocol JSON gets refused; a legitimate JSON answer
            # (a config example, say) is released unchanged. A false refusal is
            # a far better failure here than a leaked or executed tool call.
            if (self._parse_tool_call(reply) is not None
                    or self._find_embedded_tool_call(reply) is not None):
                reply = _SHARED_TOOL_REFUSAL
                no_answer = False   # a refusal is not a gap in the material
            else:
                reply, _ = _split_sentinel(reply, final=True)
            yield reply
        else:
            tail, _ = _split_sentinel(held, final=True)
            if tail:
                shown.append(tail)
                yield tail
            reply = "".join(shown)

        if no_answer:
            # Recorded before `_save`, which drains the buffer onto the
            # assistant message — that is what makes the flag outlive the
            # request, so a lead submitted later can be attached to the
            # question that produced it.
            self._progress(conversation_id,
                           "the shared material did not answer this question",
                           kind=NO_ANSWER_STEP)
        if outcome is not None:
            outcome["no_answer"] = no_answer
        self._save(conversation_id, "assistant", reply)

    def _maybe_run_tool(self, conversation_id: str, repo_id: str | None,
                        messages: list[dict], reply: str, system: str, text: str,
                        max_steps: int = 8) -> str:
        for step in range(max_steps):
            call = self._parse_tool_call(reply) or self._find_embedded_tool_call(reply)
            if call is None:
                return reply
            if not self._tool_is_justified(call, text):
                self._progress(conversation_id, "answering without an unnecessary tool…",
                               kind="model")
                return self._reply_without_tool(system, messages, reply, call)
            args = call.get("args", {})
            arg_hint = _arg_hint(args)
            self._progress(conversation_id, f"running tool {call['tool']}({arg_hint})…",
                           kind="tool")
            result = self._run_tool(repo_id, call, conversation_id)
            self._progress(conversation_id, _result_preview(call["tool"], result),
                           kind="tool_result")
            demand = ("Now answer the user." if step < max_steps - 1 else
                      "Now answer the user. Do not request another tool.")
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"TOOL RESULT:\n{result[:8000]}\n\n{demand}"},
            ]
            self._progress(conversation_id, "asking the model…", kind="model")
            reply = self.llm.complete(system, messages, max_tokens=4000,
                                      conversation_id=conversation_id)
        if self._parse_tool_call(reply) is not None:
            # Still asking for tools after the budget: never leak protocol
            # JSON into the chat.
            reply = ("I hit the per-turn tool limit before I could summarize — "
                     "the last action did run. Ask me to continue if anything "
                     "is missing.")
        return reply

    @staticmethod
    def _tool_is_justified(call: dict, text: str) -> bool:
        """Reject tool calls that cannot add information for this prompt.

        The model is instructed to be selective, but this small runtime guard
        prevents an over-eager model from turning a general prompt into a
        repository/vector search. Connector and workflow tools retain their
        existing explicit-request rules in the system prompt; their usefulness
        cannot be inferred from code/knowledge intent alone.
        """
        tool = str(call.get("tool") or "")
        wants_repo, wants_knowledge = _context_needed(text)
        if tool in {"search_code", "read_file", "neighbors"}:
            return wants_repo
        if tool == "rag_review":
            return wants_repo or wants_knowledge
        return not _CASUAL_PROMPT_RE.fullmatch(text.strip())

    def _reply_without_tool(self, system: str, messages: list[dict], reply: str,
                            call: dict) -> str:
        """Recover a natural-language answer without executing an invalid call."""
        tool = str(call.get("tool") or "tool")
        direct_system = (system + "\n\nThe proposed " + tool +
                         " call is not needed for this prompt. Answer directly "
                         "in natural language. Do not call any tool.")
        answer = self.llm.complete(direct_system, messages, max_tokens=4000)
        if self._parse_tool_call(answer) or self._find_embedded_tool_call(answer):
            return "I can answer that directly, without querying any tools."
        return answer

    @staticmethod
    def _parse_tool_call(reply: str) -> dict | None:
        stripped = reply.strip()
        if not (stripped.startswith("{") and '"tool"' in stripped[:60]):
            return None
        try:
            call = extract_json(stripped)
            return call if isinstance(call, dict) and "tool" in call else None
        except ValueError:
            return None

    @staticmethod
    def _find_embedded_tool_call(reply: str) -> dict | None:
        """Last-resort recovery for a reply that violates the ONLY-JSON
        contract — some models (observed on the Codex CLI backend) narrate
        their plan in prose and/or wrap the call in a ```json fence instead
        of replying with nothing but the object, so the strict starts-with-'{'
        check in _parse_tool_call never fires and the call streams to the
        user as visible text. Scan for a {"tool": ...} object anywhere in the
        reply so it still executes instead of stranding the user mid-explanation
        with raw protocol JSON. Not used for detection during streaming —
        only after a completed, already-imperfect reply."""
        if '"tool"' not in reply:
            return None
        for start in (m.start() for m in re.finditer(r"\{", reply)):
            if '"tool"' not in reply[start:start + 200]:
                continue
            try:
                call = extract_json(reply[start:])
            except ValueError:
                continue
            if isinstance(call, dict) and "tool" in call:
                return call
        return None

    def _resolve_repo(self, args: dict, repo_id: str | None) -> tuple[dict, str]:
        """Repo dict + remote URL for a connector tool call: an explicit
        args['repo'] wins (id, name, or pasted URL); otherwise fall back to
        the conversation's repo, same "don't repeat what's already known"
        pattern the flow shapes use for their Repository field."""
        ref = str(args.get("repo") or repo_id or "").strip()
        if not ref:
            raise ValueError("no repository — pass args.repo or attach one to the conversation")
        repo = self.resolver.repo_reference(ref) if self.resolver is not None else None
        if repo is None and self.get_repo is not None:
            repo = self.get_repo(ref)
        if not repo or not repo.get("url"):
            raise ValueError(f"repository {ref!r} has no remote URL")
        return repo, repo["url"]

    def _git_browser_for(self, url: str):
        """Resolve the configured git provider that can actually browse this
        URL (issues/PRs/comments) — github.com repos need GitHub configured,
        gitlab.com (or a self-hosted GitLab host) repos need GitLab. Neither
        provider can browse a repo hosted on the other's service, no matter
        which is configured, so this is a host match, not a fallback chain."""
        host = url.lower()
        if "gitlab" in host:
            return self.get_gitlab()
        return self.get_github()

    def _flow_action(self, conversation_id: str, action: str, flow: dict,
                     run_id: str = "", **extra) -> None:
        """Announce a chat-driven flow change on the bus — the chat UI renders
        these as workflow cards (open in studio / view run / approve draft)
        under the reply. `extra` carries per-action payload (a proposed draft's
        id + full graph, a discarded draft's id)."""
        if self.bus:
            self.bus.publish("chat.flow_action", conversation_id=conversation_id,
                             action=action, flow_id=flow.get("id", ""),
                             flow_name=flow.get("name", ""), run_id=run_id, **extra)

    # ---------------- draft approval (REST-driven) -----------------------
    def _load_draft(self, conversation_id: str, draft_id: str) -> dict:
        """Fetch a flow_draft pending action, enforcing ownership. Raises
        KeyError if it does not exist or belongs to another conversation."""
        if self.pending is None:
            raise KeyError("draft store unavailable")
        draft = self.pending.get(draft_id)
        if (draft is None or draft.get("conversation_id") != conversation_id
                or draft.get("kind") != "flow_draft"):
            raise KeyError(f"draft {draft_id} not found")
        return draft

    def list_drafts(self, conversation_id: str) -> list[dict]:
        """Pending flow drafts for a conversation (newest first) — lets the UI
        restore preview cards after a reload."""
        if self.pending is None:
            return []
        return self.pending.list(conversation_id, kind="flow_draft",
                                 status="pending")

    def save_draft(self, conversation_id: str, draft_id: str) -> dict:
        """Persist a proposed workflow to the FlowStore and mark the draft
        saved. Raises KeyError (unknown/foreign draft) or ValueError (draft
        already saved/discarded)."""
        flows = self.get_flows()
        if flows is None:
            raise ValueError("workflow authoring is not available")
        draft = self._load_draft(conversation_id, draft_id)
        if draft["status"] != "pending":
            raise ValueError(f"draft {draft_id} is already {draft['status']}")
        payload = draft["payload"]
        flow = flows.create(payload["name"], payload["nodes"], payload["edges"],
                            description=payload.get("description",
                                                    "created from Agent Chat"))
        self.pending.set_status(draft_id, "saved")
        # existing "created" card shape so a saved draft looks like any other
        # chat-created flow (Open in Studio); draft_id lets the UI correlate.
        self._flow_action(conversation_id, "created", flow, draft_id=draft_id)
        return flow

    def discard_draft(self, conversation_id: str, draft_id: str) -> dict:
        """Drop a proposed workflow without persisting. Raises KeyError
        (unknown/foreign) or ValueError (already saved/discarded)."""
        draft = self._load_draft(conversation_id, draft_id)
        if draft["status"] != "pending":
            raise ValueError(f"draft {draft_id} is already {draft['status']}")
        self.pending.set_status(draft_id, "discarded")
        self._flow_action(conversation_id, "draft_discarded", {},
                          draft_id=draft_id)
        return {"discarded": True, "draft_id": draft_id}

    # ---------------- generic pending-action approval (writes + rag fixes) --
    # Part 2 (connector_write) and Part 3 (rag_fix) both stage a PendingActions
    # record and resolve it through this ONE family — kept general rather than
    # duplicating save/discard per kind. REST exposes it as
    # /api/conversations/{cid}/pending/{id}/approve|discard; the earlier
    # /writes/{id}/approve|discard names from the spec are thin aliases in
    # api/app.py so both URLs work.
    _EXECUTABLE_KINDS = ("connector_write", "rag_fix")

    def _load_pending(self, conversation_id: str, pending_id: str,
                      kinds: tuple[str, ...] = _EXECUTABLE_KINDS) -> dict:
        """Fetch a pending action, enforcing ownership + kind. Raises KeyError
        if it does not exist, belongs to another conversation, or isn't one of
        the expected kinds."""
        if self.pending is None:
            raise KeyError("pending-action store unavailable")
        action = self.pending.get(pending_id)
        if (action is None or action.get("conversation_id") != conversation_id
                or action.get("kind") not in kinds):
            raise KeyError(f"pending action {pending_id} not found")
        return action

    def list_pending(self, conversation_id: str,
                     kinds: tuple[str, ...] = _EXECUTABLE_KINDS) -> list[dict]:
        """Pending connector-write / rag-fix actions for a conversation
        (newest first) — lets the UI restore approval cards after a reload."""
        if self.pending is None:
            return []
        out = []
        for kind in kinds:
            out.extend(self.pending.list(conversation_id, kind=kind, status="pending"))
        return sorted(out, key=lambda d: d["created_at"], reverse=True)

    def approve_pending(self, conversation_id: str, pending_id: str) -> dict:
        """Execute a staged connector write or rag fix NOW, via the container
        getters (re-checked so a policy change since propose still blocks it),
        and mark it saved. Raises KeyError (unknown/foreign) or ValueError
        (already actioned). Raises RuntimeError if execution fails — the
        action stays pending so the user can retry or discard."""
        action = self._load_pending(conversation_id, pending_id)
        if action["status"] != "pending":
            raise ValueError(f"pending action {pending_id} is already {action['status']}")
        payload = action["payload"]
        if action["kind"] == "connector_write":
            outcome = self._execute_write(payload)
        else:
            outcome = self._execute_rag_fix(payload)
        self.pending.set_status(pending_id, "saved")
        event = "write_executed" if action["kind"] == "connector_write" else "rag_fix_executed"
        self._pending_action_event(conversation_id, event, pending_id,
                                   payload.get("preview", ""), outcome=outcome)
        return {"executed": True, "pending_id": pending_id, "outcome": outcome}

    def discard_pending(self, conversation_id: str, pending_id: str) -> dict:
        """Drop a staged connector write or rag fix without executing it.
        Raises KeyError (unknown/foreign) or ValueError (already actioned)."""
        action = self._load_pending(conversation_id, pending_id)
        if action["status"] != "pending":
            raise ValueError(f"pending action {pending_id} is already {action['status']}")
        self.pending.set_status(pending_id, "discarded")
        event = "write_discarded" if action["kind"] == "connector_write" else "rag_fix_discarded"
        self._pending_action_event(conversation_id, event, pending_id,
                                   action["payload"].get("preview", ""))
        return {"discarded": True, "pending_id": pending_id}

    def _pending_action_event(self, conversation_id: str, action: str, pending_id: str,
                              preview: str, **extra) -> None:
        """Announce a connector-write / rag-fix state change on the SAME bus
        topic flow cards use (chat.flow_action) — the chat UI already polls it,
        so approval cards ride along for free."""
        if self.bus:
            self.bus.publish("chat.flow_action", conversation_id=conversation_id,
                             action=action, pending_id=pending_id, preview=preview, **extra)

    def _stage_pending(self, conversation_id: str, kind: str, payload: dict,
                       proposed_action: str, *, supersede: bool = False,
                       extra: dict | None = None) -> dict:
        """Stage one pending action and announce it. `supersede` discards any
        still-pending action of the same kind first (connector writes: only
        one in flight makes sense per conversation; rag fixes: each fix is its
        own record, never superseded — see _propose_rag_fixes)."""
        if supersede:
            for old_id in self.pending.supersede_pending(conversation_id, kind):
                event = "write_discarded" if kind == "connector_write" else "rag_fix_discarded"
                self._pending_action_event(conversation_id, event, old_id, "")
        action = self.pending.create(conversation_id, kind, payload)
        self._pending_action_event(conversation_id, proposed_action, action["id"],
                                   payload.get("preview", ""), **(extra or {}))
        return action

    # ---------------- connector writes (Part 2) ---------------------------
    def _stage_write(self, conversation_id: str, tool: str, args: dict,
                     connector: str, preview: str) -> str:
        """Stage a connector write tool call as a pending action instead of
        running it. A fresh write proposal supersedes any still-pending write
        in the conversation (only one in-flight write makes sense at a time)."""
        if self.pending is None:
            return "error: proposing connector writes is not available on this deployment"
        payload = {"tool": tool, "args": args, "preview": preview, "connector": connector}
        action = self._stage_pending(conversation_id, "connector_write", payload,
                                     "write_proposed", supersede=True,
                                     extra={"tool": tool, "connector": connector})
        return json.dumps({
            "proposed": True, "pending_id": action["id"], "tool": tool,
            "preview": preview,
            "note": ("Shown to the user as an approval card; PENDING their "
                     "approval. Nothing was sent to " + connector + ". Tell the "
                     "user what you proposed and stop — do not call this tool "
                     "again for the same action."),
        })

    def _execute_write(self, payload: dict) -> dict:
        """Run a staged connector write for real, re-resolving the connector
        (so a token change or policy toggle since propose time is honored).
        Raises RuntimeError with a readable message on any failure."""
        tool, args, connector = payload["tool"], payload["args"], payload["connector"]
        try:
            if tool == "github_comment":
                _, url = self._resolve_repo(args, None)
                gh = self._git_browser_for(url)
                if gh is None:
                    raise RuntimeError("GitHub/GitLab is not configured for this repository's "
                                       "host, or it is disabled by policy")
                return gh.comment_on_issue(url, int(args["number"]), str(args["body"]))
            if tool == "github_create_issue":
                _, url = self._resolve_repo(args, None)
                gh = self._git_browser_for(url)
                if gh is None:
                    raise RuntimeError("GitHub/GitLab is not configured for this repository's "
                                       "host, or it is disabled by policy")
                return gh.create_issue(url, str(args["title"]), str(args.get("body", "")),
                                       labels=args.get("labels") or None)
            if tool == "ticket_comment":
                tracker = self.get_tracker()
                if tracker is None:
                    raise RuntimeError("no issue tracker configured or it is disabled by policy")
                return tracker.add_comment(str(args["key"]), str(args["body"]))
            if tool == "ticket_transition":
                tracker = self.get_tracker()
                if tracker is None:
                    raise RuntimeError("no issue tracker configured or it is disabled by policy")
                return tracker.transition_issue(str(args["key"]), str(args["to"]))
            if tool == "confluence_publish":
                confluence = self.get_confluence()
                if confluence is None:
                    raise RuntimeError("Confluence is not configured or is disabled by policy")
                return confluence.publish_page(
                    str(args["title"]), str(args["body"]),
                    space=str(args.get("space") or ""), page_id=str(args.get("page_id") or ""))
            if tool == "trigger_ci":
                cicd = self.get_cicd()
                if cicd is None:
                    raise RuntimeError("no CI/CD provider configured or it is disabled by policy")
                repo_url = ""
                if args.get("repo"):
                    _, repo_url = self._resolve_repo(args, None)
                return cicd.trigger(str(args["pipeline"]), ref=str(args.get("ref") or ""),
                                    inputs=args.get("inputs") or {}, repo_url=repo_url)
            if tool == "gcp_build_run":
                gcp = self.get_gcp()
                if gcp is None:
                    raise RuntimeError("Google Cloud is not configured or is disabled by policy")
                trigger = str(args["trigger"])
                project = str(args.get("project") or "")
                if not re.fullmatch(r"[0-9a-f-]{8,}", trigger):
                    # not id-shaped — resolve a name to an id via list_build_triggers
                    matches = [t for t in gcp.list_build_triggers(project=project)
                              if t.get("name") == trigger]
                    if not matches:
                        raise RuntimeError(f"no build trigger named {trigger!r}")
                    if len(matches) > 1:
                        raise RuntimeError(f"multiple build triggers named {trigger!r} — "
                                           "use its id instead")
                    trigger = matches[0]["id"]
                return gcp.run_build_trigger(trigger, project=project,
                                             branch=str(args.get("branch") or ""))
            if tool == "gcp_instance_power":
                gcp = self.get_gcp()
                if gcp is None:
                    raise RuntimeError("Google Cloud is not configured or is disabled by policy")
                return gcp.set_instance_power(
                    str(args["instance"]), str(args["zone"]),
                    str(args.get("action") or "").lower() == "start",
                    project=str(args.get("project") or ""))
            if tool == "send_notification":
                notifiers = self.get_notifiers()
                if not notifiers:
                    raise RuntimeError("no notification channel configured or it "
                                       "is disabled by policy")
                channel = str(args.get("channel") or "").strip()
                targets = ([n for n in notifiers if n.name == channel] if channel
                          else notifiers)
                if channel and not targets:
                    raise RuntimeError(f"{channel!r} is not connected or was "
                                       "disabled by policy since this was proposed")
                title, message = str(args.get("title", "")), str(args.get("message", ""))
                results = {n.name: n.notify(title, message) for n in targets}
                if not any(results.values()):
                    raise RuntimeError(f"send failed on every channel: {results}")
                return {"sent": results}
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001 — surfaced to the caller as a 502
            raise RuntimeError(f"{connector} write failed: {exc}") from exc
        raise RuntimeError(f"unknown write tool {tool!r}")

    def _github_write_preview(self, tool: str, args: dict, repo_ref: str) -> str:
        if tool == "github_comment":
            return (f"Comment on {repo_ref} issue/PR #{args.get('number')}:\n\n"
                    f"{args.get('body', '')}")
        labels = args.get("labels") or []
        label_txt = f" [labels: {', '.join(labels)}]" if labels else ""
        return (f"Create GitHub issue on {repo_ref}{label_txt}:\n"
                f"Title: {args.get('title', '')}\n\n{args.get('body', '')}")

    def _run_write_tool(self, tool: str, args: dict, repo_id: str | None,
                        conversation_id: str) -> str:
        """Build a human-readable preview and stage the write — never executes."""
        try:
            if tool in ("github_comment", "github_create_issue"):
                repo, url = self._resolve_repo(args, repo_id)
                if self._git_browser_for(url) is None:
                    return "error: GitHub/GitLab is not configured for this repository's host (Settings → Connectors)"
                args = {**args, "repo": url}
                preview = self._github_write_preview(tool, args, repo.get("name") or url)
                return self._stage_write(conversation_id, tool, args, "github", preview)
            if tool in ("ticket_comment", "ticket_transition"):
                if self.get_tracker() is None:
                    return "error: no issue tracker configured (Settings → Connectors)"
                if tool == "ticket_comment":
                    preview = f"Comment on {args.get('key')}:\n\n{args.get('body', '')}"
                else:
                    preview = f"Transition {args.get('key')} → {args.get('to')}"
                return self._stage_write(conversation_id, tool, args, "tracker", preview)
            if tool == "confluence_publish":
                if self.get_confluence() is None:
                    return "error: Confluence is not configured (Settings → Connectors) " \
                           "— Notion has no publish support, only search"
                mode = "Update" if args.get("page_id") else "Create"
                target = args.get("page_id") or args.get("space") or "(default space)"
                preview = (f"{mode} Confluence page ({target}):\n"
                          f"Title: {args.get('title', '')}\n\n{args.get('body', '')}")
                return self._stage_write(conversation_id, tool, args, "confluence", preview)
            if tool == "trigger_ci":
                if self.get_cicd() is None:
                    return "error: no CI/CD provider configured (Settings → Connectors)"
                where = f" on {args.get('repo')}" if args.get("repo") else ""
                ref = f" @ {args.get('ref')}" if args.get("ref") else ""
                preview = f"Trigger CI pipeline {args.get('pipeline')!r}{where}{ref}"
                return self._stage_write(conversation_id, tool, args, "cicd", preview)
            if tool == "gcp_build_run":
                if self.get_gcp() is None:
                    return "error: Google Cloud is not configured (Settings → Connectors)"
                project = f" in project {args.get('project')}" if args.get("project") else ""
                branch = args.get("branch") or "main"
                preview = (f"Run Cloud Build trigger {args.get('trigger')!r}{project} "
                          f"on branch {branch!r}")
                return self._stage_write(conversation_id, tool, args, "gcp", preview)
            if tool == "gcp_instance_power":
                if self.get_gcp() is None:
                    return "error: Google Cloud is not configured (Settings → Connectors)"
                action = str(args.get("action") or "").lower()
                if action not in ("start", "stop"):
                    return "error: action must be 'start' or 'stop'"
                project = f" (project {args.get('project')})" if args.get("project") else ""
                preview = (f"{action.capitalize()} Compute Engine instance "
                          f"{args.get('instance')!r} in zone {args.get('zone')!r}{project}")
                return self._stage_write(conversation_id, tool, args, "gcp", preview)
            if tool == "send_notification":
                notifiers = self.get_notifiers()
                if not notifiers:
                    return "error: no notification channel configured (Settings → Connectors)"
                channel = str(args.get("channel") or "").strip()
                # State each channel's REAL destination in the preview (email
                # recipients come from SMTP config, not from the model) — an
                # ungrounded preview left the model to narrate a recipient,
                # and it invented a plausible-looking wrong address.
                def _target(n):
                    to = ", ".join(getattr(n, "recipients", []) or [])
                    return f"{n.name} → {to}" if to else n.name
                if channel:
                    matched = [n for n in notifiers if n.name == channel]
                    if not matched:
                        available = ", ".join(sorted(n.name for n in notifiers))
                        return (f"error: {channel!r} is not connected — connected "
                                f"channels: {available}")
                    target_desc = _target(matched[0])
                else:
                    target_desc = "every connected channel (" + \
                        ", ".join(sorted(_target(n) for n in notifiers)) + ")"
                preview = (f"Notify {target_desc}:\n"
                          f"{args.get('title', '')}\n\n{args.get('message', '')}")
                return self._stage_write(conversation_id, tool, args, "notify", preview)
        except ValueError as exc:
            return f"tool error: {exc}"
        return "unknown tool"

    WRITE_TOOLS = ("github_comment", "github_create_issue",
                   "ticket_comment", "ticket_transition", "confluence_publish",
                   "trigger_ci", "send_notification",
                   "gcp_build_run", "gcp_instance_power")

    # ---------------- RAG review + fixes (Part 3) --------------------------
    def _rag_fix_preview(self, finding: dict) -> str:
        location = str(finding.get("location", "")).strip()
        loc_txt = f" [{location}]" if location else ""
        head = f"{finding.get('issue', '')}{loc_txt}"
        fix = finding.get("fix")
        if isinstance(fix, dict):
            # the preview must state EXACTLY what approval will do
            if fix.get("type") == "kb_add":
                body = fix.get("content", "")
                body = body if len(body) <= 400 else body[:400] + "…"
                return (f"{head}\nWill add {fix.get('scope', 'team')} KB entry "
                        f"“{fix.get('title', '')}”:\n{body}")
            if fix.get("type") == "kb_delete":
                return f"{head}\nWill delete KB entry {fix.get('entry_id', '')}"
            if fix.get("type") == "reindex":
                return f"{head}\nWill re-index the repository"
        action = str(finding.get("recommendation", "")).strip() or "(no recommendation given)"
        return f"{head}\nProposed fix: {action}"

    def _run_rag_review_tool(self, args: dict, repo_id: str | None,
                             conversation_id: str) -> str:
        """Run the RAG specialist and stage each actionable (medium/high)
        finding as its own pending rag_fix — one card per fix, none superseding
        another, so the user can approve some and discard others independently."""
        specialists = self.get_specialists()
        if specialists is None or self.pending is None:
            return "error: the RAG review agent is not available on this deployment"
        repo_ref = args.get("repo_id") or repo_id or ""
        report = specialists.run("rag", str(args.get("scope") or "retrieval quality review"),
                                 repo_id=str(repo_ref) if repo_ref else "")
        staged = []
        for finding in report.get("findings", []):
            if finding.get("severity") not in ("high", "medium"):
                continue  # low-severity hygiene notes are informational only
            fix = finding.get("fix")
            if isinstance(fix, dict) and fix.get("type") == "manual":
                continue  # only a human can act — report it, don't card it
            preview = self._rag_fix_preview(finding)
            payload = {"finding": finding, "preview": preview, "repo_id": repo_ref}
            action = self._stage_pending(conversation_id, "rag_fix", payload,
                                         "rag_fixes_proposed", supersede=False)
            staged.append({"pending_id": action["id"], "preview": preview})
        # one combined announcement carrying the full list (in addition to the
        # per-fix _pending_action_event already emitted by _stage_pending) so
        # the UI can render them as a single "N fixes proposed" group if it
        # wants to, while still being able to key off individual pending_ids.
        if self.bus and staged:
            self.bus.publish("chat.flow_action", conversation_id=conversation_id,
                             action="rag_fixes_proposed", fixes=staged)
        return json.dumps({
            "reviewed": True, "verdict": report.get("verdict", ""),
            "summary": report.get("summary", ""), "fixes_proposed": staged,
            "note": ("Each fix is a separate approval card PENDING the user — "
                     "nothing was changed in the knowledge base or index yet. "
                     "Summarize the findings and stop; do not call this tool "
                     "again for the same review.") if staged else
                    "No actionable (medium/high) findings — nothing staged.",
        })

    def _execute_rag_fix(self, payload: dict) -> dict:
        """Apply an approved rag fix. Preferred path: the finding carries a
        structured, pre-validated "fix" (the rag guide requires one; the
        sanitizer only passes known shapes) and it is applied exactly as the
        approval card previewed it. Findings without one fall back to keyword
        mapping of the free-text recommendation — kept for older reports."""
        finding = payload["finding"]
        if self.knowledge is None:
            raise RuntimeError("knowledge service is not available")
        fix = finding.get("fix")
        if isinstance(fix, dict) and fix.get("type"):
            if fix["type"] == "kb_add":
                doc = self.knowledge.add(
                    fix.get("scope", "team"), fix["title"], fix["content"],
                    tags=["rag-fix"],
                    source={"type": "rag_fix", "issue": finding.get("issue", "")})
                return {"action": "kb_upserted", "scope": fix.get("scope", "team"),
                        "id": doc["id"]}
            if fix["type"] == "kb_delete":
                for scope in ("personal", "team", "org"):
                    for entry in self.knowledge.list(scope):
                        if entry["id"] == fix["entry_id"]:
                            self.knowledge.delete(scope, entry["id"])
                            return {"action": "deleted", "scope": scope,
                                    "id": entry["id"]}
                raise RuntimeError(
                    f"KB entry {fix['entry_id']!r} no longer exists")
            if fix["type"] == "reindex":
                repo_id = payload.get("repo_id") or ""
                if not repo_id:
                    raise RuntimeError("reindex fix has no repo_id to run against")
                return {"action": "reindex_requested", "repo_id": repo_id}
            # "manual" is never staged (see _run_rag_review_tool); anything
            # else was stripped by the sanitizer — fall through to keywords.
        recommendation = str(finding.get("recommendation", "")).lower()
        location = str(finding.get("location", "")).strip()
        if "delete" in recommendation or "remove" in recommendation or "stale" in recommendation:
            for scope in ("personal", "team", "org"):
                for entry in self.knowledge.list(scope):
                    if entry["id"] == location or entry["title"] == location:
                        self.knowledge.delete(scope, entry["id"])
                        return {"action": "deleted", "scope": scope, "id": entry["id"]}
            raise RuntimeError(f"could not resolve KB entry to delete from location {location!r}")
        if "reindex" in recommendation:
            repo_id = payload.get("repo_id") or ""
            if not repo_id:
                raise RuntimeError("reindex fix has no repo_id to run against")
            return {"action": "reindex_requested", "repo_id": repo_id}
        # default: add/update a KB entry capturing the recommendation so the
        # gap the RAG agent found becomes retrievable.
        title = location or str(finding.get("issue", "RAG fix"))[:80]
        doc = self.knowledge.add(
            "team", title, str(finding.get("recommendation", "")),
            tags=["rag-fix"], source={"type": "rag_fix", "issue": finding.get("issue", "")})
        return {"action": "kb_upserted", "scope": "team", "id": doc["id"]}

    def _propose_flow(self, args: dict, conversation_id: str) -> str:
        """Stage a workflow the model designed as a pending draft (kind
        flow_draft) WITHOUT persisting it to the FlowStore, and announce it on
        the bus so the chat UI can preview it. The user approves via the chat
        card (POST .../drafts/{id}/save), which is the only path that actually
        creates the flow. A fresh proposal supersedes any still-pending draft in
        the same conversation so the UI only ever shows the newest as pending."""
        if self.pending is None:
            return ("error: proposing workflows is not available on this "
                    "deployment")
        nodes, edges = _normalize_flow_graph(args.get("nodes") or [],
                                             args.get("edges") or [])
        # Validate now so the model can correct a bad graph before the user
        # ever sees a card — mirrors what flows.create would reject on save.
        from codeforge.flows.model import validate_definition
        validate_definition(nodes, edges)
        name = str(args.get("name") or "Chat workflow")
        description = str(args.get("description") or "proposed from Agent Chat")
        required_inputs = _detect_required_inputs(nodes)
        payload = {"name": name, "description": description,
                   "nodes": nodes, "edges": edges,
                   "required_inputs": required_inputs}
        superseded = self.pending.supersede_pending(conversation_id, "flow_draft")
        for old_id in superseded:
            self._flow_action(conversation_id, "draft_discarded", {}, draft_id=old_id)
        draft = self.pending.create(conversation_id, "flow_draft", payload)
        self._flow_action(conversation_id, "proposed",
                          {"name": name}, draft_id=draft["id"],
                          nodes=nodes, edges=edges,
                          required_inputs=required_inputs, description=description)
        return json.dumps({
            "proposed": True, "draft_id": draft["id"], "name": name,
            "nodes": [n["id"] for n in nodes],
            "required_inputs": required_inputs,
            "note": ("Draft shown to the user as a preview card. It does NOT "
                     "exist in the Studio yet — the user must click 'Save to "
                     "Studio' on the card to create it. Describe the workflow "
                     "and which fields you set; do not claim it was saved."),
        })

    def _run_flow_tool(self, tool: str, args: dict, repo_id: str | None,
                       conversation_id: str) -> str:
        flows = self.get_flows()
        runner = self.get_flow_runs()
        if flows is None or runner is None:
            return "error: workflow authoring is not available on this deployment"
        if tool == "list_node_types":
            from codeforge.flows.nodes import describe_node_types
            catalog = [{"type": t["type"], "title": t["title"],
                        "category": t["category"], "description": t["description"],
                        "gate": t["gate"],
                        "fields": [{k: f[k] for k in
                                    ("name", "label", "kind", "required", "options",
                                     "source", "help") if f.get(k) or k in ("name", "required")}
                                   for f in t["fields"] if not f.get("advanced")]}
                       for t in describe_node_types() if not t.get("hidden")]
            hint = {"conversation_repo_id": repo_id} if repo_id else {}
            return json.dumps({**hint, "node_types": catalog})
        if tool == "list_flows":
            return json.dumps([{"id": f["id"], "name": f["name"],
                                "description": f.get("description", ""),
                                "nodes": f.get("node_count", 0),
                                "version": f.get("version", 1)}
                               for f in flows.list()])
        if tool == "get_flow":
            f = flows.get(str(args.get("flow_id", "")))
            return json.dumps({k: f.get(k) for k in
                               ("id", "name", "description", "nodes", "edges", "version")})
        # create_flow is an ALIAS for propose_flow in chat: the model can never
        # silently persist a workflow — every design is staged as a draft the
        # user must approve in the chat card. (The REST POST /api/flows path is
        # unaffected and still persists directly.)
        if tool in ("propose_flow", "create_flow"):
            return self._propose_flow(args, conversation_id)
        if tool == "update_flow":
            flow_id = str(args.get("flow_id", ""))
            head = flows.get(flow_id)
            nodes, edges = args.get("nodes"), args.get("edges")
            if nodes is not None or edges is not None:
                nodes, edges = _normalize_flow_graph(
                    nodes if nodes is not None else head["nodes"],
                    edges if edges is not None else head["edges"])
            per_node = args.get("node_config") or {}
            if per_node:
                nodes = [dict(n) for n in (nodes if nodes is not None else head["nodes"])]
                edges = edges if edges is not None else head["edges"]
                known = {n["id"] for n in nodes}
                unknown = [nid for nid in per_node if nid not in known]
                if unknown:
                    return (f"error: no node(s) {unknown} in flow {flow_id}; "
                            f"it has {sorted(known)}")
                for n in nodes:
                    if n["id"] in per_node and isinstance(per_node[n["id"]], dict):
                        n["config"] = {**n.get("config", {}), **per_node[n["id"]]}
            flow = flows.update(
                flow_id, name=args.get("name"), nodes=nodes, edges=edges,
                description=args.get("description"), change_note="edited from Agent Chat")
            self._flow_action(conversation_id, "updated", flow)
            return json.dumps({"updated": True, "flow_id": flow["id"],
                               "name": flow["name"], "version": flow["version"]})
        if tool == "run_flow":
            flow_id = str(args.get("flow_id", ""))
            inputs = args.get("inputs") if isinstance(args.get("inputs"), dict) else {}
            run = runner.start(flow_id, {k: str(v) for k, v in inputs.items()})
            self._flow_action(conversation_id, "run_started",
                              {"id": flow_id, "name": run.get("flow_name", "")},
                              run_id=run["id"])
            return json.dumps({"started": True, "run_id": run["id"],
                               "flow_name": run.get("flow_name", ""),
                               "status": run.get("status", "running"),
                               "note": "the user can watch it under Studio → run"})
        return "unknown tool"

    FLOW_TOOLS = ("list_node_types", "list_flows", "get_flow", "propose_flow",
                  "create_flow", "update_flow", "run_flow")

    GCP_SERVICES = ("buckets", "objects", "run", "compute", "gke", "functions",
                    "sql", "pubsub", "secrets", "service_accounts", "builds",
                    "build_triggers", "bq_datasets")

    def _run_gcp_resources(self, gcp, args: dict) -> str:
        """Dispatch gcp_resources to the matching provider method — one
        compact chat tool instead of one tool per GCP service."""
        service = str(args.get("service") or "").strip().lower()
        if service not in self.GCP_SERVICES:
            return (f"error: unknown service {service!r} — valid values: "
                    f"{', '.join(self.GCP_SERVICES)}")
        project = str(args.get("project", ""))
        limit = int(args.get("limit", 50))
        if service == "buckets":
            return json.dumps(gcp.list_buckets(project=project, limit=limit))
        if service == "objects":
            bucket = str(args.get("bucket") or "")
            if not bucket:
                return "error: service=objects requires args.bucket"
            return json.dumps(gcp.list_bucket_objects(
                bucket, prefix=str(args.get("prefix", "")), limit=limit))
        if service == "run":
            return json.dumps(gcp.list_run_services(
                project=project, region=str(args.get("region", "") or "-"), limit=limit))
        if service == "compute":
            return json.dumps(gcp.list_compute_instances(project=project, limit=limit))
        if service == "gke":
            return json.dumps(gcp.list_gke_clusters(project=project))
        if service == "functions":
            return json.dumps(gcp.list_functions(project=project, limit=limit))
        if service == "sql":
            return json.dumps(gcp.list_sql_instances(project=project))
        if service == "pubsub":
            return json.dumps(gcp.list_pubsub_topics(project=project, limit=limit))
        if service == "secrets":
            return json.dumps(gcp.list_secrets(project=project, limit=limit))
        if service == "service_accounts":
            return json.dumps(gcp.list_service_accounts(project=project))
        if service == "builds":
            return json.dumps(gcp.list_builds(project=project, limit=limit))
        if service == "build_triggers":
            return json.dumps(gcp.list_build_triggers(project=project))
        return json.dumps(gcp.list_bq_datasets(project=project))

    #: A mail search answers "what arrived" — one line per message is enough
    #: for that, and full bodies for 25 hits would crowd out the rest of the
    #: turn's context. The full text is one gmail_read_message away.
    GMAIL_SNIPPET_CHARS = 200
    GMAIL_BODY_CHARS = 4000
    GMAIL_MAX_RESULTS = 25

    @staticmethod
    def _gmail_int(value, default: int | None) -> int | None:
        """A model routinely sends a number as a string ("limit": "10"), and
        occasionally as prose. Coerce, and fall back rather than failing the
        whole call over one malformed filter."""
        if value in (None, ""):
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _run_gmail_search(self, gmail, args: dict, account: str = "") -> str:
        """gmail_search: newest-first previews, never bodies."""
        limit = max(1, min(self.GMAIL_MAX_RESULTS,
                           self._gmail_int(args.get("limit"), 10)))
        messages = gmail.search(
            sender=str(args.get("sender") or "") or None,
            subject=str(args.get("subject") or "") or None,
            label=str(args.get("label") or "") or None,
            query=str(args.get("query") or "") or None,
            limit=limit,
            include_body=False,
            # Two spellings of the same window: "7d"/"2w"/"6m"/"1y" (or a bare
            # number of days) and the older day count. Unparseable values are
            # dropped by the connector, so pass them through unvalidated.
            newer_than=str(args.get("newer_than") or "") or None,
            newer_than_days=self._gmail_int(args.get("newer_than_days"), None))
        hits = [{"id": m.get("id", ""), "subject": m.get("subject", ""),
                 "from": m.get("from", ""), "date": m.get("date", ""),
                 "labels": m.get("labels", []),
                 "snippet": str(m.get("snippet") or "")[:self.GMAIL_SNIPPET_CHARS]}
                for m in messages]
        return (json.dumps({"account": account, "messages": hits}) if hits
                else f"no matching mail found in {account}")

    def _run_gmail_read_message(self, gmail, args: dict, account: str = "") -> str:
        """gmail_read_message: one message's full text, bounded."""
        message_id = str(args.get("message_id") or "").strip()
        if not message_id:
            return "error: gmail_read_message requires args.message_id (from gmail_search)"
        message = gmail.get_message(message_id, include_body=True)
        body = str(message.get("body_text") or "")
        if len(body) > self.GMAIL_BODY_CHARS:
            body = (body[:self.GMAIL_BODY_CHARS]
                    + f"\n\n[truncated at {self.GMAIL_BODY_CHARS} characters — "
                      "open the message in Gmail for the rest]")
        # body_html is deliberately dropped: it is the same text wrapped in
        # markup the model cannot use and the context window cannot afford.
        return json.dumps({
            "account": account,
            "id": message.get("id", ""), "thread_id": message.get("thread_id", ""),
            "from": message.get("from", ""), "to": message.get("to", ""),
            "subject": message.get("subject", ""), "date": message.get("date", ""),
            "labels": message.get("labels", []), "url": message.get("url", ""),
            "body_text": body})

    def _run_tool(self, repo_id: str | None, call: dict,
                  conversation_id: str = "") -> str:
        args = call.get("args", {})
        tool = call["tool"]
        try:
            if tool in self.FLOW_TOOLS:
                return self._run_flow_tool(tool, args, repo_id, conversation_id)
            if tool in self.WRITE_TOOLS:
                return self._run_write_tool(tool, args, repo_id, conversation_id)
            if tool == "rag_review":
                return self._run_rag_review_tool(args, repo_id, conversation_id)
            if tool == "connector_status":
                catalog = self.get_connector_catalog()
                return json.dumps([
                    {"id": c["id"], "kind": c["kind"], "title": c["title"],
                     "configured": c["configured"], "active": c["active"],
                     "disabled_by_policy": c.get("disabled", False)}
                    for c in catalog])
            if tool == "search_code":
                if not repo_id:
                    return "error: no repository attached to this conversation"
                ctx = self.retriever.retrieve(repo_id, str(args.get("query", "")), k=6)
                return ctx.as_prompt(max_chars=8000)
            if tool == "read_file":
                if not repo_id:
                    return "error: no repository attached to this conversation"
                root = self.retriever._roots.get(repo_id)
                if not root:
                    return "error: repo root unknown"
                from pathlib import Path
                lines = (Path(root) / args["path"]).read_text(errors="replace").splitlines()
                start, end = int(args.get("start", 1)), int(args.get("end", 200))
                body = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[start-1:end], start-1))
                return f"{args['path']}:\n{body}"
            if tool == "neighbors":
                if not repo_id:
                    return "error: no repository attached to this conversation"
                adj = self.graph.neighbors(str(args.get("node_id", "")), limit=30)
                return json.dumps([{"name": a["node"].qualified_name, "kind": a["node"].kind,
                                    "edge": a["edge_kind"], "dir": a["direction"]} for a in adj])
            if tool == "github_issues":
                _, url = self._resolve_repo(args, repo_id)
                gh = self._git_browser_for(url)
                if gh is None:
                    return "error: GitHub/GitLab is not configured for this repository's host (Settings → Connectors)"
                issues = gh.list_issues(url, state=str(args.get("state") or "open"),
                                        labels=str(args.get("labels") or ""),
                                        limit=int(args.get("limit") or 20))
                return json.dumps(issues[:20])
            if tool == "github_issue":
                _, url = self._resolve_repo(args, repo_id)
                gh = self._git_browser_for(url)
                if gh is None:
                    return "error: GitHub/GitLab is not configured for this repository's host (Settings → Connectors)"
                return json.dumps(gh.get_issue(url, int(args["number"])))
            if tool == "github_prs":
                _, url = self._resolve_repo(args, repo_id)
                gh = self._git_browser_for(url)
                if gh is None:
                    return "error: GitHub/GitLab is not configured for this repository's host (Settings → Connectors)"
                prs = gh.list_pull_requests(url, state=str(args.get("state") or "open"),
                                            limit=int(args.get("limit") or 20))
                return json.dumps(prs[:20])
            if tool == "ticket_fetch":
                tracker = self.get_tracker()
                if tracker is None:
                    return "error: no issue tracker configured (Settings → Connectors)"
                return json.dumps(tracker.get_issue(str(args["key"])))
            if tool == "list_tickets":
                tracker = self.get_tracker()
                if tracker is None:
                    return "error: no issue tracker configured (Settings → Connectors)"
                tickets = tracker.list_issues(
                    project=str(args.get("project") or ""),
                    assignee=str(args.get("assignee") or ""),
                    status=str(args.get("status") or ""),
                    limit=int(args.get("limit") or 30))
                return json.dumps(tickets) if tickets else "no matching tickets found"
            if tool == "list_boards":
                tracker = self.get_tracker()
                if tracker is None:
                    return "error: no issue tracker configured (Settings → Connectors)"
                try:
                    boards = tracker.list_boards()
                except NotImplementedError:
                    return (f"error: {tracker.name} has no boards/projects — "
                            "call list_tickets without a project filter instead")
                return json.dumps(boards) if boards else "no boards/projects found"
            if tool == "confluence_search":
                connectors = self.get_doc_connectors()
                if not connectors:
                    return "error: no document connector configured (Settings → Connectors)"
                query = str(args.get("query", "")).lower()
                hits = []
                for c in connectors:
                    for page in c.fetch(limit=50):
                        if query in page["title"].lower() or query in page["content"].lower():
                            hits.append({"title": page["title"], "url": page.get("url", ""),
                                        "excerpt": page["content"][:800]})
                        if len(hits) >= 8:
                            break
                return json.dumps(hits) if hits else "no matching pages found"
            if tool == "ci_status":
                cicd = self.get_cicd()
                if cicd is None:
                    return "error: no CI/CD provider configured (Settings → Connectors)"
                repo_url = ""
                if args.get("repo"):
                    _, repo_url = self._resolve_repo(args, repo_id)
                return json.dumps(cicd.run_status(str(args["run_id"]), repo_url=repo_url))
            if tool in ("gcp_projects", "gcp_buckets", "gcp_run_services",
                       "gcp_resources", "gcp_logs"):
                gcp = self.get_gcp()
                if gcp is None:
                    return ("error: Google Cloud is not configured (Settings → "
                            "Connectors → Google Cloud: paste a service-account "
                            "key or sign in with `gcloud auth login`)")
                if tool == "gcp_projects":
                    return json.dumps(gcp.list_projects(
                        limit=int(args.get("limit", 30))))
                if tool == "gcp_buckets":  # back-compat; no longer advertised
                    return json.dumps(gcp.list_buckets(
                        project=str(args.get("project", ""))))
                if tool == "gcp_run_services":  # back-compat; no longer advertised
                    return json.dumps(gcp.list_run_services(
                        project=str(args.get("project", "")),
                        region=str(args.get("region", "") or "-")))
                if tool == "gcp_logs":
                    return json.dumps(gcp.read_logs(
                        project=str(args.get("project", "")),
                        filter=str(args.get("filter", "")),
                        severity=str(args.get("severity", "")),
                        hours=int(args.get("hours", 1)),
                        limit=int(args.get("limit", 30))))
                return self._run_gcp_resources(gcp, args)
            if tool in ("gmail_search", "gmail_read_message", "gmail_labels"):
                gmail = self.get_gmail()
                if gmail is None:
                    return ("error: Gmail is not connected — add the Gmail "
                            "credentials in Settings → Connectors → Gmail")
                # Every mail result names the mailbox it came from. Without
                # it the model cannot answer "which account are you reading
                # from?" and — as it did — invents a connected integration
                # that was never configured. Cheap: one cached lookup.
                account = getattr(gmail, "address", "") or "(unknown account)"
                if tool == "gmail_search":
                    return self._run_gmail_search(gmail, args, account)
                if tool == "gmail_read_message":
                    return self._run_gmail_read_message(gmail, args, account)
                labels = gmail.labels()
                return (json.dumps({"account": account, "labels": labels})
                        if labels else f"no labels found in {account}")
        except Exception as exc:  # noqa: BLE001 — tool errors go back to the model
            return f"tool error: {exc}"
        return "unknown tool"

    def _save(self, conversation_id: str, role: str, content: str) -> None:
        """Persist one message, attaching the turn's step trace to the answer.

        The buffer lifecycle rides on this method rather than on the individual
        entry points because every path — `send`, `send_stream`, the shared
        read-only stream — already funnels through here. A user message opens a
        turn and therefore clears whatever a previous, possibly abandoned, turn
        left behind; an assistant message closes it and takes the steps with
        it. A path that produces no steps (the shared link, which runs no tool
        loop) simply stores nothing.
        """
        if role == "user":
            self._steps.pop(conversation_id, None)
        steps = self._steps.pop(conversation_id, []) if role == "assistant" else []
        self.db.execute("INSERT INTO messages (conversation_id, role, content, created_at, "
                        "steps_json) VALUES (?,?,?,?,?)",
                        (conversation_id, role, content, time.time(),
                         json.dumps(steps) if steps else None))
