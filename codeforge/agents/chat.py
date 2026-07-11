"""Conversation manager: retrieval-augmented chat about the codebase, with
persistent history and a small tool loop (search / read / graph queries /
connected-tool lookups)."""

from __future__ import annotations

import json
import time
import uuid

from codeforge.agents.retriever import Retriever
from codeforge.db import Database
from codeforge.graph.base import GraphStore
from codeforge.llm.base import LLMProvider, extract_json

CHAT_SYSTEM = """TASK:chat
You are CodeForge, an engineering assistant with deep knowledge of the
user's repository, retrieved for you below. Answer precisely, cite files as
path:line, and say so when the context is insufficient. When KNOWLEDGE
entries are provided, use them and cite them as [KB:scope:title].

You may request ONE tool call per turn by replying with ONLY:
{"tool": "<name>", "args": {...}}
- search_code: {"query": "..."}          → semantic + keyword search
- read_file:   {"path": "...", "start": 1, "end": 120}
- neighbors:   {"node_id": "..."}         → graph adjacency of a symbol
{connected_tools}Otherwise reply to the user in markdown."""

# Declared once so the system prompt only advertises tools whose connector is
# actually configured — a tool CodeForge can't run must not appear as an
# option, or the model will "helpfully" call it and get a config-missing error.
CONNECTOR_TOOL_HELP = {
    "github_issues": '- github_issues: {"repo": "...", "state": "open"}   '
                     "→ list GitHub issues on a repo (id, name, or URL)\n",
    "github_issue": '- github_issue: {"repo": "...", "number": 42}        '
                    "→ fetch one GitHub issue's title/description\n",
    "github_prs": '- github_prs: {"repo": "...", "state": "open"}       '
                  "→ list GitHub pull requests on a repo\n",
    "ticket_fetch": '- ticket_fetch: {"key": "ABC-123"}                    '
                    "→ fetch an issue from Jira/Linear/the configured tracker\n",
    "confluence_search": '- confluence_search: {"query": "..."}               '
                         "→ search fetched Confluence/Notion pages by title/text\n",
}


def _arg_hint(args: dict) -> str:
    """Short human-readable summary of a tool call's args for the live
    progress feed — first non-empty field in priority order."""
    for key in ("query", "path", "node_id", "repo", "key", "number"):
        if args.get(key):
            return str(args[key])[:60]
    return ""


class ConversationManager:
    def __init__(self, db: Database, llm: LLMProvider, retriever: Retriever, graph: GraphStore,
                 bus=None, knowledge=None, get_github=None, get_tracker=None,
                 get_doc_connectors=None, resolver=None, get_repo=None):
        self.db = db
        self.llm = llm
        self.retriever = retriever
        self.graph = graph
        self.bus = bus
        self.knowledge = knowledge
        # Connected-tool access (GitHub / Jira / Linear / Confluence / Notion):
        # getters, not direct references, so a live reconfigure (new token,
        # policy change disabling a connector) takes effect on the next chat
        # turn without restarting — same pattern the flow engine uses.
        self.get_github = get_github or (lambda: None)
        self.get_tracker = get_tracker or (lambda: None)
        self.get_doc_connectors = get_doc_connectors or (lambda: [])
        self.resolver = resolver
        self.get_repo = get_repo

    def _system_prompt(self) -> str:
        """Only advertise connector tools that are actually configured (and
        allowed by org policy) right now — an unlisted tool never gets
        called, instead of the model calling it and hitting a config error."""
        help_lines = ""
        if self.get_github():
            help_lines += (CONNECTOR_TOOL_HELP["github_issues"]
                          + CONNECTOR_TOOL_HELP["github_issue"]
                          + CONNECTOR_TOOL_HELP["github_prs"])
        if self.get_tracker():
            help_lines += CONNECTOR_TOOL_HELP["ticket_fetch"]
        if self.get_doc_connectors():
            help_lines += CONNECTOR_TOOL_HELP["confluence_search"]
        return CHAT_SYSTEM.replace("{connected_tools}", help_lines)

    def _progress(self, conversation_id: str, detail: str) -> None:
        """Live 'what am I doing' feed for the UI (chat.progress events)."""
        if self.bus:
            self.bus.publish("chat.progress", conversation_id=conversation_id, detail=detail)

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

    def history(self, conversation_id: str, limit: int = 100) -> list[dict]:
        return [dict(r) for r in self.db.query(
            "SELECT role, content, created_at FROM messages WHERE conversation_id=? "
            "ORDER BY id LIMIT ?", (conversation_id, limit))]

    def _prepare(self, conversation_id: str, text: str, repo_id: str | None) -> tuple[str | None, list[dict]]:
        convo = self.db.query_one("SELECT * FROM conversations WHERE id=?", (conversation_id,))
        if not convo:
            raise KeyError("conversation not found")
        repo_id = repo_id or convo["repo_id"]
        self._save(conversation_id, "user", text)

        context = ""
        if repo_id:
            self._progress(conversation_id, "searching the code graph and vector index…")
            ctx = self.retriever.retrieve(repo_id, text, k=6)
            context = ctx.as_prompt(max_chars=14000)
            files = ctx.file_list()
            self._progress(conversation_id,
                           f"retrieved {len(ctx.snippets)} snippet(s) from "
                           f"{len(files)} file(s): {', '.join(files[:3])}"
                           + ("…" if len(files) > 3 else ""))

        kb_context = ""
        if self.knowledge:
            try:
                kb_context = self.knowledge.as_context(text, k=4)
            except Exception:  # noqa: BLE001 — knowledge must never break chat
                kb_context = ""
            if kb_context:
                self._progress(conversation_id, "found relevant knowledge entries…")

        history = self.history(conversation_id, limit=20)
        messages = [{"role": m["role"], "content": m["content"]}
                    for m in history if m["role"] in ("user", "assistant")]
        if context or kb_context:
            parts = []
            if context:
                parts.append(f"RETRIEVED CONTEXT:\n{context}")
            if kb_context:
                parts.append(f"KNOWLEDGE (cite as [KB:scope:title]):\n{kb_context}")
            messages[-1] = {"role": "user",
                            "content": "\n\n".join(parts) + f"\n\nQUESTION:\n{text}"}
        return repo_id, messages

    def send(self, conversation_id: str, text: str, repo_id: str | None = None) -> dict:
        repo_id, messages = self._prepare(conversation_id, text, repo_id)
        self._progress(conversation_id, "asking the model…")
        system = self._system_prompt()
        reply = self.llm.complete(system, messages, max_tokens=4000)
        reply = self._maybe_run_tool(conversation_id, repo_id, messages, reply, system)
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
        for step in range(4):  # 1 initial turn + up to 3 tool round-trips
            self._progress(conversation_id, "asking the model…")
            chunks: list[str] = []
            pending = ""
            is_tool_call: bool | None = None
            for chunk in self.llm.stream(system, messages, max_tokens=4000):
                chunks.append(chunk)
                if is_tool_call is None:
                    pending += chunk
                    if not pending.strip():
                        continue
                    is_tool_call = pending.lstrip().startswith("{")
                    if not is_tool_call:
                        yield pending
                        pending = ""
                elif not is_tool_call:
                    yield chunk
            reply = "".join(chunks)

            call = self._parse_tool_call(reply) if is_tool_call else None
            # A normal answer can legitimately start with a JSON code example.
            # We buffer candidate tool calls so their protocol JSON never
            # flashes in the UI, but must return it if it was not actually a
            # valid tool request.
            if is_tool_call and call is None:
                yield reply
                break
            if call is None:
                break
            args = call.get("args", {})
            arg_hint = _arg_hint(args)
            self._progress(conversation_id, f"running tool {call['tool']}({arg_hint})…")
            result = self._run_tool(repo_id, call)
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"TOOL RESULT:\n{result[:8000]}\n\nNow answer the user."},
            ]

        self._save(conversation_id, "assistant", reply)

    def _maybe_run_tool(self, conversation_id: str, repo_id: str | None,
                        messages: list[dict], reply: str, system: str,
                        max_steps: int = 3) -> str:
        for _ in range(max_steps):
            call = self._parse_tool_call(reply)
            if call is None:
                return reply
            args = call.get("args", {})
            arg_hint = _arg_hint(args)
            self._progress(conversation_id, f"running tool {call['tool']}({arg_hint})…")
            result = self._run_tool(repo_id, call)
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"TOOL RESULT:\n{result[:8000]}\n\nNow answer the user."},
            ]
            self._progress(conversation_id, "asking the model…")
            reply = self.llm.complete(system, messages, max_tokens=4000)
        return reply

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

    def _run_tool(self, repo_id: str | None, call: dict) -> str:
        args = call.get("args", {})
        tool = call["tool"]
        try:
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
                gh = self.get_github()
                if gh is None:
                    return "error: GitHub is not configured (Settings → Connectors)"
                _, url = self._resolve_repo(args, repo_id)
                issues = gh.list_issues(url, state=str(args.get("state") or "open"),
                                        labels=str(args.get("labels") or ""),
                                        limit=int(args.get("limit") or 20))
                return json.dumps(issues[:20])
            if tool == "github_issue":
                gh = self.get_github()
                if gh is None:
                    return "error: GitHub is not configured (Settings → Connectors)"
                _, url = self._resolve_repo(args, repo_id)
                return json.dumps(gh.get_issue(url, int(args["number"])))
            if tool == "github_prs":
                gh = self.get_github()
                if gh is None:
                    return "error: GitHub is not configured (Settings → Connectors)"
                _, url = self._resolve_repo(args, repo_id)
                prs = gh.list_pull_requests(url, state=str(args.get("state") or "open"),
                                            limit=int(args.get("limit") or 20))
                return json.dumps(prs[:20])
            if tool == "ticket_fetch":
                tracker = self.get_tracker()
                if tracker is None:
                    return "error: no issue tracker configured (Settings → Connectors)"
                return json.dumps(tracker.get_issue(str(args["key"])))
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
        except Exception as exc:  # noqa: BLE001 — tool errors go back to the model
            return f"tool error: {exc}"
        return "unknown tool"

    def _save(self, conversation_id: str, role: str, content: str) -> None:
        self.db.execute("INSERT INTO messages (conversation_id, role, content, created_at) "
                        "VALUES (?,?,?,?)", (conversation_id, role, content, time.time()))
