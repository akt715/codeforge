"""Conversation manager: retrieval-augmented chat about the codebase, with
persistent history and a small tool loop (search / read / graph queries)."""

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
path:line, and say so when the context is insufficient.

You may request ONE tool call per turn by replying with ONLY:
{"tool": "search_code"|"read_file"|"neighbors", "args": {...}}
- search_code: {"query": "..."}          → semantic + keyword search
- read_file:   {"path": "...", "start": 1, "end": 120}
- neighbors:   {"node_id": "..."}         → graph adjacency of a symbol
Otherwise reply to the user in markdown."""


class ConversationManager:
    def __init__(self, db: Database, llm: LLMProvider, retriever: Retriever, graph: GraphStore):
        self.db = db
        self.llm = llm
        self.retriever = retriever
        self.graph = graph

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

    def send(self, conversation_id: str, text: str, repo_id: str | None = None) -> dict:
        convo = self.db.query_one("SELECT * FROM conversations WHERE id=?", (conversation_id,))
        if not convo:
            raise KeyError("conversation not found")
        repo_id = repo_id or convo["repo_id"]
        self._save(conversation_id, "user", text)

        context = ""
        if repo_id:
            ctx = self.retriever.retrieve(repo_id, text, k=6)
            context = ctx.as_prompt(max_chars=14000)

        history = self.history(conversation_id, limit=20)
        messages = [{"role": m["role"], "content": m["content"]}
                    for m in history if m["role"] in ("user", "assistant")]
        if context:
            messages[-1] = {"role": "user",
                            "content": f"RETRIEVED CONTEXT:\n{context}\n\nQUESTION:\n{text}"}

        reply = self.llm.complete(CHAT_SYSTEM, messages, max_tokens=4000)
        reply = self._maybe_run_tool(repo_id, messages, reply)
        self._save(conversation_id, "assistant", reply)
        return {"conversation_id": conversation_id, "reply": reply}

    def _maybe_run_tool(self, repo_id: str | None, messages: list[dict], reply: str,
                        max_steps: int = 3) -> str:
        for _ in range(max_steps):
            call = self._parse_tool_call(reply)
            if call is None or not repo_id:
                return reply
            result = self._run_tool(repo_id, call)
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"TOOL RESULT:\n{result[:8000]}\n\nNow answer the user."},
            ]
            reply = self.llm.complete(CHAT_SYSTEM, messages, max_tokens=4000)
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

    def _run_tool(self, repo_id: str, call: dict) -> str:
        args = call.get("args", {})
        try:
            if call["tool"] == "search_code":
                ctx = self.retriever.retrieve(repo_id, str(args.get("query", "")), k=6)
                return ctx.as_prompt(max_chars=8000)
            if call["tool"] == "read_file":
                root = self.retriever._roots.get(repo_id)
                if not root:
                    return "error: repo root unknown"
                from pathlib import Path
                lines = (Path(root) / args["path"]).read_text(errors="replace").splitlines()
                start, end = int(args.get("start", 1)), int(args.get("end", 200))
                body = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[start-1:end], start-1))
                return f"{args['path']}:\n{body}"
            if call["tool"] == "neighbors":
                adj = self.graph.neighbors(str(args.get("node_id", "")), limit=30)
                return json.dumps([{"name": a["node"].qualified_name, "kind": a["node"].kind,
                                    "edge": a["edge_kind"], "dir": a["direction"]} for a in adj])
        except Exception as exc:  # noqa: BLE001 — tool errors go back to the model
            return f"tool error: {exc}"
        return "unknown tool"

    def _save(self, conversation_id: str, role: str, content: str) -> None:
        self.db.execute("INSERT INTO messages (conversation_id, role, content, created_at) "
                        "VALUES (?,?,?,?)", (conversation_id, role, content, time.time()))
