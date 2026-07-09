"""Flow definitions: a directed acyclic node/edge graph, stored as versioned
documents in the 'flows' storage purpose (same immutable-snapshot versioning
as the prompt library — rollback copies an old version forward).

Node: {id, type, label, config: {...}, x, y}   (x/y are designer coordinates)
Edge: {source, target, when}  — `when` gates the edge on the source node's
      output: "" always follows; "true"/"false" follow a condition's result.

Config values may reference earlier node outputs with {{node_id.dotted.path}};
`render_value` resolves them against the run context at execution time.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from codeforge.storage.base import DocumentStore

HEADS = "definitions"
VERSIONS = "versions"

PATH_RE = re.compile(r"\{\{\s*([\w][\w.]*)\s*\}\}")


# ---------------- templating -------------------------------------------------

def resolve_path(context: dict, path: str) -> Any:
    cur: Any = context
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def render_value(value: Any, context: dict) -> Any:
    """Fill {{node.path}} placeholders from the run context. A string that is
    exactly one placeholder returns the raw value (dict/list/number survive);
    otherwise placeholders are stringified into the surrounding text."""
    if isinstance(value, str):
        lone = PATH_RE.fullmatch(value.strip())
        if lone:
            resolved = resolve_path(context, lone.group(1))
            return "" if resolved is None else resolved

        def sub(m: re.Match) -> str:
            resolved = resolve_path(context, m.group(1))
            if resolved is None:
                return ""
            return resolved if isinstance(resolved, str) else json.dumps(resolved)
        return PATH_RE.sub(sub, value)
    if isinstance(value, dict):
        return {k: render_value(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [render_value(v, context) for v in value]
    return value


# ---------------- graph validation -------------------------------------------

def topological_order(nodes: list[dict], edges: list[dict]) -> list[str]:
    """Kahn's algorithm; raises ValueError on cycles. Start-like nodes (no
    incoming edges) keep their declaration order for deterministic runs."""
    ids = [n["id"] for n in nodes]
    incoming: dict[str, int] = {i: 0 for i in ids}
    outgoing: dict[str, list[str]] = {i: [] for i in ids}
    for e in edges:
        outgoing[e["source"]].append(e["target"])
        incoming[e["target"]] += 1
    queue = [i for i in ids if incoming[i] == 0]
    order: list[str] = []
    while queue:
        nid = queue.pop(0)
        order.append(nid)
        for tgt in outgoing[nid]:
            incoming[tgt] -= 1
            if incoming[tgt] == 0:
                queue.append(tgt)
    if len(order) != len(ids):
        stuck = sorted(set(ids) - set(order))
        raise ValueError(f"flow contains a cycle involving: {stuck}")
    return order


CONTEXT_KINDS = ("repo", "kb_scope", "note", "doc")


def validate_context(context: list[dict]) -> None:
    """Workflow-level context sources: the same shape ContextAggregator
    consumes — {kind, ref, enabled?, priority?, label?, origin?, url?}."""
    if not isinstance(context, list):
        raise ValueError("context must be a list of source objects")
    for src in context:
        if not isinstance(src, dict):
            raise ValueError("each context source must be an object")
        if src.get("kind") not in CONTEXT_KINDS:
            raise ValueError(f"unknown context source kind {src.get('kind')!r}; "
                             f"allowed: {list(CONTEXT_KINDS)}")
        if not str(src.get("ref", "")).strip():
            raise ValueError(f"context source ({src['kind']}) needs a ref")


def validate_definition(nodes: list[dict], edges: list[dict]) -> None:
    from codeforge.flows.nodes import NODE_SPECS
    if not nodes:
        raise ValueError("flow needs at least one node")
    ids = [n.get("id", "") for n in nodes]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("node ids must be unique and non-empty")
    if "flow" in ids:
        raise ValueError("node id 'flow' is reserved for workflow-level context")
    for n in nodes:
        if n.get("type") not in NODE_SPECS:
            raise ValueError(f"unknown node type {n.get('type')!r} (node {n['id']})")
    starts = [n for n in nodes if n["type"] == "start"]
    if len(starts) != 1:
        raise ValueError("flow must contain exactly one 'start' node")
    known = set(ids)
    for e in edges:
        if e.get("source") not in known or e.get("target") not in known:
            raise ValueError(f"edge {e.get('source')}→{e.get('target')} references unknown node")
        if e["source"] == e["target"]:
            raise ValueError(f"self-loop on node {e['source']}")
    topological_order(nodes, edges)  # raises on cycles


# ---------------- versioned definition store ---------------------------------

class FlowStore:
    """CRUD + immutable version history for flow definitions (mirrors the
    prompt library's versioning: every save snapshots, rollback copies
    forward as a new version)."""

    def __init__(self, store: DocumentStore):
        self.store = store

    def create(self, name: str, nodes: list[dict], edges: list[dict],
               description: str = "", tags: list[str] | None = None,
               context: list[dict] | None = None) -> dict:
        if not name.strip():
            raise ValueError("flow name is required")
        validate_definition(nodes, edges)
        validate_context(context or [])
        fid = uuid.uuid4().hex[:12]
        return self._write(fid, name=name, description=description, tags=tags or [],
                           nodes=nodes, edges=edges, context=context or [],
                           version=1, change_note="created")

    def update(self, flow_id: str, name: str | None = None, nodes: list[dict] | None = None,
               edges: list[dict] | None = None, description: str | None = None,
               tags: list[str] | None = None, context: list[dict] | None = None,
               change_note: str = "") -> dict:
        head = self.get(flow_id)
        nodes = nodes if nodes is not None else head["nodes"]
        edges = edges if edges is not None else head["edges"]
        context = context if context is not None else head.get("context", [])
        validate_definition(nodes, edges)
        validate_context(context)
        return self._write(
            flow_id,
            name=name if name is not None else head["name"],
            description=description if description is not None else head["description"],
            tags=tags if tags is not None else head["tags"],
            nodes=nodes, edges=edges, context=context,
            version=head["version"] + 1,
            change_note=change_note or "edited")

    def _write(self, fid: str, **fields) -> dict:
        import time
        head = self.store.put(HEADS, fid, fields)
        self.store.put(VERSIONS, f"{fid}@{fields['version']}",
                       {**fields, "flow_id": fid, "saved_at": time.time()})
        return head

    def get(self, flow_id: str) -> dict:
        head = self.store.get(HEADS, flow_id)
        if not head:
            raise KeyError(f"flow {flow_id} not found")
        return head

    def list(self) -> list[dict]:
        rows = self.store.find(HEADS, limit=500)
        return [{k: v for k, v in r.items() if k not in ("nodes", "edges")}
                | {"node_count": len(r.get("nodes", []))} for r in rows]

    def delete(self, flow_id: str) -> None:
        head = self.get(flow_id)
        for n in range(1, head["version"] + 1):
            self.store.delete(VERSIONS, f"{flow_id}@{n}")
        self.store.delete(HEADS, flow_id)

    def versions(self, flow_id: str) -> list[dict]:
        self.get(flow_id)  # 404 on unknown id
        rows = self.store.find(VERSIONS, filters={"flow_id": flow_id}, limit=500)
        return sorted(rows, key=lambda r: r["version"], reverse=True)

    def rollback(self, flow_id: str, version: int) -> dict:
        snapshot = self.store.get(VERSIONS, f"{flow_id}@{version}")
        if not snapshot:
            raise KeyError(f"flow {flow_id} has no version {version}")
        return self.update(flow_id, name=snapshot["name"], nodes=snapshot["nodes"],
                           edges=snapshot["edges"], description=snapshot["description"],
                           tags=snapshot["tags"], context=snapshot.get("context", []),
                           change_note=f"rollback to v{version}")
