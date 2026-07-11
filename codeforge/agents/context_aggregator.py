"""Hybrid retrieval across every context source attached to a workflow.

`Retriever` (code, via the graph + vectors) and `KnowledgeService` (docs, via
vectors) are separate systems that never merge results. `ContextAggregator`
composes both — plus pinned notes, which are always included regardless of
relevance score — into one ranked context, and records which sources
contributed so the caller can show its work (explainability).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from codeforge.agents.retriever import Retriever
from codeforge.knowledge import KnowledgeService

DEFAULT_PRIORITY = 3


@dataclass
class AggregatedContext:
    query: str
    # {path, start_line, end_line, text, why, source_kind, source_ref, pinned}
    snippets: list[dict] = field(default_factory=list)
    # {kind, ref, label, count, top_score} — one entry per source that contributed
    sources_consulted: list[dict] = field(default_factory=list)
    confidence: float = 0.0  # heuristic 0-1, not a calibrated probability

    def as_prompt(self, max_chars: int = 24000) -> str:
        # pinned snippets (notes explicitly marked high-priority) always lead.
        ordered = sorted(self.snippets, key=lambda s: not s.get("pinned", False))
        parts: list[str] = []
        used = 0
        for s in ordered:
            block = (f"--- {s['path']}:{s['start_line']}-{s['end_line']} ({s['why']}) ---\n"
                     f"{s['text']}\n")
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)[:max_chars]

    def file_list(self) -> list[str]:
        seen: list[str] = []
        for s in self.snippets:
            if s["path"] not in seen:
                seen.append(s["path"])
        return seen


class ContextAggregator:
    def __init__(self, retriever: Retriever, knowledge: KnowledgeService):
        self.retriever = retriever
        self.knowledge = knowledge

    def gather(self, primary_repo_id: str, query: str, sources: list[dict] | None = None,
               k: int = 10) -> AggregatedContext:
        ctx = AggregatedContext(query=query)

        # The workflow's own repo is always searched, at full weight.
        primary = self.retriever.retrieve(primary_repo_id, query, k=k)
        self._absorb_code(ctx, primary, primary_repo_id, "primary repository")

        enabled = [s for s in (sources or []) if s.get("enabled", True)]
        enabled.sort(key=lambda s: -s.get("priority", DEFAULT_PRIORITY))
        sub_k = max(1, min(5, k // 2))

        for src in enabled:
            kind, ref = src.get("kind"), src.get("ref", "")
            label = src.get("label") or ref
            if kind == "repo":
                if ref == primary_repo_id:
                    # Already searched above as the primary repo — attaching
                    # the workflow's own repo in Context (e.g. via the
                    # designer's Context section) must not query it twice
                    # and show up as two "sources consulted" entries.
                    continue
                sub = self.retriever.retrieve(ref, query, k=sub_k)
                self._absorb_code(ctx, sub, ref, label)
            elif kind == "kb_scope":
                hits = self.knowledge.search(query, scopes=[ref], k=sub_k)
                self._absorb_kb(ctx, hits, ref, label)
            elif kind in ("note", "doc"):
                # note: pinned, always leads the prompt. doc: a specific
                # ingested document (Confluence page, web article, upload)
                # included at normal weight.
                try:
                    doc = self.knowledge.get_any(ref)
                except KeyError:
                    continue
                self._absorb_note(ctx, doc, ref, label, kind=kind)

        ctx.confidence = self._estimate_confidence(ctx)
        return ctx

    def _absorb_code(self, ctx: AggregatedContext, retrieved, ref: str, label: str) -> None:
        count, top = 0, 0.0
        for s in retrieved.snippets:
            ctx.snippets.append({**s, "source_kind": "repo", "source_ref": ref, "pinned": False})
            count += 1
            top = max(top, _score_from_why(s.get("why", "")))
        if count:
            ctx.sources_consulted.append({"kind": "repo", "ref": ref, "label": label,
                                          "count": count, "top_score": round(top, 3)})

    def _absorb_kb(self, ctx: AggregatedContext, hits: list[dict], ref: str, label: str) -> None:
        count, top = 0, 0.0
        for h in hits:
            ctx.snippets.append({
                "path": f"kb:{h['scope']}/{h['title']}", "start_line": 1, "end_line": 1,
                "text": h["excerpt"], "why": f"knowledge match {h['score']:.2f}",
                "source_kind": "kb_scope", "source_ref": ref, "pinned": False,
            })
            count += 1
            top = max(top, h["score"])
        if count:
            ctx.sources_consulted.append({"kind": "kb_scope", "ref": ref, "label": label,
                                          "count": count, "top_score": round(top, 3)})

    def _absorb_note(self, ctx: AggregatedContext, doc: dict, ref: str, label: str,
                     kind: str = "note") -> None:
        pinned = kind == "note"
        ctx.snippets.append({
            "path": f"kb:{doc['scope']}/{doc['title']}", "start_line": 1, "end_line": 1,
            "text": doc["content"][:4000],
            "why": "pinned note" if pinned else "attached document",
            "source_kind": kind, "source_ref": ref, "pinned": pinned,
        })
        ctx.sources_consulted.append({"kind": kind, "ref": ref,
                                      "label": label or doc["title"],
                                      "count": 1, "top_score": 1.0})

    @staticmethod
    def _estimate_confidence(ctx: AggregatedContext) -> float:
        """Heuristic, not a calibrated probability: rewards breadth (more
        sources contributing) and depth (stronger top matches)."""
        if not ctx.sources_consulted:
            return 0.0
        breadth = min(1.0, 0.15 * len(ctx.sources_consulted))
        depth = min(1.0, max(s["top_score"] for s in ctx.sources_consulted))
        return round(min(1.0, 0.25 + 0.5 * depth + 0.25 * breadth), 3)


_SCORE_RE = re.compile(r"(\d+\.\d+)")


def _score_from_why(why: str) -> float:
    """Best-effort numeric score out of a Retriever snippet's free-text `why`
    tag (e.g. 'vector match 0.82'); non-scored matches (keyword/graph
    expansion) count as a modest fixed contribution."""
    m = _SCORE_RE.search(why)
    return float(m.group(1)) if m else 0.5
