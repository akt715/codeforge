"""Prompt library: versioned, templated prompts as first-class artifacts.

Prompts live in the 'prompts' storage purpose (DocumentStore), so they are
pluggable like everything else. Every save is an immutable version snapshot —
history is never rewritten; rollback copies an old version forward as a new
one (git-revert semantics). Templates use {{variable}} placeholders.
"""

from __future__ import annotations

import re
import time
import uuid

from codeforge.storage.base import DocumentStore

VAR_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

HEADS = "prompts"        # current state of each prompt
VERSIONS = "versions"    # immutable snapshots, id = "<prompt_id>@<n>"


def extract_variables(template: str) -> list[str]:
    seen: list[str] = []
    for name in VAR_RE.findall(template):
        if name not in seen:
            seen.append(name)
    return seen


def render_template(template: str, variables: dict[str, str]) -> str:
    missing = [v for v in extract_variables(template) if v not in variables]
    if missing:
        raise ValueError(f"missing variables: {', '.join(missing)}")
    return VAR_RE.sub(lambda m: str(variables[m.group(1)]), template)


class PromptLibrary:
    def __init__(self, store: DocumentStore, llm=None):
        self.store = store
        self.llm = llm            # kept current by the container on hot-swap

    # ---- CRUD + versioning ------------------------------------------------
    def create(self, name: str, template: str, category: str = "general",
               description: str = "", tags: list[str] | None = None) -> dict:
        if not name.strip() or not template.strip():
            raise ValueError("name and template are required")
        pid = uuid.uuid4().hex[:12]
        return self._write(pid, name=name, template=template, category=category,
                           description=description, tags=tags or [], version=1,
                           change_note="created")

    def update(self, prompt_id: str, template: str | None = None, name: str | None = None,
               category: str | None = None, description: str | None = None,
               tags: list[str] | None = None, change_note: str = "") -> dict:
        head = self.get(prompt_id)
        return self._write(
            prompt_id,
            name=name if name is not None else head["name"],
            template=template if template is not None else head["template"],
            category=category if category is not None else head["category"],
            description=description if description is not None else head["description"],
            tags=tags if tags is not None else head["tags"],
            version=head["version"] + 1,
            change_note=change_note or "edited")

    def _write(self, pid: str, **fields) -> dict:
        doc = {**fields, "variables": extract_variables(fields["template"])}
        head = self.store.put(HEADS, pid, doc)
        self.store.put(VERSIONS, f"{pid}@{fields['version']}",
                       {**doc, "prompt_id": pid, "saved_at": time.time()})
        return head

    def get(self, prompt_id: str) -> dict:
        head = self.store.get(HEADS, prompt_id)
        if not head:
            raise KeyError(f"prompt {prompt_id} not found")
        return head

    def list(self, category: str | None = None) -> list[dict]:
        filters = {"category": category} if category else None
        return self.store.find(HEADS, filters=filters, limit=500)

    def delete(self, prompt_id: str) -> None:
        head = self.get(prompt_id)
        for n in range(1, head["version"] + 1):
            self.store.delete(VERSIONS, f"{prompt_id}@{n}")
        self.store.delete(HEADS, prompt_id)

    def versions(self, prompt_id: str) -> list[dict]:
        head = self.get(prompt_id)                      # 404 on unknown id
        rows = self.store.find(VERSIONS, filters={"prompt_id": prompt_id}, limit=500)
        return sorted(rows, key=lambda r: r["version"], reverse=True)

    def rollback(self, prompt_id: str, version: int) -> dict:
        """Restore an old version by copying it forward as a NEW version —
        history stays intact and auditable."""
        snapshot = self.store.get(VERSIONS, f"{prompt_id}@{version}")
        if not snapshot:
            raise KeyError(f"prompt {prompt_id} has no version {version}")
        return self.update(prompt_id, template=snapshot["template"],
                           name=snapshot["name"], category=snapshot["category"],
                           description=snapshot["description"], tags=snapshot["tags"],
                           change_note=f"rollback to v{version}")

    # ---- use ---------------------------------------------------------------
    def render(self, prompt_id: str, variables: dict[str, str]) -> str:
        return render_template(self.get(prompt_id)["template"], variables)

    def test(self, prompt_id: str, variables: dict[str, str],
             max_tokens: int = 1000) -> dict:
        """Render and run against the live LLM — prompt engineering feedback loop."""
        rendered = self.render(prompt_id, variables)
        start = time.time()
        reply = self.llm.complete("You are a helpful assistant.",
                                  [{"role": "user", "content": rendered}],
                                  max_tokens=max_tokens)
        return {"rendered": rendered, "reply": reply,
                "latency_ms": round((time.time() - start) * 1000)}

    # ---- import/export -------------------------------------------------------
    def export_bundle(self) -> list[dict]:
        return self.list()

    def import_bundle(self, bundle: list[dict]) -> dict:
        imported = 0
        for item in bundle:
            try:
                self.create(name=item["name"], template=item["template"],
                            category=item.get("category", "general"),
                            description=item.get("description", ""),
                            tags=item.get("tags", []))
                imported += 1
            except (KeyError, ValueError):
                continue
        return {"imported": imported, "skipped": len(bundle) - imported}
