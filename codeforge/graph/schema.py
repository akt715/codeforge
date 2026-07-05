"""Graph schema shared by every GraphStore backend."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class NodeKind:
    REPOSITORY = "Repository"
    FOLDER = "Folder"
    FILE = "File"
    CLASS = "Class"
    INTERFACE = "Interface"
    FUNCTION = "Function"
    METHOD = "Method"
    VARIABLE = "Variable"
    MODULE_EXTERNAL = "ExternalModule"   # unresolved import target

    ALL = (REPOSITORY, FOLDER, FILE, CLASS, INTERFACE, FUNCTION, METHOD, VARIABLE, MODULE_EXTERNAL)


class EdgeKind:
    CONTAINS = "CONTAINS"          # Repository→Folder→File→Class→Method structural spine
    IMPORTS = "IMPORTS"
    CALLS = "CALLS"
    IMPLEMENTS = "IMPLEMENTS"
    EXTENDS = "EXTENDS"
    OVERRIDES = "OVERRIDES"
    USES = "USES"
    READS = "READS"
    WRITES = "WRITES"
    RETURNS = "RETURNS"
    THROWS = "THROWS"
    BELONGS_TO = "BELONGS_TO"
    DECLARED_IN = "DECLARED_IN"
    REFERENCES = "REFERENCES"
    DOCUMENTED_BY = "DOCUMENTED_BY"

    ALL = (CONTAINS, IMPORTS, CALLS, IMPLEMENTS, EXTENDS, OVERRIDES, USES, READS, WRITES,
           RETURNS, THROWS, BELONGS_TO, DECLARED_IN, REFERENCES, DOCUMENTED_BY)


@dataclass
class GraphNode:
    id: str                          # deterministic: f"{repo_id}:{kind}:{qualified_name}"
    repo_id: str
    kind: str
    name: str
    qualified_name: str
    path: str = ""                   # repo-relative file path
    start_line: int = 0
    end_line: int = 0
    language: str = ""
    signature: str = ""
    docstring: str = ""
    commit_hash: str = ""
    last_modified: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> tuple:
        return (self.id, self.repo_id, self.kind, self.name, self.qualified_name, self.path,
                self.start_line, self.end_line, self.language, self.signature, self.docstring,
                self.commit_hash, self.last_modified, json.dumps(self.metadata))

    @classmethod
    def from_row(cls, row) -> "GraphNode":
        return cls(
            id=row["id"], repo_id=row["repo_id"], kind=row["kind"], name=row["name"],
            qualified_name=row["qualified_name"], path=row["path"], start_line=row["start_line"],
            end_line=row["end_line"], language=row["language"], signature=row["signature"],
            docstring=row["docstring"], commit_hash=row["commit_hash"],
            last_modified=row["last_modified"], metadata=json.loads(row["metadata"] or "{}"),
        )


@dataclass
class GraphEdge:
    src: str
    dst: str
    kind: str
    repo_id: str
    path: str = ""                   # file that declared this edge (for incremental cleanup)
    line: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> tuple:
        return (self.src, self.dst, self.kind, self.repo_id, self.path, self.line,
                json.dumps(self.metadata))


def node_id(repo_id: str, kind: str, qualified_name: str) -> str:
    return f"{repo_id}:{kind}:{qualified_name}"
