"""Parser plugin contract.

A parser turns one source file into language-agnostic Symbols and
SymbolRefs. The pipeline converts those into graph nodes/edges and resolves
cross-file references in a later linking pass, so parsers stay simple and
per-file.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Symbol:
    kind: str                    # NodeKind value
    name: str
    qualified_name: str          # module.Class.method
    start_line: int = 0
    end_line: int = 0
    signature: str = ""
    docstring: str = ""
    parent: str = ""             # qualified_name of enclosing symbol ("" = module level)
    metadata: dict = field(default_factory=dict)


@dataclass
class SymbolRef:
    """A reference from a symbol to a (possibly external) name.

    target is a dotted name as written in source; the linker resolves it to a
    node id or creates an ExternalModule placeholder.
    """
    src_qualified: str           # qualified name of the referencing symbol
    target: str                  # referenced name (may be unresolved)
    kind: str                    # EdgeKind value
    line: int = 0


@dataclass
class ParsedFile:
    path: str
    language: str
    module_name: str
    docstring: str = ""
    symbols: list[Symbol] = field(default_factory=list)
    refs: list[SymbolRef] = field(default_factory=list)
    comment_lines: int = 0
    loc: int = 0
    error: str = ""


class CodeParser(ABC):
    languages: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, path: str, content: str) -> ParsedFile: ...


_PARSERS: list[Callable[[], CodeParser]] = []
_BY_EXT: dict[str, CodeParser] = {}


def register_parser(factory: Callable[[], CodeParser]):
    _PARSERS.append(factory)
    return factory


def get_parser_for(path: str) -> CodeParser | None:
    if not _BY_EXT:
        import codeforge.parsing.python_parser   # noqa: F401
        import codeforge.parsing.jsts_parser     # noqa: F401
        import codeforge.parsing.java_parser     # noqa: F401
        for factory in _PARSERS:
            parser = factory()
            for ext in parser.extensions:
                _BY_EXT[ext] = parser
    return _BY_EXT.get(Path(path).suffix.lower())


def supported_extensions() -> set[str]:
    get_parser_for("x.py")  # force registry init
    return set(_BY_EXT)
