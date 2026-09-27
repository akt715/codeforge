"""JavaScript/TypeScript parser (heuristic, regex-based).

Deliberately dependency-free: extracts imports, exports, classes,
inheritance, interfaces, functions, and methods with good-enough accuracy
for retrieval and graph navigation. For full-fidelity parsing, register a
tree-sitter-based parser plugin instead (see docs/EXTENDING.md) — the rest
of the pipeline is unchanged.
"""

from __future__ import annotations

import re

from codeforge.graph.schema import EdgeKind, NodeKind
from codeforge.parsing.base import CodeParser, ParsedFile, Symbol, SymbolRef, register_parser

IMPORT_RE = re.compile(r"""import\s+(?:[\w{},*\s]+\s+from\s+)?['"]([^'"]+)['"]""")
REQUIRE_RE = re.compile(r"""require\(\s*['"]([^'"]+)['"]\s*\)""")
CLASS_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)"
    r"(?:\s+extends\s+([\w.]+))?(?:\s+implements\s+([\w.,\s]+))?", re.M)
INTERFACE_RE = re.compile(r"^\s*(?:export\s+)?interface\s+(\w+)(?:\s+extends\s+([\w.,\s]+))?", re.M)
FUNC_RE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)\s*\(", re.M)
ARROW_RE = re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*(?::[^=]+)?=\s*(?:async\s+)?\(?[\w{},:\s]*\)?\s*=>", re.M)
METHOD_RE = re.compile(r"^\s{2,}(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+)*(\w+)\s*\([^;]*\)\s*(?::[^({;]+)?\{", re.M)
CALL_RE = re.compile(r"\b([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\(")
KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "function", "constructor",
            "super", "typeof", "await", "new", "import", "require", "console.log"}


def _line_of(content: str, pos: int) -> int:
    # Callers pass the start of the declared *name* (`m.start(1)`), not of the
    # match: the declaration regexes open with `^\s*` under re.M, and `\s*`
    # happily consumes the blank lines above a declaration — which put every
    # function after a blank line one or more lines too early in the graph.
    return content.count("\n", 0, pos) + 1


@register_parser
class JsTsParser(CodeParser):
    languages = ("javascript", "typescript")
    extensions = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")

    def parse(self, path: str, content: str) -> ParsedFile:
        module = re.sub(r"\.[a-z]+$", "", path).replace("/", ".").replace("\\", ".")
        lang = "typescript" if path.endswith((".ts", ".tsx")) else "javascript"
        out = ParsedFile(path=path, language=lang, module_name=module,
                         loc=content.count("\n") + 1,
                         comment_lines=sum(1 for line in content.splitlines()
                                           if line.lstrip().startswith(("//", "*", "/*"))))

        for m in IMPORT_RE.finditer(content):
            out.refs.append(SymbolRef(module, m.group(1), EdgeKind.IMPORTS, _line_of(content, m.start())))
        for m in REQUIRE_RE.finditer(content):
            out.refs.append(SymbolRef(module, m.group(1), EdgeKind.IMPORTS, _line_of(content, m.start())))

        class_spans: list[tuple[int, str]] = []
        for m in CLASS_RE.finditer(content):
            name, base, implements = m.group(1), m.group(2), m.group(3)
            qname = f"{module}.{name}"
            line = _line_of(content, m.start(1))
            out.symbols.append(Symbol(kind=NodeKind.CLASS, name=name, qualified_name=qname,
                                      start_line=line, end_line=line,
                                      signature=m.group(0).strip()))
            class_spans.append((m.start(), qname))
            if base:
                out.refs.append(SymbolRef(qname, base, EdgeKind.EXTENDS, line))
            if implements:
                for iface in implements.split(","):
                    out.refs.append(SymbolRef(qname, iface.strip(), EdgeKind.IMPLEMENTS, line))

        for m in INTERFACE_RE.finditer(content):
            qname = f"{module}.{m.group(1)}"
            line = _line_of(content, m.start(1))
            out.symbols.append(Symbol(kind=NodeKind.INTERFACE, name=m.group(1), qualified_name=qname,
                                      start_line=line, end_line=line, signature=m.group(0).strip()))
            if m.group(2):
                for base in m.group(2).split(","):
                    out.refs.append(SymbolRef(qname, base.strip(), EdgeKind.EXTENDS, line))

        for regex, kind in ((FUNC_RE, NodeKind.FUNCTION), (ARROW_RE, NodeKind.FUNCTION)):
            for m in regex.finditer(content):
                name = m.group(1)
                if name in KEYWORDS:
                    continue
                line = _line_of(content, m.start(1))
                enclosing = next((q for start, q in reversed(class_spans) if start < m.start()), "")
                qname = f"{enclosing or module}.{name}"
                out.symbols.append(Symbol(
                    kind=NodeKind.METHOD if enclosing else kind, name=name, qualified_name=qname,
                    start_line=line, end_line=line, parent=enclosing,
                    signature=m.group(0).strip().rstrip("{").strip()))

        known = {s.qualified_name for s in out.symbols}
        for m in CALL_RE.finditer(content):
            callee = m.group(1)
            if callee in KEYWORDS or callee.split(".")[0] in KEYWORDS or len(callee) < 3:
                continue
            line = _line_of(content, m.start())
            enclosing = next((q for start, q in reversed(class_spans) if start < m.start()), module)
            if f"{module}.{callee}" in known or "." not in callee:
                out.refs.append(SymbolRef(enclosing, callee, EdgeKind.CALLS, line))
        return out
