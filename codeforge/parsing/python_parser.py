"""Python parser built on the stdlib `ast` module.

Extracts: classes, functions/methods, variables, imports, inheritance,
calls, attribute reads/writes, return annotations, raised exceptions,
docstrings, and comment density.
"""

from __future__ import annotations

import ast

from codeforge.graph.schema import EdgeKind, NodeKind
from codeforge.parsing.base import CodeParser, ParsedFile, Symbol, SymbolRef, register_parser


def _dotted(node: ast.AST) -> str:
    """foo.bar.baz from Attribute/Name chains; '' when not a simple chain."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = []
    a = fn.args
    for arg in a.posonlyargs + a.args:
        args.append(arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation else ""))
    if a.vararg:
        args.append("*" + a.vararg.arg)
    for arg in a.kwonlyargs:
        args.append(arg.arg)
    if a.kwarg:
        args.append("**" + a.kwarg.arg)
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {fn.name}({', '.join(args)}){ret}"


class _Visitor(ast.NodeVisitor):
    def __init__(self, module: str, out: ParsedFile):
        self.module = module
        self.out = out
        self.scope: list[tuple[str, str]] = []   # (kind, qualified_name)

    @property
    def qname_prefix(self) -> str:
        return self.scope[-1][1] if self.scope else self.module

    @property
    def current_symbol(self) -> str:
        return self.scope[-1][1] if self.scope else self.module

    def in_class(self) -> bool:
        return bool(self.scope) and self.scope[-1][0] == NodeKind.CLASS

    # --- imports --------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.out.refs.append(SymbolRef(self.module, alias.name, EdgeKind.IMPORTS, node.lineno))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = ("." * node.level) + (node.module or "")
        for alias in node.names:
            # `from . import x` is `.x`, not `..x`: the dots already are the
            # separator when there is no module between them and the name.
            if node.module:
                target = f"{base}.{alias.name}"
            else:
                target = f"{base}{alias.name}" if base else alias.name
            self.out.refs.append(SymbolRef(self.module, target, EdgeKind.IMPORTS, node.lineno))

    # --- classes ---------------------------------------------------------
    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qname = f"{self.qname_prefix}.{node.name}"
        bases = [_dotted(b) for b in node.bases if _dotted(b)]
        # Heuristic: ABC/Protocol bases → interface-like
        is_interface = any(b.split(".")[-1] in ("ABC", "Protocol") for b in bases)
        self.out.symbols.append(Symbol(
            kind=NodeKind.INTERFACE if is_interface else NodeKind.CLASS,
            name=node.name, qualified_name=qname,
            start_line=node.lineno, end_line=node.end_lineno or node.lineno,
            docstring=ast.get_docstring(node) or "",
            signature=f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}",
            parent=self.current_symbol if self.scope else "",
            metadata={"bases": bases, "decorators": [_dotted(d) for d in node.decorator_list if _dotted(d)]},
        ))
        for base in bases:
            kind = EdgeKind.IMPLEMENTS if base.split(".")[-1] in ("ABC", "Protocol") else EdgeKind.EXTENDS
            self.out.refs.append(SymbolRef(qname, base, kind, node.lineno))
        self.scope.append((NodeKind.CLASS, qname))
        self.generic_visit(node)
        self.scope.pop()

    # --- functions / methods ----------------------------------------------
    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qname = f"{self.qname_prefix}.{node.name}"
        kind = NodeKind.METHOD if self.in_class() else NodeKind.FUNCTION
        self.out.symbols.append(Symbol(
            kind=kind, name=node.name, qualified_name=qname,
            start_line=node.lineno, end_line=node.end_lineno or node.lineno,
            signature=_signature(node), docstring=ast.get_docstring(node) or "",
            parent=self.current_symbol,
            metadata={"decorators": [_dotted(d) for d in node.decorator_list if _dotted(d)],
                      "async": isinstance(node, ast.AsyncFunctionDef)},
        ))
        if node.returns:
            ret = _dotted(node.returns) or (
                node.returns.value if isinstance(node.returns, ast.Constant) else "")
            if ret and isinstance(ret, str):
                self.out.refs.append(SymbolRef(qname, ret, EdgeKind.RETURNS, node.lineno))
        self.scope.append((kind, qname))
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _visit_fn
    visit_AsyncFunctionDef = _visit_fn

    # --- statements inside bodies -----------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        target = _dotted(node.func)
        if target and self.scope:
            self.out.refs.append(SymbolRef(self.current_symbol, target, EdgeKind.CALLS, node.lineno))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        exc = node.exc
        if isinstance(exc, ast.Call):
            exc = exc.func
        target = _dotted(exc) if exc else ""
        if target and self.scope:
            self.out.refs.append(SymbolRef(self.current_symbol, target, EdgeKind.THROWS, node.lineno))
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            self._record_store(tgt, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._record_store(node.target, node.lineno)
        self.generic_visit(node)

    def _record_store(self, tgt: ast.AST, line: int) -> None:
        name = _dotted(tgt)
        if not name:
            return
        # module- or class-level simple assignment → Variable symbol
        if not self.scope or (self.in_class() and "." not in name):
            qname = f"{self.qname_prefix}.{name}"
            self.out.symbols.append(Symbol(
                kind=NodeKind.VARIABLE, name=name, qualified_name=qname,
                start_line=line, end_line=line, parent=self.current_symbol if self.scope else ""))
        elif self.scope:
            self.out.refs.append(SymbolRef(self.current_symbol, name, EdgeKind.WRITES, line))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load) and self.scope:
            target = _dotted(node)
            if target and target.startswith("self."):
                self.out.refs.append(SymbolRef(self.current_symbol, target, EdgeKind.READS, node.lineno))
        self.generic_visit(node)


@register_parser
class PythonParser(CodeParser):
    languages = ("python",)
    extensions = (".py", ".pyi")

    def parse(self, path: str, content: str) -> ParsedFile:
        module = path.rsplit(".", 1)[0].replace("/", ".").replace("\\", ".")
        out = ParsedFile(path=path, language="python", module_name=module,
                         loc=content.count("\n") + 1,
                         comment_lines=sum(1 for line in content.splitlines()
                                           if line.lstrip().startswith("#")))
        try:
            tree = ast.parse(content)
        except SyntaxError as exc:
            out.error = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            return out
        out.docstring = ast.get_docstring(tree) or ""
        _Visitor(module, out).visit(tree)
        return out
