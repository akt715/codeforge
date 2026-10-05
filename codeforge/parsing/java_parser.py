"""Java parser (heuristic, dependency-free).

Like the JS/TS parser this is regex-driven rather than a full grammar, but it
works on a *masked* copy of the source — comments, string/char literals and
text blocks blanked to spaces with every offset and newline preserved — so a
brace or a `class` inside a string can never open a scope, and brace matching
gives every type and method a real start line, end line and parent.

Extracts: package, imports (incl. static), classes / interfaces / enums /
records / annotation types (nested too), methods and constructors with
signatures, fields, Javadoc, annotations, inheritance, calls, `new`, `throw`,
`throws`, return types and type references.

Names follow Java itself. A file's module is its primary type's fully
qualified name (`com.acme.billing.Invoice` for
`src/main/java/com/acme/billing/Invoice.java`), so `import
com.acme.billing.Invoice;` lands on that file, and references are qualified
by the file's own imports before they reach the global linker. A receiver
whose declared type is known — field, parameter or local — turns
`gateway.charge()` into `PaymentGateway.charge`: dependency-injected
collaborators are how most Java code calls the rest of the codebase, and
name matching alone cannot see through them.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

from codeforge.graph.schema import EdgeKind, NodeKind
from codeforge.parsing.base import CodeParser, ParsedFile, Symbol, SymbolRef, register_parser

_MOD = (r"(?:(?:public|protected|private|static|final|abstract|sealed|non-sealed|strictfp"
        r"|synchronized|native|default|transient|volatile)\s+)")
# an annotation, args included (strings are already blanked by the mask)
_ANN = r"(?:@(?!interface\b)[\w$.]+(?:\s*\((?:[^()]|\([^()]*\))*\))?\s*)"
_PREFIX = rf"(?P<prefix>(?:{_ANN}|{_MOD})*)"
# a type as written in a declaration: dotted name, generics, arrays, varargs
_TYPE = r"[\w$.]+(?:\s*<[^;{}()=]*?>)?(?:\s*\[\s*\])*(?:\s*\.\.\.)?"

PACKAGE_RE = re.compile(r"^\s*package\s+([\w$.]+)\s*;", re.M)
IMPORT_RE = re.compile(r"^\s*import\s+(static\s+)?([\w$.]+(?:\.\*)?)\s*;", re.M)
TYPE_RE = re.compile(
    rf"(?<![\w$.@]){_PREFIX}(?P<kw>class|interface|enum|record|@\s*interface)\s+"
    rf"(?P<name>[A-Za-z_$][\w$]*)")
METHOD_RE = re.compile(
    rf"(?<![\w$.]){_PREFIX}"
    rf"(?:<[^;{{}}()=]*?>\s*)?"
    rf"(?:(?P<ret>{_TYPE})\s+)?"
    rf"(?P<name>[A-Za-z_$][\w$]*)\s*"
    rf"\((?P<params>[^(){{}};]*(?:\([^(){{}};]*\)[^(){{}};]*)*)\)"
    rf"\s*(?:\[\s*\]\s*)*"
    rf"(?:throws\s+(?P<throws>[\w$.,\s<>]+?)\s*)?(?P<end>[{{;]|default\b)")
FIELD_RE = re.compile(
    rf"(?<![\w$.]){_PREFIX}(?P<type>{_TYPE})\s+(?P<name>[A-Za-z_$][\w$]*)\s*(?P<end>[=;,])")
LOCAL_RE = re.compile(
    r"(?<![\w$.])(?P<type>[A-Z][\w$]*(?:\.[A-Z][\w$]*)*(?:\s*<[^;{}()=]*?>)?(?:\s*\[\s*\])*)"
    r"\s+(?P<name>[a-z_$][\w$]*)\s*(?=[=;:,)])")
VAR_NEW_RE = re.compile(r"\bvar\s+([a-z_$][\w$]*)\s*=\s*new\s+([\w$.]+)")
CALL_RE = re.compile(
    r"(?<![\w$.@])(?P<callee>(?:this\.|super\.)?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*)\s*\(")
NEW_RE = re.compile(r"\bnew\s+(?P<type>[\w$.]+)\s*(?:<[^;{}()]*?>)?\s*[(\[{]")
THROW_RE = re.compile(r"\bthrow\s+new\s+(?P<type>[\w$.]+)")
TYPE_USE_RE = re.compile(
    r"\binstanceof\s+(?P<a>[\w$.]+)"
    r"|(?<![\w$.])(?P<b>[A-Z][\w$]*)\s*::"
    r"|(?<![\w$.])(?P<c>[A-Z][\w$]*)\.class\b"
    r"|\(\s*(?P<d>[A-Z][\w$]*)(?:\s*<[^()]*>)?\s*\)\s*(?=[\w$(])")
TYPE_NAME_RE = re.compile(r"(?<![\w$])[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*")

KEYWORDS = {
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
    "interface", "long", "native", "new", "package", "private", "protected", "public",
    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
    "throw", "throws", "transient", "try", "void", "volatile", "while", "var", "yield",
    "record", "sealed", "permits", "true", "false", "null",
}
PRIMITIVES = {"boolean", "byte", "char", "short", "int", "long", "float", "double", "void",
              "var"}
# java.lang is imported implicitly, so its types never appear in an import
# list; they are never repo code, and a reference to one is pure noise.
JAVA_LANG = {
    "Object", "String", "StringBuilder", "StringBuffer", "CharSequence", "Integer", "Long",
    "Short", "Byte", "Double", "Float", "Boolean", "Character", "Number", "Math",
    "StrictMath", "System", "Thread", "Runnable", "Iterable", "Comparable", "Class",
    "Enum", "Record", "Void", "Cloneable", "AutoCloseable", "Process", "ProcessBuilder",
    "Runtime", "ThreadLocal", "StackTraceElement", "Throwable", "Exception", "Error",
    "RuntimeException", "IllegalArgumentException", "IllegalStateException",
    "NullPointerException", "UnsupportedOperationException", "IndexOutOfBoundsException",
    "ArrayIndexOutOfBoundsException", "ClassCastException", "ArithmeticException",
    "NumberFormatException", "InterruptedException", "CloneNotSupportedException",
    "SecurityException", "AssertionError", "OutOfMemoryError", "StackOverflowError",
    "Override", "Deprecated", "SuppressWarnings", "FunctionalInterface", "SafeVarargs",
}
_EXTERNAL_PREFIXES = ("java.", "javax.", "jdk.", "sun.", "com.sun.")
# The only words that may sit directly before a call; any other identifier
# there makes `name(` a declaration (`void run() {` in an anonymous class).
_CALL_PRECEDERS = {"return", "throw", "else", "case", "yield", "assert", "do", "new"}


def _mask(content: str) -> tuple[str, list[tuple[int, int, str]]]:
    """(masked source, javadocs). Comments and literals become spaces — same
    length, same newlines — so offsets and line numbers carry over unchanged.
    Javadocs come back as (start, end, raw text) for docstrings."""
    out = list(content)
    docs: list[tuple[int, int, str]] = []
    n, i = len(content), 0

    def blank(a: int, b: int) -> None:
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        ch = content[i]
        nxt = content[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            j = content.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif ch == "/" and nxt == "*":
            j = content.find("*/", i + 2)
            j = n if j < 0 else j + 2
            if content.startswith("/**", i) and not content.startswith("/**/", i):
                docs.append((i, j, content[i:j]))
            blank(i, j)
            i = j
        elif content.startswith('"""', i):
            j = i + 3
            while j < n and not content.startswith('"""', j):
                j += 2 if content[j] == "\\" else 1
            j = min(n, j + 3)
            blank(i + 1, j - 1)              # keep the quotes: `x = "";` still reads as a value
            i = j
        elif ch in ('"', "'"):
            j = i + 1
            while j < n and content[j] != ch and content[j] != "\n":
                j += 2 if content[j] == "\\" else 1
            blank(i + 1, j)
            i = j + 1
        else:
            i += 1
    return "".join(out), docs


def _strip_generics(text: str) -> str:
    """Remove every balanced <...> group: `Base<Map<K, V>>` → `Base`."""
    out, depth = [], 0
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _base_type(type_text: str) -> str:
    """`final Map<String, Order>[]` → `Map`; `Order...` → `Order`."""
    t = _strip_generics(type_text).replace("...", " ").replace("[", " ").replace("]", " ")
    words = [w for w in t.split() if w not in ("final",) and not w.startswith("@")]
    return words[-1] if words else ""


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur))
    return parts


def _clean_javadoc(raw: str) -> str:
    body = raw[3:-2] if raw.endswith("*/") else raw[3:]
    lines = [re.sub(r"^\s*\*\s?", "", ln) for ln in body.splitlines()]
    text = "\n".join(lines).strip()
    text = re.sub(r"</?(p|code|b|i|em|strong|pre|ul|li|br)\s*/?>", "", text, flags=re.I)
    text = re.sub(r"\{@(?:code|link|linkplain|literal)\s+([^}]*)\}", r"\1", text)
    return text[:1200]


def _annotations(prefix: str) -> list[str]:
    return [a.split(".")[-1] for a in re.findall(r"@([\w$.]+)", prefix or "")]


def _modifiers(prefix: str) -> list[str]:
    cleaned = re.sub(_ANN, " ", prefix or "")
    return [w for w in cleaned.split() if w in KEYWORDS or w == "non-sealed"]


@dataclass
class _Type:
    name: str
    qname: str
    kw: str
    decl: int                 # offset of the declaration (annotations included)
    name_pos: int
    open: int                 # body `{`
    close: int                # body `}`
    inner_depth: int
    parent: "_Type | None"
    prefix: str = ""          # annotations + modifiers before the keyword
    superclass: str = ""
    fields: dict[str, str] = field(default_factory=dict)       # name → declared type
    methods: set[str] = field(default_factory=set)
    supertypes: list[str] = field(default_factory=list)


@dataclass
class _Method:
    qname: str
    owner: _Type
    open: int                 # body `{` (-1 when abstract)
    close: int
    locals: dict[str, str] = field(default_factory=dict)


class _JavaFile:
    def __init__(self, path: str, content: str):
        self.path = path
        self.content = content
        self.masked, self.docs = _mask(content)
        self._doc_ends = [d[1] for d in self.docs]
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", content)]
        self._index_braces()
        pm = PACKAGE_RE.search(self.masked)
        self.package = pm.group(1) if pm else ""
        stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        self.module = f"{self.package}.{stem}" if self.package else stem
        self.imports: dict[str, str] = {}         # simple name → FQN (single-type imports)
        self.static_imports: dict[str, str] = {}  # member name → FQN of the member
        self.types: list[_Type] = []
        self.local_types: dict[str, str] = {}
        self.methods: list[_Method] = []
        self._method_opens: list[int] = []
        self.decl_names: set[int] = set()         # offsets of declared type/method names

    # ---------------- positions ------------------------------------------
    def line(self, pos: int) -> int:
        return bisect.bisect_right(self._line_starts, pos)

    def _index_braces(self) -> None:
        self._brace_pos: list[int] = []
        self._depth_after: list[int] = []
        self.match: dict[int, int] = {}
        stack: list[int] = []
        depth = 0
        for m in re.finditer(r"[{}]", self.masked):
            p = m.start()
            if m.group() == "{":
                depth += 1
                stack.append(p)
            else:
                depth = max(0, depth - 1)
                if stack:
                    self.match[stack.pop()] = p
            self._brace_pos.append(p)
            self._depth_after.append(depth)

    def depth_at(self, pos: int) -> int:
        k = bisect.bisect_left(self._brace_pos, pos)
        return self._depth_after[k - 1] if k else 0

    def close_of(self, open_pos: int) -> int:
        return self.match.get(open_pos, len(self.masked) - 1)

    def _body_open(self, start: int) -> int:
        """First `{` after `start` outside parentheses, or -1 at a `;` first."""
        depth = 0
        for k in range(start, len(self.masked)):
            ch = self.masked[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth <= 0 and ch == "{":
                return k
            elif depth <= 0 and ch == ";":
                return -1
        return -1

    def _starts_member(self, pos: int) -> bool:
        """A member declaration follows `;`, `{`, `}` or the file start — never
        `=`, `.`, `(` or `,`, which is what a call in an initializer follows."""
        k = pos - 1
        while k >= 0 and self.masked[k].isspace():
            k -= 1
        return k < 0 or self.masked[k] in ";{}"

    def javadoc_before(self, pos: int) -> str:
        k = bisect.bisect_right(self._doc_ends, pos)
        if not k:
            return ""
        start, end, raw = self.docs[k - 1]
        return _clean_javadoc(raw) if not self.masked[end:pos].strip() else ""

    # ---------------- lookups --------------------------------------------
    def type_at(self, pos: int) -> _Type | None:
        for t in reversed(self.types):
            if t.open < pos < t.close:
                return t
        return None

    def method_at(self, pos: int) -> _Method | None:
        k = bisect.bisect_right(self._method_opens, pos)
        if k:
            m = self.methods[k - 1]
            if m.open < pos < m.close:
                return m
        return None

    def qualify(self, name: str) -> str:
        """Expand a simple or dotted type name through this file's own types
        and single-type imports; anything else is returned as written."""
        head, _, rest = name.partition(".")
        base = self.local_types.get(head) or self.imports.get(head)
        if not base:
            return name
        return f"{base}.{rest}" if rest else base

    @staticmethod
    def is_noise(name: str) -> bool:
        """Types never worth an edge: primitives, java.lang, generic type
        variables (`T`, `K2`) and anything the JDK owns."""
        head = name.split(".")[0]
        return (not name or head in PRIMITIVES or head in KEYWORDS or head in JAVA_LANG
                or bool(re.fullmatch(r"[A-Z]\d?", head)) or name.startswith(_EXTERNAL_PREFIXES))


def _lineage(t: _Type | None):
    while t is not None:
        yield t
        t = t.parent


@register_parser
class JavaParser(CodeParser):
    languages = ("java",)
    extensions = (".java",)

    def parse(self, path: str, content: str) -> ParsedFile:
        jf = _JavaFile(path, content)
        out = ParsedFile(path=path, language="java", module_name=jf.module,
                         loc=content.count("\n") + 1,
                         comment_lines=sum(1 for ln in content.splitlines()
                                           if ln.lstrip().startswith(("//", "/*", "*"))))
        self._imports(jf, out)
        self._types(jf, out)
        self._members(jf, out)
        self._bodies(jf, out)
        primary = next((s for s in out.symbols if s.qualified_name == jf.module), None)
        out.docstring = primary.docstring if primary else ""
        return out

    # ---------------- imports --------------------------------------------
    def _imports(self, jf: _JavaFile, out: ParsedFile) -> None:
        for m in IMPORT_RE.finditer(jf.masked):
            is_static, target = bool(m.group(1)), m.group(2)
            line = jf.line(m.start(2))
            if is_static:
                owner = target.rsplit(".", 1)[0]
                if not target.endswith(".*"):
                    jf.static_imports[target.rsplit(".", 1)[-1]] = target
                out.refs.append(SymbolRef(jf.module, owner, EdgeKind.IMPORTS, line))
            else:
                if not target.endswith(".*"):
                    jf.imports[target.rsplit(".", 1)[-1]] = target
                out.refs.append(SymbolRef(jf.module, target, EdgeKind.IMPORTS, line))

    # ---------------- type declarations -----------------------------------
    def _types(self, jf: _JavaFile, out: ParsedFile) -> None:
        for m in TYPE_RE.finditer(jf.masked):
            name, kw = m.group("name"), re.sub(r"\s+", "", m.group("kw"))
            open_pos = jf._body_open(m.end("name"))
            if open_pos < 0:
                continue
            decl = m.start()
            parent = jf.type_at(decl)
            depth = jf.depth_at(m.start("kw"))
            # Local and anonymous-scope classes (declared inside a method body)
            # are not part of the type's API; their bodies stay with the method.
            if depth != (parent.inner_depth if parent else 0):
                continue
            qname = (f"{parent.qname}.{name}" if parent
                     else f"{jf.package}.{name}" if jf.package else name)
            t = _Type(name=name, qname=qname, kw=kw, decl=decl, name_pos=m.start("name"),
                      open=open_pos, close=jf.close_of(open_pos),
                      inner_depth=jf.depth_at(open_pos + 1), parent=parent,
                      prefix=m.group("prefix") or "")
            jf.types.append(t)
            jf.types.sort(key=lambda x: x.open)
            jf.decl_names.add(t.name_pos)
            jf.local_types.setdefault(name, qname)

        for t in jf.types:
            m_prefix = t.prefix
            header = " ".join(jf.masked[t.name_pos + len(t.name):t.open].split())
            out.symbols.append(Symbol(
                kind=NodeKind.INTERFACE if t.kw in ("interface", "@interface") else NodeKind.CLASS,
                name=t.name, qualified_name=t.qname,
                start_line=jf.line(t.name_pos), end_line=jf.line(t.close),
                signature=" ".join(f"{' '.join(_modifiers(m_prefix))} {t.kw} {t.name} {header}"
                                   .split())[:240],
                docstring=jf.javadoc_before(t.decl),
                parent=t.parent.qname if t.parent else "",
                metadata={"java_kind": t.kw, "annotations": _annotations(m_prefix),
                          "modifiers": _modifiers(m_prefix)}))
            self._supertypes(jf, out, t, header)

    def _supertypes(self, jf: _JavaFile, out: ParsedFile, t: _Type, header: str) -> None:
        text = _strip_generics(header)
        if t.kw == "record":
            text = re.sub(r"^\s*\([^)]*\)", " ", text)
        line = jf.line(t.name_pos)
        ext = re.search(r"\bextends\s+(.+?)(?=\bimplements\b|\bpermits\b|$)", text)
        imp = re.search(r"\bimplements\s+(.+?)(?=\bpermits\b|$)", text)
        for clause, kind in ((ext, EdgeKind.EXTENDS), (imp, EdgeKind.IMPLEMENTS)):
            if not clause:
                continue
            for raw in clause.group(1).split(","):
                base = raw.strip().split()[-1] if raw.strip() else ""
                if not base or jf.is_noise(base):
                    continue
                target = jf.qualify(base)
                t.supertypes.append(target)
                if kind == EdgeKind.EXTENDS and t.kw == "class" and not t.superclass:
                    t.superclass = target
                out.refs.append(SymbolRef(t.qname, target, kind, line))

    # ---------------- methods, constructors, fields ------------------------
    def _members(self, jf: _JavaFile, out: ParsedFile) -> None:
        for m in METHOD_RE.finditer(jf.masked):
            name, ret = m.group("name"), m.group("ret")
            owner = jf.type_at(m.start("name"))
            if owner is None or jf.depth_at(m.start("name")) != owner.inner_depth:
                continue
            if name in KEYWORDS or (ret and ret.split(".")[0] in KEYWORDS - PRIMITIVES):
                continue
            if not jf._starts_member(m.start()):
                continue
            if ret is None and name != owner.name:
                continue                       # only a constructor may omit the return type
            is_ctor = ret is None
            qname = f"{owner.qname}.{name}"
            body = m.group("end") == "{"
            open_pos = m.end("end") - 1 if body else -1
            close = jf.close_of(open_pos) if body else m.end()
            prefix = m.group("prefix") or ""
            params = " ".join(m.group("params").split())
            throws = " ".join((m.group("throws") or "").split())
            sig = " ".join(f"{' '.join(_modifiers(prefix))} {'' if is_ctor else ret} "
                           f"{name}({params}){' throws ' + throws if throws else ''}".split())
            line = jf.line(m.start("name"))
            out.symbols.append(Symbol(
                kind=NodeKind.METHOD, name=name, qualified_name=qname,
                start_line=line, end_line=jf.line(close), signature=sig[:300],
                docstring=jf.javadoc_before(m.start()), parent=owner.qname,
                metadata={"annotations": _annotations(prefix), "modifiers": _modifiers(prefix),
                          "constructor": is_ctor, "abstract": not body}))
            owner.methods.add(name)
            jf.decl_names.add(m.start("name"))
            method = _Method(qname=qname, owner=owner, open=open_pos, close=close)
            for p in _split_top_level(m.group("params")):
                words = re.sub(_ANN, " ", p).split()
                if len(words) >= 2:
                    method.locals[words[-1]] = " ".join(words[:-1])
                    self._type_refs(jf, out, qname, " ".join(words[:-1]), line)
            if ret and not is_ctor:
                base = _base_type(ret)
                if base and not jf.is_noise(base) and not jf.is_noise(jf.qualify(base)):
                    out.refs.append(SymbolRef(qname, jf.qualify(base), EdgeKind.RETURNS, line))
                self._type_refs(jf, out, qname, ret, line)
            for exc in throws.split(","):
                exc = exc.strip()
                if exc and not jf.is_noise(exc) and not jf.is_noise(jf.qualify(exc)):
                    out.refs.append(SymbolRef(qname, jf.qualify(exc), EdgeKind.THROWS, line))
            if body:
                jf.methods.append(method)
        jf.methods.sort(key=lambda x: x.open)
        jf._method_opens = [x.open for x in jf.methods]

        for m in FIELD_RE.finditer(jf.masked):
            name, type_text = m.group("name"), m.group("type")
            owner = jf.type_at(m.start("name"))
            if owner is None or jf.depth_at(m.start("name")) != owner.inner_depth:
                continue
            if type_text.split(".")[0] in KEYWORDS - PRIMITIVES or name in KEYWORDS:
                continue
            if not jf._starts_member(m.start()) or jf.method_at(m.start()):
                continue
            line = jf.line(m.start("name"))
            owner.fields[name] = type_text
            out.symbols.append(Symbol(
                kind=NodeKind.VARIABLE, name=name, qualified_name=f"{owner.qname}.{name}",
                start_line=line, end_line=line, parent=owner.qname,
                signature=" ".join(f"{type_text} {name}".split()),
                docstring=jf.javadoc_before(m.start()),
                metadata={"type": " ".join(type_text.split()),
                          "annotations": _annotations(m.group("prefix"))}))
            self._type_refs(jf, out, owner.qname, type_text, line)

        for method in jf.methods:
            body = jf.masked[method.open:method.close]
            for lm in LOCAL_RE.finditer(body):
                method.locals.setdefault(lm.group("name"), lm.group("type"))
                self._type_refs(jf, out, method.qname, lm.group("type"),
                                jf.line(method.open + lm.start()))
            for vm in VAR_NEW_RE.finditer(body):
                method.locals.setdefault(vm.group(1), vm.group(2))

    def _type_refs(self, jf: _JavaFile, out: ParsedFile, src: str, type_text: str,
                   line: int) -> None:
        """REFERENCES for every repo-worthy type named in a declared type,
        generic arguments included: `Map<String, List<Order>>` → Order."""
        for name in TYPE_NAME_RE.findall(re.sub(_ANN, " ", type_text)):
            if name[0].isupper() or "." in name:
                if not jf.is_noise(name) and not jf.is_noise(jf.qualify(name)):
                    out.refs.append(SymbolRef(src, jf.qualify(name), EdgeKind.REFERENCES, line))

    # ---------------- statement bodies -------------------------------------
    def _owner_at(self, jf: _JavaFile, pos: int) -> tuple[str, _Method | None, _Type | None]:
        method = jf.method_at(pos)
        if method is not None:
            return method.qname, method, method.owner
        t = jf.type_at(pos)
        return (t.qname if t else ""), None, t

    def _var_type(self, name: str, method: _Method | None, t: _Type | None) -> str:
        if method is not None and name in method.locals:
            return _base_type(method.locals[name])
        while t is not None:
            if name in t.fields:
                return _base_type(t.fields[name])
            t = t.parent
        return ""

    def _bodies(self, jf: _JavaFile, out: ParsedFile) -> None:
        seen: set[tuple[str, str, str]] = set()
        first_type = min((t.decl for t in jf.types), default=len(jf.masked))

        def emit(src: str, target: str, kind: str, pos: int) -> None:
            if not src or not target or target.startswith(_EXTERNAL_PREFIXES):
                return
            key = (src, target, kind)
            if key not in seen:
                seen.add(key)
                out.refs.append(SymbolRef(src, target, kind, jf.line(pos)))

        for m in NEW_RE.finditer(jf.masked, first_type):
            src, _, _ = self._owner_at(jf, m.start())
            if not jf.is_noise(m.group("type")):
                emit(src, jf.qualify(m.group("type")), EdgeKind.CALLS, m.start())
        for m in THROW_RE.finditer(jf.masked, first_type):
            src, _, _ = self._owner_at(jf, m.start())
            if not jf.is_noise(m.group("type")):
                emit(src, jf.qualify(m.group("type")), EdgeKind.THROWS, m.start())
        for m in TYPE_USE_RE.finditer(jf.masked, first_type):
            name = next(g for g in m.groups() if g)
            src, _, _ = self._owner_at(jf, m.start())
            if not jf.is_noise(name):
                emit(src, jf.qualify(name), EdgeKind.REFERENCES, m.start())

        for m in CALL_RE.finditer(jf.masked, first_type):
            callee = m.group("callee")
            before = jf.masked[max(0, m.start() - 8):m.start()]
            if re.search(r"\bnew\s+$", before) or callee.split(".")[0] in KEYWORDS - {"this", "super"}:
                continue
            if m.start("callee") in jf.decl_names:
                continue                               # `void pay(...)` declares, not calls
            prev = re.search(r"([\w$]+)\s*$", jf.masked[max(0, m.start() - 40):m.start()])
            if prev and prev.group(1) not in _CALL_PRECEDERS:
                continue                               # `Type name(` — a local/anonymous method header
            src, method, owner = self._owner_at(jf, m.start())
            if not method and (owner is None or jf.depth_at(m.start()) < owner.inner_depth):
                continue                               # outside any body we attribute
            target = self._call_target(jf, callee, method, owner)
            if target:
                emit(src, target, EdgeKind.CALLS, m.start())

    def _call_target(self, jf: _JavaFile, callee: str, method: _Method | None,
                     owner: _Type | None) -> str:
        parts = callee.split(".")
        if parts[0] == "this":
            parts = parts[1:]
        elif parts[0] == "super":
            sup = owner.supertypes[0] if owner and owner.supertypes else ""
            return f"{sup}.{parts[1]}" if sup and len(parts) == 2 else ""
        if not parts:
            return ""
        if len(parts) == 1:
            name = parts[0]
            t = owner
            while t is not None:                      # own or an enclosing class's method
                if name in t.methods:
                    return f"{t.qname}.{name}"
                t = t.parent
            if name in jf.static_imports:
                return jf.static_imports[name]
            sup = next((x.superclass for x in _lineage(owner) if x.superclass), "")
            if sup and name[0].islower():
                return f"{sup}.{name}"                 # inherited: `audit()` → BaseService.audit
            # Java methods are lowerCamelCase; a bare Capitalized "call" is an
            # enum constant `RED("r")` or a record header, not a call.
            return "" if name in KEYWORDS or name[0].isupper() else name
        head, member = parts[0], parts[-1]
        if head[0].isupper():
            if jf.is_noise(head) or jf.is_noise(jf.qualify(head)):
                return ""
            return jf.qualify(".".join(parts))
        var_type = self._var_type(head, method, owner) if len(parts) == 2 else ""
        if var_type:
            if jf.is_noise(var_type) or jf.is_noise(jf.qualify(var_type)):
                return ""
            return f"{jf.qualify(var_type)}.{member}"
        if any(p[:1].isupper() for p in parts[1:-1]):
            return callee                              # fully qualified: com.acme.Util.fmt
        return callee if len(parts) == 2 else ""       # receiver heuristic gets `cart.total`
