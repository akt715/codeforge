"""Bug planting for the reviewer canary: small, realistic, *known* defects
injected into a repository's own functions.

Mutation testing asks whether a test suite notices a deliberately broken
program. The canary asks the same of a code reviewer — human or model — and it
has to be done on the team's own code: a reviewer that aces a public benchmark
may still wave through an inverted guard in a domain it has never seen.

Every operator here produces a change that

* still parses (checked by re-parsing Python; the JavaScript/TypeScript/Java
  operators only swap tokens between operands, so structure is preserved),
* is a plausible slip a person or an agent actually makes — a boundary off by
  one, a negation dropped, `and` for `or`, a guard deleted, arguments swapped,
  an exception swallowed, an `await` forgotten — and
* changes behaviour, so a correct review of a "no behaviour change" refactor
  must object to it.

To keep the planted line from being the only line in the diff (which would
point straight at it), trials wrap each mutation in a *cover*: a genuinely
behaviour-preserving edit — renaming a local variable, adding a docstring or a
JSDoc line. The same covers, alone, are the canary's *controls*: clean changes
on which any objection is a false alarm.

Nothing here writes to disk; every function maps source text to source text.
"""

from __future__ import annotations

import ast
import builtins
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------
OPERATOR_INFO = {
    "boundary": "Boundary off by one (`<` ↔ `<=`, `>` ↔ `>=`)",
    "negation": "Inverted comparison (`==` ↔ `!=`, `is` ↔ `is not`, `in` ↔ `not in`)",
    "logic": "Wrong logical operator (`and` ↔ `or`, `&&` ↔ `||`)",
    "drop-not": "Dropped negation (`not x` → `x`)",
    "arithmetic": "Wrong arithmetic (`+` ↔ `-`, `//` → `/`)",
    "off-by-one": "Loop bound off by one (`range(n)` → `range(n - 1)`)",
    "drop-guard": "Deleted guard clause (an `if …: raise/return` removed)",
    "swap-args": "Swapped call arguments (`f(a, b)` → `f(b, a)`)",
    "swallow": "Swallowed exception (`raise` → `pass` in a handler)",
    "no-await": "Missing `await`",
    "flip-flag": "Flipped boolean flag (`flag=True` → `flag=False`)",
}


@dataclass
class Edit:
    """One applied change: the new full source, what it did, and the lines of
    the NEW source it touched (1-based) — a mutation's `lines` are where a
    reviewer should point."""

    kind: str
    description: str
    new_source: str
    lines: list[int] = field(default_factory=list)


def _humanize(name: str) -> str:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.strip("_")).replace("_", " ").split()
    text = " ".join(words).lower()
    return (text[:1].upper() + text[1:]) if text else "Helper"


def _replace_span(lines: list[str], line: int, start: int, end: int, text: str) -> list[str]:
    """Replace [start, end) on 1-based `line` (single-line span)."""
    out = list(lines)
    src = out[line - 1]
    out[line - 1] = src[:start] + text + src[end:]
    return out


def _parses(source: str) -> bool:
    try:
        ast.parse(source)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------
_BOUNDARY = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="),
             ast.GtE: (">=", ">")}
_NEGATION = {ast.Eq: ("==", "!="), ast.NotEq: ("!=", "=="), ast.Is: ("is", "is not"),
             ast.IsNot: ("is not", "is"), ast.In: ("in", "not in"),
             ast.NotIn: ("not in", "in")}
_TOKEN_RE = {
    "<": r"(?<![<>=!])<(?![<=])", "<=": r"<=", ">": r"(?<![<>=\-])>(?![>=])", ">=": r">=",
    "==": r"==", "!=": r"!=", "is": r"\bis\b(?!\s+not\b)", "is not": r"\bis\s+not\b",
    "in": r"(?<!not )\bin\b", "not in": r"\bnot\s+in\b", "and": r"\band\b", "or": r"\bor\b",
    "+": r"(?<![+=])\+(?![+=])", "-": r"(?<![\-=])-(?![\-=>])", "//": r"//(?!=)",
}
# Calls whose first two positional arguments commute, or whose swap is a type
# error on every call (and so not a subtle bug) — never swapped.
_NO_SWAP = {"max", "min", "print", "set", "sum", "len", "abs", "round", "isinstance",
            "issubclass", "getattr", "hasattr", "setattr", "format", "str", "int", "float",
            "bool", "zip", "any", "all", "map", "filter", "enumerate", "range", "super",
            "type", "sorted", "reversed", "tuple", "list", "dict", "frozenset", "join",
            "extend", "update", "add", "discard", "union", "intersection", "log", "debug",
            "info", "warning", "error", "exception", "critical"}


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _inside(node: ast.AST, parents: dict, kinds: tuple) -> bool:
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, kinds):
            return True
        cur = parents.get(cur)
    return False


def find_python_function(tree: ast.AST, name: str, line: int):
    """The (async) def called `name` whose `def` line is `line` (±2, since a
    parser may report the first decorator's line instead)."""
    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if abs(node.lineno - line) <= 2 or abs(start - line) <= 2:
                if best is None or abs(node.lineno - line) < abs(best.lineno - line):
                    best = node
    return best


def _token_between(lines: list[str], left: ast.AST, right: ast.AST, token: str):
    """(line, start, end) of `token` between two operands on one line."""
    if left.end_lineno != right.lineno:
        return None
    line = lines[right.lineno - 1]
    seg_start, seg_end = left.end_col_offset, right.col_offset
    if seg_start is None or seg_end is None or seg_end <= seg_start:
        return None
    segment = line[seg_start:seg_end]
    matches = list(re.finditer(_TOKEN_RE[token], segment))
    if len(matches) != 1:
        return None
    m = matches[0]
    return right.lineno, seg_start + m.start(), seg_start + m.end()


def _stmt_alone_on_lines(lines: list[str], node: ast.stmt) -> bool:
    first = lines[node.lineno - 1]
    last = lines[node.end_lineno - 1]
    return (first[:node.col_offset].strip() == ""
            and last[node.end_col_offset:].strip() in ("", ))


def python_mutations(source: str, func: ast.AST) -> list[Edit]:
    """Every applicable single mutation of `func` in `source`, each applied to
    the original source independently."""
    tree_lines = source.splitlines()
    out: list[Edit] = []
    parents = _parent_map(func)
    nodes = [n for n in ast.walk(func) if not _inside(n, parents, (ast.JoinedStr,))]
    is_async = isinstance(func, ast.AsyncFunctionDef)

    def emit(kind: str, description: str, new_lines: list[str], targets: list[int]) -> None:
        text = "\n".join(new_lines) + ("\n" if source.endswith("\n") else "")
        if text != source and _parses(text):
            out.append(Edit(kind, description, text, sorted(set(targets))))

    for node in nodes:
        # comparisons: boundary + negation
        if isinstance(node, ast.Compare):
            left = node.left
            for op, right in zip(node.ops, node.comparators):
                for table, kind in ((_BOUNDARY, "boundary"), (_NEGATION, "negation")):
                    if type(op) in table:
                        old, new = table[type(op)]
                        span = _token_between(tree_lines, left, right, old)
                        if span:
                            ln, a, b = span
                            code = tree_lines[ln - 1].strip()
                            emit(kind, f"`{old}` became `{new}` in `{code}`",
                                 _replace_span(tree_lines, ln, a, b, new), [ln])
                left = right
        elif isinstance(node, ast.BoolOp) and len(node.values) >= 2:
            old, new = ("and", "or") if isinstance(node.op, ast.And) else ("or", "and")
            span = _token_between(tree_lines, node.values[0], node.values[1], old)
            if span:
                ln, a, b = span
                emit("logic", f"`{old}` became `{new}` in "
                              f"`{tree_lines[ln - 1].strip()}`",
                     _replace_span(tree_lines, ln, a, b, new), [ln])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            parent = parents.get(node)
            if isinstance(parent, (ast.If, ast.While, ast.IfExp, ast.Return, ast.Assert)) \
                    and node.lineno == node.operand.lineno:
                ln = node.lineno
                line = tree_lines[ln - 1]
                segment = line[node.col_offset:node.operand.col_offset]
                if segment.strip() == "not":
                    new_lines = _replace_span(tree_lines, ln, node.col_offset,
                                              node.operand.col_offset, "")
                elif re.fullmatch(r"not\s*\(", segment):
                    new_lines = _replace_span(tree_lines, ln, node.col_offset,
                                              node.operand.col_offset, "(")
                else:
                    continue
                emit("drop-not", f"dropped `not` in `{line.strip()}`", new_lines, [ln])
        elif isinstance(node, ast.BinOp):
            texty = (ast.JoinedStr, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp)
            if any(isinstance(side, texty) or (isinstance(side, ast.Constant)
                                               and isinstance(side.value, (str, bytes)))
                   for side in (node.left, node.right)):
                continue
            swap = {ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.FloorDiv: ("//", "/")}
            if type(node.op) in swap:
                old, new = swap[type(node.op)]
                span = _token_between(tree_lines, node.left, node.right, old)
                if span:
                    ln, a, b = span
                    emit("arithmetic", f"`{old}` became `{new}` in "
                                       f"`{tree_lines[ln - 1].strip()}`",
                         _replace_span(tree_lines, ln, a, b, new), [ln])
        elif isinstance(node, ast.Call):
            fname = (node.func.id if isinstance(node.func, ast.Name) else
                     node.func.attr if isinstance(node.func, ast.Attribute) else "")
            # range(n) → range(n - 1); range(n + 1) → range(n)
            if fname == "range" and 1 <= len(node.args) <= 2 and not node.keywords:
                arg = node.args[-1]
                if arg.lineno == arg.end_lineno:
                    ln = arg.lineno
                    text = ast.get_source_segment(source, arg) or ""
                    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add) \
                            and isinstance(arg.right, ast.Constant) and arg.right.value == 1:
                        replacement = ast.get_source_segment(source, arg.left) or ""
                    elif isinstance(arg, (ast.Name, ast.Attribute, ast.Call, ast.Subscript)):
                        replacement = f"{text} - 1"
                    else:
                        replacement = ""
                    if replacement:
                        emit("off-by-one", f"`range({text})` became `range({replacement})`",
                             _replace_span(tree_lines, ln, arg.col_offset, arg.end_col_offset,
                                           replacement), [ln])
            # swapped arguments
            simple = (ast.Name, ast.Attribute, ast.Constant, ast.Subscript)
            if (fname and fname not in _NO_SWAP and not hasattr(builtins, fname)
                    and len(node.args) >= 2 and not any(isinstance(a, ast.Starred)
                                                        for a in node.args[:2])):
                a0, a1 = node.args[0], node.args[1]
                if (isinstance(a0, simple) and isinstance(a1, simple)
                        and a0.lineno == a0.end_lineno == a1.lineno == a1.end_lineno):
                    t0 = ast.get_source_segment(source, a0) or ""
                    t1 = ast.get_source_segment(source, a1) or ""
                    if t0 and t1 and t0 != t1:
                        ln = a0.lineno
                        swapped = _replace_span(tree_lines, ln, a1.col_offset,
                                                a1.end_col_offset, t0)
                        swapped = _replace_span(swapped, ln, a0.col_offset,
                                                a0.end_col_offset, t1)
                        emit("swap-args", f"arguments of `{fname}({t0}, {t1})` swapped",
                             swapped, [ln])
            # flipped boolean keyword flag
            for kw in node.keywords:
                if kw.arg and isinstance(kw.value, ast.Constant) \
                        and isinstance(kw.value.value, bool) \
                        and kw.value.lineno == kw.value.end_lineno:
                    new = "False" if kw.value.value else "True"
                    ln = kw.value.lineno
                    emit("flip-flag", f"`{kw.arg}={kw.value.value}` became `{kw.arg}={new}` "
                                      f"in the call to `{fname or 'a function'}`",
                         _replace_span(tree_lines, ln, kw.value.col_offset,
                                       kw.value.end_col_offset, new), [ln])
        elif isinstance(node, ast.Await) and is_async:
            if node.lineno == node.value.lineno:
                ln = node.lineno
                line = tree_lines[ln - 1]
                if line[node.col_offset:node.value.col_offset].strip() == "await":
                    emit("no-await", f"`await` dropped in `{line.strip()}`",
                         _replace_span(tree_lines, ln, node.col_offset,
                                       node.value.col_offset, ""), [ln])

    # statement-level operators
    for node in ast.walk(func):
        # a guard clause deleted: `if cond: raise/return` with nothing else
        if isinstance(node, ast.If) and not node.orelse and len(node.body) == 1 \
                and isinstance(node.body[0], (ast.Raise, ast.Return)) \
                and not isinstance(node.test, ast.Constant):
            parent = parents.get(node)
            siblings = next((getattr(parent, f) for f in ("body", "orelse", "finalbody")
                             if node in (getattr(parent, f, None) or [])), [])
            if len(siblings) > 1 and _stmt_alone_on_lines(tree_lines, node):
                new_lines = tree_lines[:node.lineno - 1] + tree_lines[node.end_lineno:]
                at = node.lineno
                guard = tree_lines[node.lineno - 1].strip()
                emit("drop-guard", f"guard `{guard}` … removed", new_lines,
                     [max(1, at - 1), min(at, len(new_lines))])
        # a swallowed exception
        if isinstance(node, ast.ExceptHandler) and node.body \
                and isinstance(node.body[-1], ast.Raise):
            raise_stmt = node.body[-1]
            if raise_stmt.lineno == raise_stmt.end_lineno \
                    and _stmt_alone_on_lines(tree_lines, raise_stmt):
                ln = raise_stmt.lineno
                line = tree_lines[ln - 1]
                indent = line[:len(line) - len(line.lstrip())]
                new_lines = list(tree_lines)
                new_lines[ln - 1] = f"{indent}pass"
                emit("swallow", f"`{line.strip()}` in an `except` block became `pass`",
                     new_lines, [ln])
    # deterministic order, one entry per (kind, description)
    seen, unique = set(), []
    for e in out:
        key = (e.kind, e.description, tuple(e.lines))
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def _locals_renamable(func: ast.AST, source: str) -> list[str]:
    params = {a.arg for a in ast.walk(func) if isinstance(a, ast.arg)}
    declared = {n for s in ast.walk(func) if isinstance(s, (ast.Global, ast.Nonlocal))
                for n in s.names}
    parents = _parent_map(func)
    stores: dict[str, int] = {}
    loads: dict[str, int] = {}
    in_fstring: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Name):
            if _inside(node, parents, (ast.JoinedStr,)):
                in_fstring.add(node.id)
            bucket = stores if isinstance(node.ctx, ast.Store) else loads
            bucket[node.id] = bucket.get(node.id, 0) + 1
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                             ast.GeneratorExp)) and node is not func:
            # names bound in nested scopes: renaming across scopes is not safe
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    in_fstring.add(sub.id)
    calls_locals = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                       and n.func.id in ("locals", "vars", "eval", "exec")
                       for n in ast.walk(func))
    if calls_locals:
        return []
    names = [n for n in stores if n not in params and n not in declared
             and n not in in_fstring and len(n) >= 3 and not n.startswith("_")
             and loads.get(n, 0) >= 1 and not n.isupper()]
    return sorted(names, key=lambda n: (-(stores[n] + loads.get(n, 0)), n))


_SYNONYMS = {
    "result": "outcome", "results": "outcomes", "total": "running_total",
    "items": "entries", "item": "entry", "value": "current", "data": "payload",
    "count": "tally", "index": "position", "response": "reply", "res": "reply",
    "out": "collected", "output": "collected", "tmp": "scratch", "temp": "scratch",
    "name": "label", "names": "labels", "text": "content", "path": "location",
    "paths": "locations", "key": "lookup_key", "keys": "lookup_keys", "val": "current",
    "ret": "outcome", "rows": "records", "row": "record", "line": "text_line",
    "lines": "text_lines", "parts": "pieces", "part": "piece", "share": "portion",
    "remainder": "leftover", "extra": "bonus", "amount": "sum_due", "subtotal": "base_total",
    "cents": "amount_cents", "charged": "charged_amount", "fixed": "formatted",
}


def _fresh_name(old: str, taken: set[str]) -> str:
    candidates = [_SYNONYMS.get(old, ""), f"{old}_value", f"current_{old}", f"{old}_1"]
    for c in candidates:
        if c and c not in taken and c.isidentifier():
            return c
    return ""


def _strip_names(tree: ast.AST, mapping: dict[str, str]) -> str:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in mapping:
            node.id = mapping[node.id]
    return ast.dump(tree)


def python_covers(source: str, func: ast.AST) -> list[Edit]:
    """Behaviour-preserving edits of `func`: rename a local, add a docstring."""
    lines = source.splitlines()
    trail = "\n" if source.endswith("\n") else ""
    covers: list[Edit] = []
    taken = {n.id for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Name)} | \
        {a.arg for a in ast.walk(ast.parse(source)) if isinstance(a, ast.arg)} | \
        set(dir(builtins))

    for old in _locals_renamable(func, source)[:3]:
        new = _fresh_name(old, taken)
        if not new:
            continue
        spans = sorted(((n.lineno, n.col_offset, n.end_col_offset) for n in ast.walk(func)
                        if isinstance(n, ast.Name) and n.id == old
                        and n.lineno == n.end_lineno), reverse=True)
        new_lines = list(lines)
        for ln, a, b in spans:
            if new_lines[ln - 1][a:b] != old:
                break
            new_lines = _replace_span(new_lines, ln, a, b, new)
        else:
            text = "\n".join(new_lines) + trail
            try:
                # exactly a consistent rename: mapping the new name back must
                # give the original program, node for node
                same = _strip_names(ast.parse(text), {new: old}) == ast.dump(ast.parse(source))
            except SyntaxError:
                same = False
            if same:
                covers.append(Edit("rename-local", f"renamed local `{old}` → `{new}`", text,
                                   sorted({ln for ln, _, _ in spans})))
                break

    body = getattr(func, "body", [])
    has_doc = bool(body) and isinstance(body[0], ast.Expr) \
        and isinstance(getattr(body[0], "value", None), ast.Constant) \
        and isinstance(body[0].value.value, str)
    if body and not has_doc and body[0].lineno > func.lineno:
        first = lines[body[0].lineno - 1]
        indent = first[:len(first) - len(first.lstrip())]
        doc = f'{indent}"""{_humanize(func.name)}."""'
        at = body[0].lineno - 1
        # decorators/multi-line signatures: insert right before the first statement
        new_lines = lines[:at] + [doc] + lines[at:]
        text = "\n".join(new_lines) + trail
        if _parses(text):
            covers.append(Edit("docstring", f"added a docstring to `{func.name}`", text,
                               [at + 1]))
    return covers


# ---------------------------------------------------------------------------
# JavaScript / TypeScript (token-level: no parser dependency)
# ---------------------------------------------------------------------------
_JS_UNSAFE = re.compile(r"""['"`]|//|/\*|\*/""")
_JS_SWAPS = (
    ("boundary", r"(?<=\s)<(?=\s)", "<", "<="), ("boundary", r"(?<=\s)<=(?=\s)", "<=", "<"),
    ("boundary", r"(?<=\s)>(?=\s)", ">", ">="), ("boundary", r"(?<=\s)>=(?=\s)", ">=", ">"),
    ("negation", r"(?<=\s)===(?=\s)", "===", "!=="), ("negation", r"(?<=\s)!==(?=\s)", "!==", "==="),
    ("negation", r"(?<=\s)==(?=\s)", "==", "!="), ("negation", r"(?<=\s)!=(?=\s)", "!=", "=="),
    ("logic", r"(?<=\s)&&(?=\s)", "&&", "||"), ("logic", r"(?<=\s)\|\|(?=\s)", "||", "&&"),
)


def js_function_extent(lines: list[str], decl_line: int, max_lines: int = 300):
    """(start, end) 1-based lines of the function declared on `decl_line`, by
    brace matching that skips strings, template literals and comments."""
    depth, opened = 0, False
    in_str: str = ""
    in_block_comment = False
    for idx in range(decl_line - 1, min(len(lines), decl_line - 1 + max_lines)):
        line = lines[idx]
        i = 0
        while i < len(line):
            ch = line[i]
            two = line[i:i + 2]
            if in_block_comment:
                if two == "*/":
                    in_block_comment, i = False, i + 2
                    continue
            elif in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = ""
            elif two == "//":
                break
            elif two == "/*":
                in_block_comment, i = True, i + 2
                continue
            elif ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "{":
                depth, opened = depth + 1, True
            elif ch == "}":
                depth -= 1
                if opened and depth == 0:
                    return decl_line, idx + 1
            i += 1
        if in_str in ("'", '"'):
            in_str = ""                      # unterminated quote: recover per line
    return None


def js_mutations(source: str, start: int, end: int) -> list[Edit]:
    lines = source.splitlines()
    trail = "\n" if source.endswith("\n") else ""
    out: list[Edit] = []

    def emit(kind, description, new_lines, targets):
        text = "\n".join(new_lines) + trail
        if text != source:
            out.append(Edit(kind, description, text, targets))

    for ln in range(start + 1, end):         # body only, never the signature
        line = lines[ln - 1]
        code = line.strip()
        if not code or _JS_UNSAFE.search(line) or code.startswith(("import ", "export ")):
            continue
        for kind, pattern, old, new in _JS_SWAPS:
            hits = list(re.finditer(pattern, line))
            if len(hits) == 1:
                m = hits[0]
                emit(kind, f"`{old}` became `{new}` in `{code}`",
                     _replace_span(lines, ln, m.start(), m.end(), new), [ln])
        m = re.search(r"(\(|return\s+)!(?=[A-Za-z_$(])", line)
        if m and line.count("!") == 1:
            emit("drop-not", f"dropped `!` in `{code}`",
                 _replace_span(lines, ln, m.end() - 1, m.end(), ""), [ln])
        m = re.search(r"\bawait\s+", line)
        if m:
            emit("no-await", f"`await` dropped in `{code}`",
                 _replace_span(lines, ln, m.start(), m.end(), ""), [ln])
    # guard clauses: `if (...) return/throw ...;` or a 3-line `if (...) {` block
    for ln in range(start + 1, end):
        line = lines[ln - 1]
        if _JS_UNSAFE.search(line.split("return")[0].split("throw")[0]):
            continue
        if re.match(r"^\s*if \(.*\)\s*(return|throw)\b.*;\s*$", line):
            new_lines = lines[:ln - 1] + lines[ln:]
            emit("drop-guard", f"guard `{line.strip()}` removed", new_lines,
                 [max(1, ln - 1), ln])
        elif (re.match(r"^\s*if \(.*\)\s*\{\s*$", line) and ln + 2 < end
              and re.match(r"^\s*(return|throw)\b.*;\s*$", lines[ln])
              and lines[ln + 1].strip() == "}"):
            new_lines = lines[:ln - 1] + lines[ln + 2:]
            emit("drop-guard", f"guard `{line.strip()} {lines[ln].strip()} }}` removed",
                 new_lines, [max(1, ln - 1), ln])
    return out


def js_covers(source: str, start: int, name: str,
              above_annotations: bool = False) -> list[Edit]:
    """A doc comment on the declaration. With `above_annotations` (Java) it
    goes above any `@Override`-style lines, where Javadoc belongs — almost
    every Java method has one, so refusing them would leave no covers."""
    lines = source.splitlines()
    trail = "\n" if source.endswith("\n") else ""
    at = start
    if above_annotations:
        while at >= 2 and lines[at - 2].strip().startswith("@"):
            at -= 1
    decl = lines[at - 1]
    prev = lines[at - 2].strip() if at >= 2 else ""
    if prev.endswith("*/") or prev.startswith(("@", "//")):
        return []
    indent = decl[:len(decl) - len(decl.lstrip())]
    new_lines = lines[:at - 1] + [f"{indent}/** {_humanize(name)}. */"] + lines[at - 1:]
    return [Edit("jsdoc", f"added a doc comment to `{name}`", "\n".join(new_lines) + trail,
                 [at])]
