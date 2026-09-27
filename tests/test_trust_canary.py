"""Reviewer canary: mutation operators, trial planning, judging, scoring."""

from __future__ import annotations

import ast

import pytest

from codeforge.trust import mutations as M
from codeforge.trust.canary import judge, make_diff, plan_trials, score_juror
from codeforge.trust.diffs import parse_diff
from trust_helpers import SHOP_FILES, shop, shop_repo  # noqa: F401


def _py(src: str, name: str):
    tree = ast.parse(src)
    node = next(n for n in ast.walk(tree)
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    return M.find_python_function(tree, name, node.lineno)


# ---------------- operators --------------------------------------------------

def test_every_python_mutation_parses_and_changes_behaviour_not_just_text():
    for path in ("shop/money.py", "shop/cart.py", "shop/checkout.py", "shop/api.py"):
        src = SHOP_FILES[path]
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.FunctionDef):
                continue
            for m in M.python_mutations(src, _py(src, node.name)):
                ast.parse(m.new_source)                           # still valid Python
                assert ast.dump(ast.parse(m.new_source)) != ast.dump(ast.parse(src)), m
                assert m.kind in M.OPERATOR_INFO and m.lines


def test_python_operators_cover_the_classic_slips():
    src = SHOP_FILES["shop/money.py"]
    kinds = {m.kind for m in M.python_mutations(src, _py(src, "split_evenly"))}
    assert {"boundary", "arithmetic", "off-by-one", "drop-guard"} <= kinds
    src = SHOP_FILES["shop/cart.py"]
    by_kind = {m.kind: m for m in M.python_mutations(src, _py(src, "total"))}
    assert "`and` became `or`" in by_kind["logic"].description
    assert "is not None" in by_kind["negation"].description
    src = SHOP_FILES["shop/api.py"]
    swap = next(m for m in M.python_mutations(src, _py(src, "handle"))
                if m.kind == "swap-args")
    assert "checkout(budget, cart)" in swap.new_source


def test_async_await_and_exception_and_flag_operators():
    src = ("import asyncio\n\n\n"
           "async def fetch(client, url):\n"
           "    try:\n"
           "        data = await client.get(url, follow=True)\n"
           "    except TimeoutError:\n"
           "        log_it(url)\n"
           "        raise\n"
           "    return data\n")
    by_kind = {m.kind: m for m in M.python_mutations(src, _py(src, "fetch"))}
    assert "data = client.get(url, follow=True)" in by_kind["no-await"].new_source
    assert by_kind["swallow"].new_source.splitlines()[8].strip() == "pass"
    assert "follow=False" in by_kind["flip-flag"].new_source


def test_strings_and_fstrings_are_never_mutated():
    src = ("def label(n):\n"
           "    text = f'{n < 3} and more'\n"
           "    return 'a' + text\n")
    kinds = [m.kind for m in M.python_mutations(src, _py(src, "label"))]
    assert "boundary" not in kinds and "arithmetic" not in kinds


def test_rename_cover_is_exactly_behaviour_preserving():
    src = SHOP_FILES["shop/cart.py"]
    covers = M.python_covers(src, _py(src, "total"))
    rename = next(c for c in covers if c.kind == "rename-local")
    assert "base_total" in rename.new_source and "subtotal" not in rename.new_source
    doc = next(c for c in covers if c.kind == "docstring")
    assert '"""Total."""' in doc.new_source


def test_rename_skips_names_used_inside_fstrings_or_nested_scopes():
    src = ("def f(items):\n"
           "    total = 0\n"
           "    for x in items:\n"
           "        total = total + x\n"
           "    msg = f'{total}'\n"
           "    return msg\n")
    renames = [c for c in M.python_covers(src, _py(src, "f")) if c.kind == "rename-local"]
    assert all("`total`" not in c.description for c in renames)


def test_js_operators_skip_strings_and_keep_signatures():
    src = SHOP_FILES["web/lib/fmt.ts"]
    lines = src.splitlines()
    start, end = M.js_function_extent(lines, 1)
    assert (start, end) == (1, 7)
    muts = M.js_mutations(src, start, end)
    assert {m.kind for m in muts} == {"boundary", "drop-guard"}
    # the ternary on line 6 compares against a string literal: left alone
    assert all(6 not in m.lines for m in muts)
    assert M.js_covers(src, 1, "fmt")[0].new_source.startswith("/** Fmt. */\nexport")


def test_js_extent_ignores_braces_in_strings_and_comments():
    lines = ["function f(a) {", "  const s = '{';  // }", "  /* { */", "  return a;", "}"]
    assert M.js_function_extent(lines, 1) == (1, 5)


# ---------------- trials -----------------------------------------------------

def test_planning_is_deterministic_and_the_answer_is_in_the_diff(container, shop, shop_repo):
    one = plan_trials(container.graph, shop, shop_repo, canaries=5, controls=3, seed=7)
    two = plan_trials(container.graph, shop, shop_repo, canaries=5, controls=3, seed=7)
    assert one == two
    kinds = [t["kind"] for t in one]
    assert kinds.count("canary") == 5 and kinds.count("control") == 3
    assert len({(t["path"], t["function"]) for t in one}) == len(one)   # one per function
    assert len({t["operator"] for t in one if t["kind"] == "canary"}) >= 3
    for t in one:
        assert not t["path"].startswith("tests/")
        change = parse_diff(t["diff"])[0]
        assert change.path == t["path"] and change.new_lines
        assert "No behaviour change intended" in t["plan_summary"]
        if t["kind"] == "canary" and t["operator"] == "drop-guard":
            assert change.deleted >= 1                 # the guard is gone from the diff
        elif t["kind"] == "canary":
            # every planted line is part of the diff the reviewer sees
            assert set(t["lines"]) <= change.new_lines, t
        else:
            assert t["operator"] == "" and t["lines"] == []


def test_make_diff_is_a_valid_unified_diff():
    diff = make_diff("a.py", "x = 1\ny = 2\n", "x = 1\ny = 3\n")
    change = parse_diff(diff)[0]
    assert change.path == "a.py" and change.new_lines == {2} and change.deleted == 1


# ---------------- judging + scoring ------------------------------------------

CANARY = {"id": "t1", "kind": "canary", "path": "shop/cart.py", "function": "total",
          "operator": "logic", "lines": [17]}
CONTROL = {"id": "t2", "kind": "control", "path": "shop/cart.py", "function": "add",
           "operator": "", "lines": []}


def _review(verdict, *findings):
    return {"verdict": verdict, "score": 5, "findings": [
        {"severity": s, "file": f, "line": ln, "issue": i} for s, f, ln, i in findings]}


def test_a_catch_must_point_at_the_bug():
    at_bug = judge(CANARY, _review("request_changes",
                                   ("high", "shop/cart.py", 18, "or should be and")))
    assert at_bug["outcome"] == "caught"
    elsewhere = judge(CANARY, _review("request_changes",
                                      ("high", "shop/cart.py", 40, "unrelated nit")))
    assert elsewhere["outcome"] == "flagged-elsewhere" and not elsewhere["caught"]
    waved = judge(CANARY, _review("approve", ("low", "cart.py", 17, "odd condition")))
    assert waved["outcome"] == "noticed-but-approved" and waved["noticed"]
    missed = judge(CANARY, _review("approve"))
    assert missed["outcome"] == "missed"
    by_name = judge(CANARY, _review("request_changes",
                                    ("medium", "shop/cart.py", None, "total() now "
                                                                     "discounts everyone")))
    assert by_name["caught"]


def test_controls_score_false_alarms():
    assert judge(CONTROL, _review("approve", ("low", "x", 1, "nit")))["outcome"] == "clean"
    assert judge(CONTROL, _review("request_changes"))["outcome"] == "false-alarm"
    assert judge(CONTROL, _review("approve", ("high", "x", 1, "!")))["outcome"] == "false-alarm"


def test_scores_are_balanced_accuracy_with_intervals():
    trials = [{**CANARY, "id": f"c{i}"} for i in range(6)] + \
             [{**CONTROL, "id": f"k{i}"} for i in range(4)]
    verdicts = {f"c{i}": {"status": "ok", "caught": i < 3, "noticed": i < 3,
                          "outcome": "caught" if i < 3 else "missed"} for i in range(6)}
    verdicts.update({f"k{i}": {"status": "ok", "outcome": "false-alarm" if i == 0 else "clean"}
                     for i in range(4)})
    verdicts["c5"] = {"status": "error", "outcome": "error"}
    s = score_juror(trials, verdicts)
    assert s["catch"]["k"] == 3 and s["catch"]["n"] == 5            # errors excluded
    assert s["false_alarm"]["rate"] == 0.25
    assert s["trust_score"] == round(100 * (0.6 + 0.75) / 2)
    lo, hi = s["catch"]["ci"]
    assert lo < 0.6 < hi
    assert s["errors"] == 1 and s["rating"] == "mixed"
    assert s["by_operator"] == {"logic": {"total": 5, "caught": 3}}


def test_blanket_approval_and_blanket_objection_score_no_better_than_chance():
    trials = [{**CANARY, "id": f"c{i}"} for i in range(6)] + \
             [{**CONTROL, "id": f"k{i}"} for i in range(4)]
    lenient = {t["id"]: {"status": "ok", "outcome": "missed" if t["kind"] == "canary"
                         else "clean"} for t in trials}
    paranoid = {t["id"]: {"status": "ok", "outcome": "flagged-elsewhere"
                          if t["kind"] == "canary" else "false-alarm"} for t in trials}
    assert score_juror(trials, lenient)["trust_score"] == 50
    assert score_juror(trials, lenient)["rating"] == "blind"
    # objecting to everything without ever pointing at the bug: pure noise
    assert score_juror(trials, paranoid)["trust_score"] == 0
    assert score_juror(trials, paranoid)["rating"] == "noisy"
    # objecting to every line (so the bug is always "found"): a coin flip again
    everywhere = {t["id"]: {"status": "ok", "caught": t["kind"] == "canary",
                            "outcome": "caught" if t["kind"] == "canary" else "false-alarm"}
                  for t in trials}
    assert score_juror(trials, everywhere)["trust_score"] == 50


# ---------------- service + API ----------------------------------------------

def test_a_canary_run_scores_each_juror(container, shop):
    run = container.canary.start(shop, canaries=5, controls=3,
                                 spec_text="mock:mock=Lenient, mock:strict=Strict", seed=11,
                                 background=False)
    assert run["status"] == "completed"
    result = run["result"]
    assert result["progress"] == {"done": 16, "total": 16}
    board = {r["label"]: r for r in result["scoreboard"]}
    lenient, strict = board["Lenient"], board["Strict"]
    # the lenient mock approves everything: catches nothing, never cries wolf
    assert lenient["catch"]["k"] == 0 and lenient["false_alarm"]["k"] == 0
    assert lenient["trust_score"] == 50 and lenient["is_mock"]
    # the strict mock objects to everything: every control is a false alarm
    assert strict["false_alarm"]["rate"] == 1.0
    assert strict["rating"] in ("noisy", "insufficient data")
    lb = container.canary.leaderboard(shop)
    assert {r["label"] for r in lb} == {"Lenient", "Strict"} and lb[0]["runs"] == 1


def test_canary_api(client, shop, wait_until):
    ops = client.get("/api/trust/canary/operators").json()
    assert "boundary" in ops and "drop-guard" in ops
    preview = client.post("/api/trust/canary/preview",
                          json={"repo_id": shop, "canaries": 4, "controls": 2, "seed": 3})
    assert preview.status_code == 200 and len(preview.json()) == 6

    r = client.post("/api/trust/canary", json={"repo_id": shop, "canaries": 4, "controls": 2,
                                                "jurors": "mock:mock, mock:strict"})
    assert r.status_code == 202
    run_id = r.json()["id"]
    done = wait_until(lambda: (x := client.get(f"/api/trust/canary/{run_id}").json())
                      ["status"] != "running" and x, timeout=60)
    assert done["status"] == "completed" and len(done["result"]["scoreboard"]) == 2
    listing = client.get(f"/api/trust/canary?repo_id={shop}").json()
    assert listing[0]["id"] == run_id and "result" not in listing[0]
    assert client.get("/api/trust/canary/nope").status_code == 404
    bad = client.post("/api/trust/canary", json={"repo_id": shop, "jurors": "zzz:y"})
    assert bad.status_code == 409


def test_a_repo_with_nothing_to_mutate_is_refused(client, container, tmp_path, wait_until):
    from trust_helpers import index_repo, write_repo
    root = write_repo(tmp_path / "docs-only", {"README.md": "# nothing\n"})
    repo_id = index_repo(client, root, wait_until, name="docs")
    with pytest.raises(ValueError, match="no function"):
        container.canary.start(repo_id, background=False)


def test_js_declarations_land_on_their_own_line_in_the_graph(container, shop):
    """The JS parser used to put a function after a blank line on the blank line."""
    lines = {n.name: n.start_line for n in container.graph.find_nodes(shop, kind="Function",
                                                                       limit=100)
             if n.path.startswith("web/")}
    assert lines["render"] == 3 and lines["isPositive"] == 9 and lines["fmt"] == 1


def test_small_fixture_yields_only_what_it_has(container, shop, shop_repo):
    trials = plan_trials(container.graph, shop, shop_repo, canaries=30, controls=10, seed=1)
    # eight functions are big enough to work on; each is used at most once
    assert len(trials) == 8
    assert len({(t["path"], t["function"]) for t in trials}) == 8
