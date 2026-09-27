"""Blast radius (codeforge.trust.impact) and the linker accuracy it rests on.

The fixture is a small layered project where the right answer is knowable by
hand: `shop/money.py` is used by `cart.py`, which is used by `checkout.py`,
which is used by `api.py`; one test covers the cart. It also carries the traps
that used to invent dependencies — a class attribute called `time` next to
modules that `import time`, a nested function called `path` next to modules
that call `Path(...)`, and a TypeScript file calling a name that also exists
in Python.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codeforge.trust.diffs import parse_diff
from codeforge.trust.impact import ImpactAnalyzer, render_impact

FILES = {
    "shop/__init__.py": "",
    "shop/money.py": (
        "def to_cents(amount):\n"
        "    return int(round(amount * 100))\n\n\n"
        "def fmt(cents):\n"
        "    return f'{cents / 100:.2f}'\n"),
    "shop/cart.py": (
        "import time\n"
        "from pathlib import Path\n\n"
        "from .money import to_cents\n\n\n"
        "class Cart:\n"
        "    def __init__(self):\n"
        "        self.items = []\n"
        "        self.created = time.time()\n"
        "        self.root = Path('.')\n\n"
        "    def add(self, price):\n"
        "        self.items.append(to_cents(price))\n\n"
        "    def total(self):\n"
        "        return sum(self.items)\n"),
    "shop/checkout.py": (
        "from shop.cart import Cart\n\n\n"
        "def checkout(cart: Cart):\n"
        "    if cart.total() <= 0:\n"
        "        raise ValueError('empty cart')\n"
        "    return cart.total()\n"),
    "shop/api.py": (
        "from shop.checkout import checkout\n\n\n"
        "def handle(cart):\n"
        "    return {'charged': checkout(cart)}\n"),
    "shop/clock.py": (
        "class Clock:\n"
        "    time = 0\n\n\n"
        "def outer():\n"
        "    def path():\n"
        "        return '/'\n"
        "    return path()\n"),
    "tests/test_cart.py": (
        "from shop.cart import Cart\n\n\n"
        "def test_total():\n"
        "    c = Cart()\n"
        "    c.add(1.5)\n"
        "    assert c.total() == 150\n"),
    "web/app.ts": (
        "import { fmt } from './lib/fmt';\n\n"
        "export function render(x: number) {\n"
        "  return fmt(to_cents(x));\n"
        "}\n"),
    "web/lib/fmt.ts": (
        "export function fmt(n: number) {\n"
        "  return n.toFixed(2);\n"
        "}\n"),
}


@pytest.fixture
def shop_repo(tmp_path: Path) -> Path:
    root = tmp_path / "shop-repo"
    for rel, text in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


@pytest.fixture
def shop(client, shop_repo, wait_until) -> str:
    r = client.post("/api/repos", json={"local_path": str(shop_repo), "name": "shop"})
    repo_id = r.json()["id"]
    run_id = client.post(f"/api/repos/{repo_id}/runs", json={"kind": "full"}).json()["id"]
    wait_until(lambda: client.get(f"/api/runs/{run_id}").json()["status"]
               in ("completed", "failed"))
    return repo_id


def _file_edges(container, repo_id) -> set[tuple[str, str]]:
    fg = ImpactAnalyzer(container.graph, container.pipeline.get_repo).file_graph(repo_id)
    return {(s, d) for s, ds in fg.deps.items() for d in ds}


# ---------------- linker accuracy --------------------------------------------

def test_bare_module_import_does_not_resolve_to_a_same_named_attribute(container, shop):
    edges = _file_edges(container, shop)
    assert ("shop/cart.py", "shop/clock.py") not in edges, (
        "`import time` must not link cart.py to Clock.time")


def test_case_differs_path_call_does_not_hit_nested_function(container, shop):
    edges = _file_edges(container, shop)
    assert not any(d == "shop/clock.py" for _, d in edges), (
        "`Path('.')` resolved to the nested function `path` in clock.py")


def test_relative_python_import_resolves_to_the_module_file(container, shop):
    assert ("shop/cart.py", "shop/money.py") in _file_edges(container, shop)


def test_js_relative_import_resolves_to_the_file(container, shop):
    assert ("web/app.ts", "web/lib/fmt.ts") in _file_edges(container, shop)


def test_resolution_never_crosses_language_families(container, shop):
    edges = _file_edges(container, shop)
    assert ("web/app.ts", "shop/money.py") not in edges


# ---------------- impact ------------------------------------------------------

def test_impact_of_a_central_module_walks_the_dependency_chain(container, shop):
    result = container.impact.for_paths(shop, ["shop/money.py"])
    rings = {d["path"]: d["depth"] for d in result["dependents"]}
    assert rings["shop/cart.py"] == 1
    assert rings["shop/checkout.py"] == 2
    assert rings["shop/api.py"] == 3
    assert "tests/test_cart.py" in rings            # the test that would notice
    money = result["changed"][0]
    assert money["direct_dependents"] == 1
    assert money["transitive_dependents"] == 3
    assert money["tests"] == ["tests/test_cart.py"]
    assert result["untested"] == []
    assert 0 <= result["risk"]["score"] <= 100
    assert result["risk"]["reasons"]


def test_impact_flags_code_no_test_reaches(container, shop):
    result = container.impact.for_paths(shop, ["shop/api.py", "shop/checkout.py"])
    assert "shop/checkout.py" in result["untested"]
    assert any("No test reaches" in r for r in result["risk"]["reasons"])


def test_max_depth_bounds_the_walk(container, shop):
    result = container.impact.for_paths(shop, ["shop/money.py"], max_depth=1)
    assert {d["path"] for d in result["dependents"]} == {"shop/cart.py"}


def test_diff_impact_names_changed_symbols_and_their_callers(container, shop):
    diff = ("diff --git a/shop/cart.py b/shop/cart.py\n"
            "--- a/shop/cart.py\n+++ b/shop/cart.py\n"
            "@@ -16,2 +16,2 @@\n"
            "     def total(self):\n"
            "-        return sum(self.items)\n"
            "+        return sum(self.items) - 1\n")
    result = container.impact.for_diff(shop, diff)
    symbols = {s["name"]: s for s in result["changed"][0]["symbols"]}
    assert "total" in symbols
    assert "shop/checkout.py" in symbols["total"]["caller_files"]
    assert "`total`" in render_impact(result)


def test_new_files_have_no_reach(container, shop):
    result = container.impact.for_paths(shop, ["shop/brand_new.py"])
    assert result["totals"]["transitive"] == 0
    assert result["changed"][0]["in_graph"] is False


def test_impact_api(client, shop):
    r = client.post(f"/api/repos/{shop}/impact", json={"paths": ["shop/money.py"]})
    assert r.status_code == 200
    assert r.json()["totals"]["transitive"] == 3
    assert client.post(f"/api/repos/{shop}/impact", json={}).status_code == 422
    assert client.post("/api/repos/nope/impact",
                       json={"paths": ["x.py"]}).status_code == 404


def test_parse_diff_line_ranges():
    changes = parse_diff("--- a/x.py\n+++ b/x.py\n@@ -3,3 +3,4 @@\n a\n-b\n+c\n+d\n e\n")
    assert changes[0].path == "x.py"
    assert (changes[0].added, changes[0].deleted) == (2, 1)
    assert changes[0].old_ranges() == [(4, 4)]


# ---------------- gates record impact + who decided ------------------------------

def test_workflow_gates_record_impact_and_the_deciding_actor(client, shop, wait_until):
    wf = client.post("/api/workflows", json={"repo_id": shop,
                                             "goal": "tidy shop/money.py"}).json()
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}").json()["state"]
               == "AWAITING_PLAN_APPROVAL", timeout=60)
    impact = client.get(f"/api/workflows/{wf['id']}/impact").json()
    assert impact["plan"] is not None
    assert impact["plan"]["risk"]["level"] in ("low", "medium", "high")

    client.post(f"/api/workflows/{wf['id']}/approve-plan", json={"note": "looks right"})
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}").json()["state"]
               in ("AWAITING_DIFF_APPROVAL", "FAILED"), timeout=90)
    impact = client.get(f"/api/workflows/{wf['id']}/impact").json()
    assert impact["diff"] is not None

    client.post(f"/api/workflows/{wf['id']}/reject", json={"reason": "not now"})
    decisions = client.get(f"/api/workflows/{wf['id']}/decisions").json()
    assert [(d["gate"], d["decision"]) for d in decisions] == [
        ("plan", "approved"), ("diff", "rejected")]
    assert decisions[0]["actor"] == "anonymous"     # open dev mode principal
    assert decisions[0]["note"] == "looks right"
    timeline = client.get(f"/api/workflows/{wf['id']}").json()["timeline"]
    assert any("approved by anonymous" in (t["detail"] or "") for t in timeline)
