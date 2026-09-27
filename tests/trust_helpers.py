"""Shared helpers for the trust-layer tests (jury, evidence, canary, gates).

Imported explicitly (like `conftest_claims`) rather than living in conftest.py,
so the fixtures only exist for the modules that ask for them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

SHOP_FILES = {
    "shop/__init__.py": "",
    "shop/money.py": (
        "def to_cents(amount):\n"
        "    \"\"\"Convert a decimal amount to integer cents.\"\"\"\n"
        "    return int(round(amount * 100))\n\n\n"
        "def fmt(cents):\n"
        "    return f'{cents / 100:.2f}'\n\n\n"
        "def split_evenly(total, parts):\n"
        "    if parts <= 0:\n"
        "        raise ValueError('parts must be positive')\n"
        "    share = total // parts\n"
        "    remainder = total - share * parts\n"
        "    result = []\n"
        "    for index in range(parts):\n"
        "        extra = 1 if index < remainder else 0\n"
        "        result.append(share + extra)\n"
        "    return result\n"),
    "shop/cart.py": (
        "from .money import to_cents\n\n\n"
        "class Cart:\n"
        "    def __init__(self, owner=None):\n"
        "        self.items = []\n"
        "        self.owner = owner\n\n"
        "    def add(self, price, quantity=1):\n"
        "        if quantity < 1:\n"
        "            raise ValueError('quantity must be at least 1')\n"
        "        cents = to_cents(price)\n"
        "        self.items.append(cents * quantity)\n\n"
        "    def total(self):\n"
        "        subtotal = sum(self.items)\n"
        "        if subtotal > 10000 and self.owner is not None:\n"
        "            subtotal = subtotal - subtotal // 20\n"
        "        return subtotal\n\n"
        "    def is_empty(self):\n"
        "        return len(self.items) == 0\n"),
    "shop/checkout.py": (
        "from shop.cart import Cart\n\n\n"
        "def checkout(cart: Cart, budget=None):\n"
        "    if cart.is_empty():\n"
        "        raise ValueError('empty cart')\n"
        "    amount = cart.total()\n"
        "    if budget is not None and amount > budget:\n"
        "        return None\n"
        "    return amount\n"),
    "shop/api.py": (
        "from shop.checkout import checkout\n\n\n"
        "def handle(cart, budget=None):\n"
        "    charged = checkout(cart, budget)\n"
        "    return {'charged': charged, 'ok': charged is not None}\n"),
    "tests/test_cart.py": (
        "from shop.cart import Cart\n\n\n"
        "def test_total():\n"
        "    c = Cart()\n"
        "    c.add(1.5)\n"
        "    assert c.total() == 150\n"),
    "web/lib/fmt.ts": (
        "export function fmt(n: number, digits: number) {\n"
        "  if (digits < 0) {\n"
        "    throw new Error('digits must be >= 0');\n"
        "  }\n"
        "  const fixed = n.toFixed(digits);\n"
        "  return fixed === '-0.00' ? '0.00' : fixed;\n"
        "}\n\n"
        "export function isPositive(value: number) {\n"
        "  return value > 0 && Number.isFinite(value);\n"
        "}\n"),
    "web/app.ts": (
        "import { fmt, isPositive } from './lib/fmt';\n\n"
        "export function render(x: number) {\n"
        "  if (!isPositive(x)) {\n"
        "    return '';\n"
        "  }\n"
        "  return fmt(x, 2);\n"
        "}\n"),
}


def write_repo(root: Path, files: dict[str, str] = SHOP_FILES) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def index_repo(client, path: Path, wait_until, name: str = "shop") -> str:
    r = client.post("/api/repos", json={"local_path": str(path), "name": name})
    assert r.status_code == 201, r.text
    repo_id = r.json()["id"]
    run_id = client.post(f"/api/repos/{repo_id}/runs", json={"kind": "full"}).json()["id"]
    wait_until(lambda: client.get(f"/api/runs/{run_id}").json()["status"]
               in ("completed", "failed"), timeout=60)
    return repo_id


def workflow_at_diff_gate(client, repo_id: str, wait_until,
                          goal: str = "tidy shop/money.py") -> str:
    """Drive a mock-LLM coding workflow to its diff gate; return its id."""
    wf = client.post("/api/workflows", json={"repo_id": repo_id, "goal": goal}).json()
    wait_until(lambda: client.get(f"/api/workflows/{wf['id']}").json()["state"]
               == "AWAITING_PLAN_APPROVAL", timeout=60)
    client.post(f"/api/workflows/{wf['id']}/approve-plan", json={"note": "ok"})
    state = wait_until(lambda: (s := client.get(f"/api/workflows/{wf['id']}").json()["state"])
                       in ("AWAITING_DIFF_APPROVAL", "FAILED") and s, timeout=90)
    assert state == "AWAITING_DIFF_APPROVAL", state
    return wf["id"]


@pytest.fixture
def shop_repo(tmp_path: Path) -> Path:
    return write_repo(tmp_path / "shop-repo")


@pytest.fixture
def shop(client, shop_repo, wait_until) -> str:
    return index_repo(client, shop_repo, wait_until)
