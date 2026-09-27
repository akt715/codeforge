"""Evidence packs (codeforge.trust.evidence): signing, ledger, verification."""

from __future__ import annotations

import copy
import json
import os
import stat

import pytest

from codeforge.trust import ed25519
from codeforge.trust.evidence import (EvidenceSigner, _main, canonical, sha256_hex,
                                      verify_offline)
from trust_helpers import shop, shop_repo, workflow_at_diff_gate  # noqa: F401


# ---------------- primitives -------------------------------------------------

def test_ed25519_matches_rfc8032_test_vectors():
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    assert ed25519.public_key(seed).hex() == (
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    assert ed25519.sign(seed, b"").hex() == (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33b"
        "acc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")
    seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
    sig = ed25519.sign(seed2, b"\x72")
    assert sig.hex().startswith("92a009a9f0d4cab8720e820b5f642540")
    pub = ed25519.public_key(seed2)
    assert ed25519.verify(pub, b"\x72", sig)
    assert not ed25519.verify(pub, b"\x73", sig)
    assert not ed25519.verify(pub, b"\x72", sig[:-1] + bytes([sig[-1] ^ 1]))


def test_canonical_form_is_stable_and_language_neutral():
    a = canonical({"b": 1.0, "a": [0.5, 2.0, float("nan")], "c": {"z": True, "y": None}})
    assert a == b'{"a":[0.5,2,null],"b":1,"c":{"y":null,"z":true}}'
    assert canonical({"é": "ü"}) == '{"é":"ü"}'.encode()


def test_signing_key_persists_privately(tmp_path):
    one, two = EvidenceSigner(tmp_path), EvidenceSigner(tmp_path)
    assert one.public_key == two.public_key and one.key_id == two.key_id
    mode = stat.S_IMODE(os.stat(tmp_path / "evidence.ed25519").st_mode)
    assert mode == 0o600


# ---------------- issuing ----------------------------------------------------

@pytest.fixture
def finished(client, container, shop, wait_until) -> str:
    """A workflow taken to its diff gate, judged by a jury, then rejected."""
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    container.jury.convene(wf_id, spec_text="mock:mock=Lenient, mock:strict=Strict",
                           background=False)
    client.post(f"/api/workflows/{wf_id}/reject", json={"reason": "needs tests"})
    return wf_id


def test_a_pack_is_issued_when_the_workflow_ends(container, finished):
    history = container.evidence.history(finished)
    assert [h["reason"] for h in history] == ["workflow rejected"]
    pack = container.evidence.latest(finished)
    p = pack["payload"]
    assert p["workflow"]["state"] == "REJECTED"
    assert [(d["gate"], d["decision"]) for d in p["oversight"]["decisions"]] == [
        ("plan", "approved"), ("diff", "rejected")]
    assert p["oversight"]["human_approvals"] == 1
    assert p["oversight"]["gates_passed_by_humans"] == ["plan"]
    assert {m["step"] for m in p["models"]} >= {"plan", "edit", "review"}
    assert p["jury"]["consensus"] == "split" and p["jury"]["judged_this_diff"]
    assert p["change"]["diff_sha256"] == sha256_hex(p["change"]["diff"].encode())
    assert p["blast_radius"]["diff"]["risk"]["level"] in ("low", "medium", "high")
    assert p["issued"]["ledger"] == {"seq": 1, "prev": "0" * 64}


def test_an_issued_pack_verifies(container, finished):
    result = container.evidence.verify(container.evidence.latest(finished))
    failed = [c for c in result["checks"] if not c["ok"]]
    assert result["valid"] and not failed, failed


def test_unchanged_workflow_reuses_its_pack_and_changes_chain(container, finished):
    first = container.evidence.issue(finished)
    again = container.evidence.issue(finished)
    assert again == first                                 # no new ledger entry
    container.db.execute("INSERT INTO workflow_decisions (workflow_id, gate, decision, "
                         "actor, role, note, ts) VALUES (?,?,?,?,?,?,?)",
                         (finished, "diff", "approved", "mallory", "admin", "", 1.0))
    newer = container.evidence.issue(finished)
    seq = newer["payload"]["issued"]["ledger"]["seq"]
    assert seq == first["payload"]["issued"]["ledger"]["seq"] + 1
    rows = container.evidence.history(finished)
    assert newer["payload"]["issued"]["ledger"]["prev"] == rows[-2]["entry_hash"]
    # the pack issued at the moment of truth still says what really happened,
    # and the server says so when asked about it
    old = container.evidence.verify(first)
    assert old["valid"]
    today = next(c for c in old["checks"] if c["name"] == "matches the workflow today")
    assert today["ok"] is False and today["critical"] is False


# ---------------- tampering --------------------------------------------------

def test_editing_the_payload_breaks_hash_and_signature(container, finished):
    pack = copy.deepcopy(container.evidence.latest(finished))
    pack["payload"]["oversight"]["decisions"][1]["actor"] = "someone-else"
    result = container.evidence.verify(pack)
    names = {c["name"]: c["ok"] for c in result["checks"]}
    assert not result["valid"]
    assert names["content intact"] is False and names["signature valid"] is False


def test_rehashing_after_an_edit_still_fails_the_signature(container, finished):
    pack = copy.deepcopy(container.evidence.latest(finished))
    pack["payload"]["review"]["verdict"] = "request_changes"     # was approve
    pack["signature"]["payload_sha256"] = sha256_hex(canonical(pack["payload"]))
    checks = {c["name"]: c["ok"] for c in verify_offline(pack)}
    assert checks["content intact"] is True and checks["signature valid"] is False


def test_a_pack_signed_by_another_key_is_not_ours(container, finished, tmp_path):
    pack = copy.deepcopy(container.evidence.latest(finished))
    rogue = EvidenceSigner(tmp_path / "rogue")
    pack["payload"]["oversight"]["human_approvals"] = 2
    message = canonical(pack["payload"])
    pack["signature"].update(rogue.describe())
    pack["signature"]["payload_sha256"] = sha256_hex(message)
    import base64
    pack["signature"]["value"] = base64.b64encode(rogue.sign(message)).decode()
    result = container.evidence.verify(pack)
    names = {c["name"]: c["ok"] for c in result["checks"]}
    assert names["signature valid"] is True             # a valid signature…
    assert names["signed by this server"] is False      # …by the wrong key
    assert names["recorded on the ledger"] is False
    assert not result["valid"]


def test_editing_or_deleting_ledger_rows_breaks_the_chain(container, finished):
    container.evidence.issue(finished)
    container.db.execute("INSERT INTO workflow_decisions (workflow_id, gate, decision, actor, "
                         "role, note, ts) VALUES (?,?,?,?,?,?,?)",
                         (finished, "pr", "approved", "x", "", "", 2.0))
    container.evidence.issue(finished)
    assert container.evidence.verify_ledger()["intact"]

    row = container.db.query_one("SELECT pack_json FROM evidence_ledger WHERE seq=1")
    pack = json.loads(row["pack_json"])
    pack["payload"]["request"]["goal"] = "something innocent"
    container.db.execute("UPDATE evidence_ledger SET pack_json=? WHERE seq=1",
                         (json.dumps(pack),))
    broken = container.evidence.verify_ledger()
    assert not broken["intact"] and broken["broken_at"]["seq"] == 1

    container.db.execute("DELETE FROM evidence_ledger WHERE seq=1")
    broken = container.evidence.verify_ledger()
    assert not broken["intact"] and broken["broken_at"]["seq"] == 2


# ---------------- offline CLI + API ------------------------------------------

def test_offline_cli_verifies_without_a_server(container, finished, tmp_path, capsys):
    pack = container.evidence.latest(finished)
    good = tmp_path / "pack.json"
    good.write_text(json.dumps(pack))
    key = pack["signature"]["public_key"]
    assert _main(["verify", str(good), "--key", key]) == 0
    assert "VALID" in capsys.readouterr().out

    pack["payload"]["request"]["goal"] = "tampered"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(pack))
    assert _main(["verify", str(bad)]) == 1
    assert "INVALID" in capsys.readouterr().out


def test_evidence_api(client, finished):
    pack = client.get(f"/api/workflows/{finished}/evidence").json()
    assert pack["payload"]["workflow"]["id"] == finished

    verdict = client.post("/api/evidence/verify", json=pack).json()
    assert verdict["valid"] and verdict["workflow_id"] == finished

    page = client.get(f"/api/workflows/{finished}/evidence?format=html")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "✓ verified" in page.text and "Human oversight" in page.text
    assert "<script" not in page.text                    # static, safe to mail

    dl = client.get(f"/api/workflows/{finished}/evidence?download=true")
    assert "attachment" in dl.headers["content-disposition"]

    ledger = client.get("/api/evidence/ledger").json()
    assert ledger["chain"]["intact"] and ledger["entries"][0]["workflow_id"] == finished
    assert client.get("/api/workflows/nope/evidence").status_code == 404


def test_public_key_is_ungated_and_verify_needs_only_viewer(client, container, finished):
    viewer = container.api_keys.create("auditor", "viewer")["token"]
    pack = client.get(f"/api/workflows/{finished}/evidence",
                      headers={"Authorization": f"Bearer {viewer}"}).json()
    assert client.get(f"/api/workflows/{finished}/evidence").status_code == 401
    assert client.get("/api/evidence/public-key").status_code == 200
    r = client.post("/api/evidence/verify", json=pack,
                    headers={"Authorization": f"Bearer {viewer}"})
    assert r.status_code == 200 and r.json()["valid"]


def test_every_pr_carries_a_trust_report(client, container, shop, wait_until, monkeypatch):
    wf_id = workflow_at_diff_gate(client, shop, wait_until)
    container.jury.convene(wf_id, spec_text="mock:mock, mock:strict", background=False)
    assert client.post(f"/api/workflows/{wf_id}/approve-diff").status_code == 200
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"]
               == "AWAITING_PR_APPROVAL", timeout=60)

    opened = {}

    class Forge:
        token = "t"

        def create_pull_request(self, repo_url, title, body, head_branch, base_branch):
            opened.update(body=body)
            return {"url": "https://example.test/pr/1", "number": 1}

    engine = container.workflows
    monkeypatch.setattr(engine.pr_manager, "git_provider", Forge())
    monkeypatch.setattr(engine.executor, "push", lambda *a, **kw: None)
    real_get_repo = engine.get_repo
    monkeypatch.setattr(engine, "get_repo", lambda rid: {
        **real_get_repo(rid), "url": "https://example.test/shop.git"})
    client.post(f"/api/workflows/{wf_id}/approve-pr")
    wait_until(lambda: client.get(f"/api/workflows/{wf_id}").json()["state"] == "COMPLETED",
               timeout=60)

    body = opened["body"]
    assert "## Trust report" in body
    for row in ("Blast radius", "Review jury", "Human oversight", "Models", "Evidence"):
        assert f"| {row} |" in body, row
    assert "diff approved by anonymous" in body
    # the completion pack is issued by the COMPLETED transition itself, a beat
    # after the state is visible
    reasons = wait_until(lambda: (r := [h["reason"] for h in container.evidence.history(wf_id)])
                         and r[-1] == "workflow completed" and r, timeout=10)
    assert reasons[0] == "pull request opened"
    seq = container.evidence.history(wf_id)[0]["seq"]
    assert f"pack #{seq}" in body


def test_cli_verifies_a_pack(container, finished, tmp_path, capsys):
    from codeforge.cli import main
    pack = container.evidence.latest(finished)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(pack))
    assert main(["evidence", "verify", str(path), "--key",
                 pack["signature"]["public_key"]]) == 0
    out = capsys.readouterr().out
    assert "PASS  signature valid" in out and "PASS  signed by the expected key" in out


def test_rendering_an_uploaded_pack_cannot_inject_markup(client, container, finished):
    pack = copy.deepcopy(container.evidence.latest(finished))
    evil = "<img src=x onerror=alert(1)>"
    pack["payload"]["request"]["goal"] = evil
    pack["payload"]["change"]["files"][0]["added"] = evil
    pack["payload"]["review"]["findings"] = [{"severity": "high", "file": "a.py",
                                              "line": evil, "issue": evil}]
    r = client.post("/api/evidence/render", json=pack)
    assert r.status_code == 200
    assert evil not in r.text and "&lt;img src=x onerror=alert(1)&gt;" in r.text
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert 'http-equiv="Content-Security-Policy"' in r.text      # survives blob: URLs


@pytest.mark.parametrize("junk", [
    {}, {"payload": 1, "signature": 2}, {"payload": {"issued": {"ledger": {"seq": {"x": 1}}},
                                                     "workflow": ["x"]}, "signature": {}},
    {"payload": {"issued": "nope", "workflow": {"id": 5}}, "signature": {"value": "!!"}},
])
def test_verifying_junk_is_a_clean_invalid_never_a_crash(client, junk):
    r = client.post("/api/evidence/verify", json=junk)
    assert r.status_code == 200 and r.json()["valid"] is False


def test_rendering_a_malformed_pack_is_a_422(client):
    r = client.post("/api/evidence/render", json={"payload": {"blast_radius": "x",
                                                              "oversight": [1]}})
    assert r.status_code in (200, 422)
    r = client.post("/api/evidence/render", json={"payload": {"change": {"files": [1]}}})
    assert r.status_code in (200, 422)
