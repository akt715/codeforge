"""Phase-5 security & governance: API keys with ordered roles, role-gated
routes, the audit trail, and org policies that disable connectors and flow
node types platform-wide."""

from __future__ import annotations

import pytest


def _n(nid, ntype, **config):
    return {"id": nid, "type": ntype, "label": nid, "x": 0, "y": 0, "config": config}


def _e(source, target, when=""):
    return {"source": source, "target": target, "when": when}


def _bearer(token):
    return {"Authorization": f"Bearer {token}"}


# ---------------- api keys -------------------------------------------------------

def test_key_lifecycle_and_hashing(container):
    created = container.api_keys.create("ci-bot", "operator")
    assert created["token"].startswith("cfk_") and created["prefix"] == created["token"][:9]

    listed = container.api_keys.list()
    assert len(listed) == 1 and "token" not in listed[0]
    assert listed[0]["id"] != created["token"]          # only the hash is stored

    resolved = container.api_keys.resolve(created["token"])
    assert (resolved["name"], resolved["role"]) == ("ci-bot", "operator")
    assert container.api_keys.resolve("cfk_wrong") is None

    assert container.api_keys.revoke(created["key_id"]) is True
    assert container.api_keys.resolve(created["token"]) is None

    with pytest.raises(ValueError, match="unknown role"):
        container.api_keys.create("x", "superuser")


def test_open_dev_mode_until_first_credential(client):
    # no auth_token, no keys: everything is allowed
    assert client.get("/api/settings").status_code == 200
    assert client.get("/api/keys").status_code == 200


def test_roles_gate_routes(client):
    admin = client.post("/api/keys", json={"name": "boss", "role": "admin"}).json()
    viewer = client.post("/api/keys", json={"name": "ro", "role": "viewer"},
                         headers=_bearer(admin["token"])).json()
    operator = client.post("/api/keys", json={"name": "dev", "role": "operator"},
                           headers=_bearer(admin["token"])).json()

    # enforcement is on now: anonymous is rejected (health stays public)
    assert client.get("/api/repos").status_code == 401
    assert client.get("/api/health").status_code == 200

    # viewer: reads yes, mutations and admin surfaces no
    assert client.get("/api/repos", headers=_bearer(viewer["token"])).status_code == 200
    assert client.post("/api/flows", json={"name": "x", "nodes": [], "edges": []},
                       headers=_bearer(viewer["token"])).status_code == 403
    assert client.get("/api/audit", headers=_bearer(viewer["token"])).status_code == 403

    # operator: mutations yes, admin surfaces no
    ok = client.post("/api/flows", json={
        "name": "op flow", "nodes": [_n("s", "start"), _n("e", "end")],
        "edges": [_e("s", "e")]}, headers=_bearer(operator["token"]))
    assert ok.status_code == 201
    assert client.get("/api/settings",
                      headers=_bearer(operator["token"])).status_code == 403
    assert client.put("/api/policies", json={},
                      headers=_bearer(operator["token"])).status_code == 403

    # admin: everything
    assert client.get("/api/settings", headers=_bearer(admin["token"])).status_code == 200
    assert client.delete(f"/api/keys/{viewer['key_id']}",
                         headers=_bearer(admin["token"])).status_code == 200


def test_legacy_auth_token_is_admin(settings):
    from fastapi.testclient import TestClient
    from codeforge.api.app import create_app
    from codeforge.container import Container
    c = Container(settings.model_copy(update={"auth_token": "legacy-secret"}))
    client = TestClient(create_app(c))

    assert client.get("/api/repos").status_code == 401
    assert client.get("/api/settings",
                      headers=_bearer("legacy-secret")).status_code == 200


# ---------------- audit ----------------------------------------------------------

def test_mutations_land_in_the_audit_trail(client, container):
    client.post("/api/flows", json={
        "name": "audited", "nodes": [_n("s", "start"), _n("e", "end")],
        "edges": [_e("s", "e")]})
    entries = client.get("/api/audit").json()
    assert any(e["action"] == "POST /api/flows" and e["actor"] == "anonymous"
               and e["status"] == "201" for e in entries)

    # reads are not recorded
    client.get("/api/flows")
    assert not any(e["action"].startswith("GET /api/flows")
                   for e in client.get("/api/audit").json())


def test_approval_links_are_audited(client, container, wait_until):
    flow = client.post("/api/flows", json={
        "name": "gated", "nodes": [
            _n("s", "start"), _n("gate", "approval"), _n("e", "end")],
        "edges": [_e("s", "gate"), _e("gate", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    paused = wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run['id']}").json())
        ["status"] == "waiting_approval" and r)

    token = container.approval_tokens.sign(run["id"], paused["waiting"]["node_id"])
    client.get(f"/api/approvals/{token}", params={"action": "approve"})
    assert any(e["actor"] == "approval-link"
               and e["action"] == f"approve flow-run {run['id']}"
               for e in client.get("/api/audit").json())


# ---------------- org policies ----------------------------------------------------

def test_disabled_node_type_fails_the_run(client, container, wait_until):
    client.put("/api/policies", json={"disabled_node_types": ["webhook"]})
    flow = client.post("/api/flows", json={
        "name": "poked", "nodes": [
            _n("s", "start"), _n("w", "webhook", url="http://x/y"), _n("e", "end")],
        "edges": [_e("s", "w"), _e("w", "e")]}).json()
    run = client.post(f"/api/flows/{flow['id']}/run", json={"inputs": {}}).json()
    done = wait_until(
        lambda: (r := client.get(f"/api/flow-runs/{run['id']}").json())
        ["status"] == "failed" and r)
    assert "disabled by org policy" in done["error"]


def test_policy_validates_node_types(client):
    assert client.put("/api/policies",
                      json={"disabled_node_types": ["nope"]}).status_code == 422


def test_disabled_connector_disappears_from_services_and_catalog(client, container):
    class FakeNotifier:
        name = "slack"
        sent: list = []

        def notify(self, title, message, url=""):
            self.sent.append(title)
            return True

    container.notifiers = [FakeNotifier()]
    client.put("/api/policies", json={"disabled_connectors": ["slack", "jira"]})

    catalog = {m["id"]: m for m in client.get("/api/connectors").json()}
    assert catalog["slack"]["disabled"] is True and catalog["slack"]["active"] is False
    assert catalog["github"]["disabled"] is False

    assert container._active_notifiers() == []      # filtered out live
    assert container.flow_runs.services.get_tracker() is None

    # re-enabling restores it without a rebuild
    client.put("/api/policies", json={"disabled_connectors": []})
    assert [n.name for n in container._active_notifiers()] == ["slack"]
