"""Google Cloud connector: auth-mode resolution (service account vs gcloud
session), token minting + caching, read-only inventory calls, manifest
detection, and the chat tools gated on the provider."""

from __future__ import annotations

import json
import time

import pytest

from codeforge.config import Settings
from codeforge.integrations import gcp as gcp_mod
from codeforge.integrations.gcp import GCPProvider, create_gcp_provider, gcp_detected

SA_KEY = {
    "type": "service_account",
    "project_id": "acme-prod",
    "private_key": "-----BEGIN PRIVATE KEY-----\nfake\n-----END PRIVATE KEY-----\n",
    "client_email": "codeforge@acme-prod.iam.gserviceaccount.com",
}


def _settings(tmp_path, **kw) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path / "data", **kw)


class _FakeProc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


class _FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


# ---------------- auth-mode resolution ----------------

def test_auth_mode_auto_prefers_service_account_when_key_set(tmp_path):
    p = GCPProvider(_settings(tmp_path,
                              gcp_service_account_json=json.dumps(SA_KEY)))
    assert p.auth_mode == "service_account"


def test_auth_mode_auto_falls_back_to_gcloud(tmp_path):
    assert GCPProvider(_settings(tmp_path)).auth_mode == "gcloud"


def test_auth_mode_explicit_setting_wins(tmp_path):
    p = GCPProvider(_settings(tmp_path, gcp_auth_mode="gcloud",
                              gcp_service_account_json=json.dumps(SA_KEY)))
    assert p.auth_mode == "gcloud"


# ---------------- service-account key handling ----------------

def test_service_account_info_accepts_raw_json_and_key_file(tmp_path):
    raw = GCPProvider(_settings(tmp_path,
                                gcp_service_account_json=json.dumps(SA_KEY)))
    assert raw._service_account_info()["project_id"] == "acme-prod"

    key_file = tmp_path / "key.json"
    key_file.write_text(json.dumps(SA_KEY))
    from_file = GCPProvider(_settings(tmp_path,
                                      gcp_service_account_json=str(key_file)))
    assert from_file._service_account_info()["client_email"] == SA_KEY["client_email"]


def test_service_account_info_rejects_invalid_material(tmp_path):
    with pytest.raises(RuntimeError, match="not valid JSON"):
        GCPProvider(_settings(
            tmp_path, gcp_service_account_json="{broken")).\
            _service_account_info()
    with pytest.raises(RuntimeError, match="not a service account key"):
        GCPProvider(_settings(
            tmp_path, gcp_service_account_json='{"type": "authorized_user"}')).\
            _service_account_info()
    with pytest.raises(RuntimeError, match="neither JSON nor a readable"):
        GCPProvider(_settings(
            tmp_path,
            gcp_service_account_json=str(tmp_path / "missing.json"))).\
            _service_account_info()


def test_project_id_prefers_explicit_then_key(tmp_path):
    explicit = GCPProvider(_settings(
        tmp_path, gcp_project_id="override",
        gcp_service_account_json=json.dumps(SA_KEY)))
    assert explicit.project_id == "override"
    from_key = GCPProvider(_settings(
        tmp_path, gcp_service_account_json=json.dumps(SA_KEY)))
    assert from_key.project_id == "acme-prod"


# ---------------- gcloud session tokens ----------------

def test_gcloud_token_minted_from_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "/usr/bin/gcloud")
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return _FakeProc(stdout="ya29.fake-token\n")

    monkeypatch.setattr(gcp_mod.subprocess, "run", fake_run)
    p = GCPProvider(_settings(tmp_path, gcp_auth_mode="gcloud"))
    assert p.access_token() == "ya29.fake-token"
    assert calls[0][1:] == ["auth", "print-access-token"]


def test_gcloud_token_failure_points_at_login(tmp_path, monkeypatch):
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "/usr/bin/gcloud")
    monkeypatch.setattr(
        gcp_mod.subprocess, "run",
        lambda *a, **kw: _FakeProc(stderr="Reauthentication required.",
                                   returncode=1))
    with pytest.raises(RuntimeError, match="gcloud auth login"):
        GCPProvider(_settings(tmp_path, gcp_auth_mode="gcloud")).access_token()


def test_gcloud_missing_binary_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "")
    with pytest.raises(RuntimeError, match="gcloud CLI not found"):
        GCPProvider(_settings(tmp_path, gcp_auth_mode="gcloud")).access_token()


def test_token_cached_until_expiry_and_reminted_on_mode_switch(tmp_path, monkeypatch):
    settings = _settings(tmp_path, gcp_auth_mode="gcloud")
    p = GCPProvider(settings)
    mints = []

    def fake_mint():
        mints.append(1)
        return f"tok-{len(mints)}", time.time() + 3600

    monkeypatch.setattr(p, "_mint_gcloud_token", fake_mint)
    assert p.access_token() == "tok-1"
    assert p.access_token() == "tok-1"          # cached
    assert len(mints) == 1

    p._token_exp = time.time() + 10             # inside the refresh margin
    assert p.access_token() == "tok-2"          # expired → re-minted

    # switching auth mode invalidates the cache even with time left
    p.settings = p.settings.model_copy(update={
        "gcp_auth_mode": "service_account",
        "gcp_service_account_json": json.dumps(SA_KEY)})
    monkeypatch.setattr(p, "_mint_service_account_token",
                        lambda: ("sa-tok", time.time() + 3600))
    assert p.access_token() == "sa-tok"


# ---------------- read-only inventory ----------------

def test_list_projects_buckets_and_run_services(tmp_path, monkeypatch):
    p = GCPProvider(_settings(tmp_path, gcp_project_id="acme-prod"))
    monkeypatch.setattr(p, "access_token", lambda: "tok")
    urls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        urls.append(url)
        if "cloudresourcemanager" in url:
            return _FakeResponse({"projects": [
                {"projectId": "acme-prod", "name": "Acme prod",
                 "lifecycleState": "ACTIVE"}]})
        if "storage.googleapis.com" in url:
            return _FakeResponse({"items": [
                {"name": "acme-artifacts", "location": "EU",
                 "storageClass": "STANDARD", "timeCreated": "2026-01-01"}]})
        return _FakeResponse({"services": [
            {"name": "projects/acme-prod/locations/europe-west1/services/api",
             "uri": "https://api-xyz.run.app", "updateTime": "2026-07-01"}]})

    monkeypatch.setattr(gcp_mod.httpx, "get", fake_get)

    projects = p.list_projects()
    assert projects[0]["project_id"] == "acme-prod"
    assert "console.cloud.google.com" in projects[0]["url"]

    buckets = p.list_buckets()
    assert buckets[0]["name"] == "acme-artifacts"

    services = p.list_run_services()
    assert services[0] == {
        "name": "api", "region": "europe-west1",
        "uri": "https://api-xyz.run.app", "last_deployed": "2026-07-01",
        "url": ("https://console.cloud.google.com/run/detail/europe-west1/api"
                "?project=acme-prod")}
    assert "locations/-/services" in urls[-1]


def test_project_required_for_scoped_calls(tmp_path, monkeypatch):
    p = GCPProvider(_settings(tmp_path, gcp_auth_mode="gcloud"))
    monkeypatch.setattr(p, "access_token", lambda: "tok")
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "")
    with pytest.raises(RuntimeError, match="no GCP project resolved"):
        p.list_buckets()


# ---------------- new inventory methods ----------------

def _provider(tmp_path, **kw):
    p = GCPProvider(_settings(tmp_path, gcp_project_id="acme-prod", **kw))
    p.access_token = lambda: "tok"
    return p


def test_compute_instances_aggregated_flattening_and_ip_extraction(tmp_path, monkeypatch):
    p = _provider(tmp_path)

    def fake_get(url, headers=None, params=None, timeout=None):
        return _FakeResponse({"items": {
            "zones/us-central1-a": {"instances": [
                {"name": "vm-1", "zone": "https://.../zones/us-central1-a",
                 "machineType": "https://.../machineTypes/e2-medium",
                 "status": "RUNNING",
                 "networkInterfaces": [{"networkIP": "10.0.0.2",
                                        "accessConfigs": [{"natIP": "34.1.2.3"}]}]},
            ]},
            "zones/us-central1-b": {"warning": {"code": "NO_RESULTS_ON_PAGE"}},
            "zones/europe-west1-b": {"instances": [
                {"name": "vm-2", "zone": "https://.../zones/europe-west1-b",
                 "machineType": "https://.../machineTypes/e2-small",
                 "status": "TERMINATED",
                 "networkInterfaces": [{"networkIP": "10.0.0.3"}]},
            ]},
        }})

    monkeypatch.setattr(gcp_mod.httpx, "get", fake_get)
    out = p.list_compute_instances()
    assert len(out) == 2
    vm1 = next(i for i in out if i["name"] == "vm-1")
    assert vm1["zone"] == "us-central1-a"
    assert vm1["machine_type"] == "e2-medium"
    assert vm1["internal_ip"] == "10.0.0.2" and vm1["external_ip"] == "34.1.2.3"
    vm2 = next(i for i in out if i["name"] == "vm-2")
    assert vm2["external_ip"] == ""  # no accessConfigs → no external IP
    assert vm2["status"] == "TERMINATED"


def test_functions_pubsub_secrets_name_shortforming(tmp_path, monkeypatch):
    p = _provider(tmp_path)
    urls = []

    def fake_get(url, headers=None, params=None, timeout=None):
        urls.append(url)
        if "cloudfunctions" in url:
            return _FakeResponse({"functions": [
                {"name": "projects/acme-prod/locations/us-east1/functions/hello",
                 "state": "ACTIVE", "buildConfig": {"runtime": "python312"},
                 "eventTrigger": {"eventType": "google.pubsub.topic.publish"}}]})
        if "pubsub" in url:
            return _FakeResponse({"topics": [
                {"name": "projects/acme-prod/topics/orders"}]})
        return _FakeResponse({"secrets": [
            {"name": "projects/acme-prod/secrets/db-password",
             "createTime": "2026-01-01T00:00:00Z", "labels": {"env": "prod"}}]})

    monkeypatch.setattr(gcp_mod.httpx, "get", fake_get)

    fns = p.list_functions()
    assert fns[0]["name"] == "hello" and fns[0]["region"] == "us-east1"
    assert fns[0]["trigger"] == "google.pubsub.topic.publish"

    topics = p.list_pubsub_topics()
    assert topics[0]["name"] == "orders"

    secrets = p.list_secrets()
    assert secrets[0]["name"] == "db-password"
    # metadata only — no payload-ish keys anywhere in the output
    payload_keys = {"payload", "data", "value", "secretData", "versions"}
    for s in secrets:
        assert not (set(s.keys()) & payload_keys)


def test_read_logs_composes_filter_and_falls_back_payloads(tmp_path, monkeypatch):
    p = _provider(tmp_path)
    bodies = []

    def fake_post(url, headers=None, json=None, timeout=None):
        bodies.append(json)
        return _FakeResponse({"entries": [
            {"timestamp": "t1", "severity": "ERROR",
             "resource": {"type": "gce_instance"}, "textPayload": "boom"},
            {"timestamp": "t2", "severity": "ERROR",
             "resource": {"type": "gce_instance"},
             "jsonPayload": {"message": "from json"}},
            {"timestamp": "t3", "severity": "ERROR",
             "resource": {"type": "gce_instance"},
             "jsonPayload": {"foo": "bar"}},
        ]})

    monkeypatch.setattr(gcp_mod.httpx, "post", fake_post)
    out = p.read_logs(filter="resource.type=gce_instance", severity="error", hours=2, limit=10)
    assert out[0]["text"] == "boom"
    assert out[1]["text"] == "from json"
    assert "foo" in out[2]["text"]  # str(jsonPayload) fallback

    body = bodies[0]
    assert body["resourceNames"] == ["projects/acme-prod"]
    assert "SEVERITY" not in body["filter"]
    assert "severity>=ERROR" in body["filter"]
    assert "resource.type=gce_instance" in body["filter"]
    assert 'timestamp >= "' in body["filter"]
    assert body["pageSize"] == 10


def test_write_methods_never_called_by_read_dispatch(tmp_path, monkeypatch):
    """run_build_trigger / set_instance_power exist on the provider but are
    reached only via the staged-write chat path, never a read tool — this
    just exercises them directly to lock in their return shape."""
    p = _provider(tmp_path)

    def fake_post(url, headers=None, json=None, timeout=None):
        if "triggers/" in url and url.endswith(":run"):
            return _FakeResponse({"metadata": {"build": {
                "id": "b-1", "logUrl": "https://cloud.google.com/build/b-1"}}})
        return _FakeResponse({"name": "operation-1", "status": "RUNNING"})

    monkeypatch.setattr(gcp_mod.httpx, "post", fake_post)
    result = p.run_build_trigger("t1", branch="main")
    assert result == {"build_id": "b-1", "url": "https://cloud.google.com/build/b-1"}

    result2 = p.set_instance_power("vm-1", "us-central1-a", True)
    assert result2 == {"operation": "operation-1", "status": "RUNNING"}


# ---------------- detection + factory + catalog ----------------

def test_detection_paths(tmp_path, monkeypatch):
    sa = _settings(tmp_path, gcp_service_account_json=json.dumps(SA_KEY))
    assert gcp_detected(sa) is True
    assert isinstance(create_gcp_provider(sa), GCPProvider)

    bare = _settings(tmp_path)
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "")
    assert gcp_detected(bare) is False
    assert create_gcp_provider(bare) is None

    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "/usr/bin/gcloud")
    monkeypatch.setattr(gcp_mod, "_gcloud_session_exists", lambda: True)
    assert gcp_detected(bare) is True


def test_catalog_lists_gcp_with_secret_key_field(tmp_path, monkeypatch):
    from codeforge.integrations.manifest import describe_connectors
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "")
    catalog = describe_connectors(
        _settings(tmp_path, gcp_service_account_json=json.dumps(SA_KEY)))
    entry = next(c for c in catalog if c["id"] == "gcp")
    assert entry["kind"] == "cloud" and entry["configured"] is True
    key_field = next(f for f in entry["config"]
                     if f["setting"] == "gcp_service_account_json")
    assert key_field["secret"] is True and key_field["set"] is True


# ---------------- chat tools ----------------

class _FakeGCP:
    name = "gcp"

    def __init__(self):
        self.calls = []

    def list_projects(self, limit=30):
        return [{"project_id": "acme-prod"}]

    def list_buckets(self, project="", limit=50):
        self.calls.append(("list_buckets", project, limit))
        return [{"name": "acme-artifacts", "project": project}]

    def list_bucket_objects(self, bucket, prefix="", limit=50):
        self.calls.append(("list_bucket_objects", bucket, prefix, limit))
        return [{"name": "obj.txt", "bucket": bucket}]

    def list_run_services(self, project="", region="-", limit=50):
        self.calls.append(("list_run_services", project, region, limit))
        return [{"name": "api", "region": region}]

    def list_compute_instances(self, project="", limit=50):
        self.calls.append(("list_compute_instances", project, limit))
        return [{"name": "vm-1"}]

    def list_gke_clusters(self, project=""):
        self.calls.append(("list_gke_clusters", project))
        return [{"name": "cluster-1"}]

    def list_functions(self, project="", limit=50):
        self.calls.append(("list_functions", project, limit))
        return [{"name": "fn-1"}]

    def list_sql_instances(self, project=""):
        self.calls.append(("list_sql_instances", project))
        return [{"name": "sql-1"}]

    def list_pubsub_topics(self, project="", limit=50):
        self.calls.append(("list_pubsub_topics", project, limit))
        return [{"name": "topic-1"}]

    def list_secrets(self, project="", limit=50):
        self.calls.append(("list_secrets", project, limit))
        return [{"name": "secret-1"}]

    def list_service_accounts(self, project=""):
        self.calls.append(("list_service_accounts", project))
        return [{"email": "sa@acme-prod.iam.gserviceaccount.com"}]

    def list_builds(self, project="", limit=20):
        self.calls.append(("list_builds", project, limit))
        return [{"id": "b1"}]

    def list_build_triggers(self, project=""):
        self.calls.append(("list_build_triggers", project))
        return [{"id": "t1", "name": "deploy-main"}]

    def list_bq_datasets(self, project=""):
        self.calls.append(("list_bq_datasets", project))
        return [{"dataset_id": "ds1"}]

    def read_logs(self, project="", filter="", severity="", hours=1, limit=30):
        self.calls.append(("read_logs", project, filter, severity, hours, limit))
        return [{"text": "boom"}]

    def run_build_trigger(self, trigger_id, project="", branch=""):
        self.calls.append(("run_build_trigger", trigger_id, project, branch))
        return {"build_id": "build-1", "url": "https://cloud.google.com/build/build-1"}

    def set_instance_power(self, instance, zone, on, project=""):
        self.calls.append(("set_instance_power", instance, zone, on, project))
        return {"operation": "op-1", "status": "RUNNING"}


def test_chat_advertises_gcp_tools_only_when_configured(container):
    chat = container.chat
    assert "gcp_projects" not in chat._system_prompt()
    chat.get_gcp = lambda: _FakeGCP()
    prompt = chat._system_prompt()
    assert ("gcp_projects" in prompt and "gcp_resources" in prompt
            and "gcp_logs" in prompt and "gcp_build_run" in prompt
            and "gcp_instance_power" in prompt)
    # no longer advertised individually (folded into gcp_resources)
    assert "gcp_buckets:" not in prompt and "gcp_run_services:" not in prompt


def test_chat_gcp_tools_execute_read_only(container):
    chat = container.chat
    out = chat._run_tool(None, {"tool": "gcp_projects", "args": {}})
    assert "not configured" in out

    chat.get_gcp = lambda: _FakeGCP()
    assert json.loads(chat._run_tool(
        None, {"tool": "gcp_projects", "args": {}}))[0]["project_id"] == "acme-prod"


# ---------------- gcp_resources dispatcher ----------------

def test_gcp_resources_dispatches_each_service(container):
    chat = container.chat
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake

    cases = [
        ("buckets", {}, "list_buckets"),
        ("run", {}, "list_run_services"),
        ("compute", {}, "list_compute_instances"),
        ("gke", {}, "list_gke_clusters"),
        ("functions", {}, "list_functions"),
        ("sql", {}, "list_sql_instances"),
        ("pubsub", {}, "list_pubsub_topics"),
        ("secrets", {}, "list_secrets"),
        ("service_accounts", {}, "list_service_accounts"),
        ("builds", {}, "list_builds"),
        ("build_triggers", {}, "list_build_triggers"),
        ("bq_datasets", {}, "list_bq_datasets"),
    ]
    for service, extra, expected_method in cases:
        fake.calls.clear()
        out = chat._run_tool(None, {"tool": "gcp_resources",
                                    "args": {"service": service, **extra}})
        assert not out.startswith("error"), f"{service}: {out}"
        assert fake.calls and fake.calls[0][0] == expected_method, service

    fake.calls.clear()
    out = chat._run_tool(None, {"tool": "gcp_resources",
                                "args": {"service": "objects", "bucket": "b1"}})
    assert json.loads(out)[0]["bucket"] == "b1"
    assert fake.calls[0][0] == "list_bucket_objects"


def test_gcp_resources_objects_requires_bucket(container):
    chat = container.chat
    chat.get_gcp = lambda: _FakeGCP()
    out = chat._run_tool(None, {"tool": "gcp_resources",
                                "args": {"service": "objects"}})
    assert "requires args.bucket" in out


def test_gcp_resources_unknown_service_lists_valid_ones(container):
    chat = container.chat
    chat.get_gcp = lambda: _FakeGCP()
    out = chat._run_tool(None, {"tool": "gcp_resources",
                                "args": {"service": "nope"}})
    assert "unknown service" in out
    assert "buckets" in out and "compute" in out and "secrets" in out


def test_gcp_logs_tool_passes_args_through(container):
    chat = container.chat
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake
    out = chat._run_tool(None, {"tool": "gcp_logs", "args": {
        "project": "acme-prod", "filter": "resource.type=gce_instance",
        "severity": "ERROR", "hours": 6, "limit": 10}})
    assert json.loads(out) == [{"text": "boom"}]
    assert fake.calls == [("read_logs", "acme-prod",
                           "resource.type=gce_instance", "ERROR", 6, 10)]


# ---------------- back-compat: old individual tool names still execute ---------

def test_gcp_buckets_and_run_services_back_compat(container):
    chat = container.chat
    chat.get_gcp = lambda: _FakeGCP()
    assert json.loads(chat._run_tool(
        None, {"tool": "gcp_buckets",
               "args": {"project": "acme-prod"}}))[0]["project"] == "acme-prod"
    assert json.loads(chat._run_tool(
        None, {"tool": "gcp_run_services", "args": {}}))[0]["region"] == "-"


# ---------------- staged writes: gcp_build_run / gcp_instance_power ------------

def test_gcp_build_run_stages_and_never_executes(container):
    chat = container.chat
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake
    out = json.loads(chat._run_tool(None, {"tool": "gcp_build_run", "args": {
        "trigger": "deploy-main", "branch": "main"}}, conversation_id="c1"))
    assert out["proposed"]
    assert "deploy-main" in out["preview"] and "main" in out["preview"]
    assert fake.calls == []  # never executed

    pending = chat.list_pending("c1")
    assert pending[0]["kind"] == "connector_write"
    assert pending[0]["payload"]["tool"] == "gcp_build_run"


def test_gcp_build_run_approve_resolves_name_and_runs(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake
    out = json.loads(chat._run_tool(None, {"tool": "gcp_build_run", "args": {
        "trigger": "deploy-main", "branch": "release"}}, conversation_id=cid))
    pending_id = out["pending_id"]

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert ("list_build_triggers", "") in [c[:2] for c in fake.calls]
    assert ("run_build_trigger", "t1", "", "release") in fake.calls
    assert r.json()["outcome"]["build_id"] == "build-1"


def test_gcp_instance_power_stages_and_approves(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake
    out = json.loads(chat._run_tool(None, {"tool": "gcp_instance_power", "args": {
        "instance": "vm-1", "zone": "us-central1-a", "action": "stop"}},
        conversation_id=cid))
    assert out["proposed"]
    assert "Stop" in out["preview"] and "vm-1" in out["preview"]
    pending_id = out["pending_id"]
    assert fake.calls == []

    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 200, r.text
    assert fake.calls == [("set_instance_power", "vm-1", "us-central1-a", False, "")]


def test_gcp_instance_power_rejects_invalid_action_at_propose_time(container):
    chat = container.chat
    chat.get_gcp = lambda: _FakeGCP()
    out = chat._run_tool(None, {"tool": "gcp_instance_power", "args": {
        "instance": "vm-1", "zone": "us-central1-a", "action": "reboot"}},
        conversation_id="c1")
    assert "must be 'start' or 'stop'" in out
    assert chat.list_pending("c1") == []


def test_gcp_write_blocked_when_getter_gone_at_approval_time(container, client):
    chat = container.chat
    cid = chat.create(None, "t")["id"]
    fake = _FakeGCP()
    chat.get_gcp = lambda: fake
    out = json.loads(chat._run_tool(None, {"tool": "gcp_instance_power", "args": {
        "instance": "vm-1", "zone": "us-central1-a", "action": "start"}},
        conversation_id=cid))
    pending_id = out["pending_id"]

    chat.get_gcp = lambda: None  # policy disabled since propose
    r = client.post(f"/api/conversations/{cid}/pending/{pending_id}/approve")
    assert r.status_code == 502
    assert "not configured" in r.text or "disabled" in r.text
    assert chat.list_pending(cid)[0]["status"] == "pending"


# ---------------- health probe ----------------

def test_health_probe_reports_mode_and_identity(tmp_path, monkeypatch):
    from codeforge.integrations import health

    monkeypatch.setattr(GCPProvider, "access_token", lambda self: "tok")

    class _TokenInfo:
        headers = {"content-type": "application/json"}

        def raise_for_status(self):
            pass

        def json(self):
            return {"email": SA_KEY["client_email"], "expires_in": "3599"}

    monkeypatch.setattr(health.httpx, "get",
                        lambda *a, **kw: _TokenInfo())
    result = health.probe_connector(
        "gcp", _settings(tmp_path, gcp_service_account_json=json.dumps(SA_KEY)))
    assert result["ok"] is True
    assert "service account" in result["detail"]
    assert SA_KEY["client_email"] in result["detail"]


def test_health_probe_unconfigured_is_actionable(tmp_path, monkeypatch):
    from codeforge.integrations import health
    monkeypatch.setattr(gcp_mod, "find_gcloud_binary", lambda: "")
    result = health.probe_connector("gcp", _settings(tmp_path))
    assert result["ok"] is False
    assert "gcloud auth login" in result["detail"]
