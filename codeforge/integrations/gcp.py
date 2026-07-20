"""Google Cloud Platform connector: auth plumbing + read-only inventory.

Two auth modes, mirroring how teams actually hold GCP credentials:

- ``service_account`` — the JSON key of a service account, pasted into
  Settings (secret) either as the raw JSON or as a path to the key file.
  Tokens are minted locally via google-auth (optional dependency,
  ``pip install codeforge[gcp]``); the key never leaves the deployment.
- ``gcloud`` — reuse the developer's ``gcloud auth login`` session by
  shelling out to ``gcloud auth print-access-token``. Nothing is stored:
  the gcloud CLI owns the refresh token, CodeForge only ever sees
  short-lived access tokens.

``gcp_auth_mode`` picks explicitly; the default ("") auto-selects the
service account when a key is configured, else the gcloud session.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector

TIMEOUT = 30
GCLOUD_TIMEOUT = 15
# Minted tokens are valid for ~60 min; refresh with margin so a token is
# never handed out mid-expiry.
_TOKEN_MARGIN_S = 120

GCP_SCOPE = "https://www.googleapis.com/auth/cloud-platform"


def find_gcloud_binary() -> str:
    return shutil.which("gcloud") or ""


def _gcloud_session_exists() -> bool:
    """Cheap filesystem check for a `gcloud auth login` session — used by
    connector detection, which runs on every catalog fetch and must not
    spawn a subprocess each time."""
    cfg = Path.home() / ".config" / "gcloud"
    return cfg.is_dir() and any(
        (cfg / name).exists() for name in ("credentials.db", "active_config"))


def gcp_detected(settings) -> bool:
    """Manifest detect(): configured = a service-account key is set, or the
    gcloud CLI is installed with a login session on disk."""
    if getattr(settings, "gcp_service_account_json", ""):
        return True
    return bool(find_gcloud_binary()) and _gcloud_session_exists()


@connector(ConnectorManifest(
    id="gcp", kind="cloud", title="Google Cloud",
    capabilities=("projects", "storage", "compute", "gke", "run", "functions",
                  "sql", "pubsub", "secrets_metadata", "iam", "builds", "logs",
                  "bigquery", "run_build_trigger", "instance_power"),
    config=(ConfigField("gcp_auth_mode", required=False),
            ConfigField("gcp_service_account_json", secret=True, required=False),
            ConfigField("gcp_project_id", required=False)),
    detect=gcp_detected))
class GCPProvider:
    """Bearer-token gateway to GCP REST APIs. The list_*/read_* calls are
    read-only inventory; the two mutating calls (run_build_trigger,
    set_instance_power) are reached ONLY through the platform's staged-write
    approval flow, never from a read tool."""

    name = "gcp"

    def __init__(self, settings=None):
        self.settings = settings
        self._token: str = ""
        self._token_exp: float = 0.0
        self._token_mode: str = ""

    # ---------------- auth ----------------

    @property
    def auth_mode(self) -> str:
        """Effective mode: explicit setting wins; else service account when a
        key is configured, else the gcloud session."""
        mode = (getattr(self.settings, "gcp_auth_mode", "") or "").strip().lower()
        if mode in ("service_account", "gcloud"):
            return mode
        return ("service_account"
                if getattr(self.settings, "gcp_service_account_json", "")
                else "gcloud")

    def _service_account_info(self) -> dict:
        raw = (getattr(self.settings, "gcp_service_account_json", "") or "").strip()
        if not raw:
            raise RuntimeError("gcp_service_account_json is empty")
        if not raw.lstrip().startswith("{"):
            path = Path(raw).expanduser()
            if not path.is_file():
                raise RuntimeError(
                    f"gcp_service_account_json is neither JSON nor a readable "
                    f"key file: {path}")
            raw = path.read_text(encoding="utf-8")
        try:
            info = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"service account key is not valid JSON: {exc}") from exc
        if info.get("type") != "service_account" or not info.get("private_key"):
            raise RuntimeError("JSON is not a service account key "
                               "(expected type=service_account with a private_key)")
        return info

    def _mint_service_account_token(self) -> tuple[str, float]:
        try:
            from google.auth.transport.requests import Request
            from google.oauth2 import service_account
        except ImportError as exc:
            raise RuntimeError(
                "service-account auth needs the google-auth package — "
                "pip install codeforge[gcp]") from exc
        creds = service_account.Credentials.from_service_account_info(
            self._service_account_info(), scopes=[GCP_SCOPE])
        creds.refresh(Request())
        expiry = creds.expiry.timestamp() if creds.expiry else time.time() + 3300
        return creds.token, expiry

    def _mint_gcloud_token(self) -> tuple[str, float]:
        binary = find_gcloud_binary()
        if not binary:
            raise RuntimeError("gcloud CLI not found on PATH — install the "
                               "Google Cloud SDK or switch to service_account auth")
        proc = subprocess.run(  # noqa: S603 — fixed argv, no shell
            [binary, "auth", "print-access-token"],
            capture_output=True, text=True, timeout=GCLOUD_TIMEOUT)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip().splitlines()
            raise RuntimeError(
                f"`gcloud auth print-access-token` failed — run `gcloud auth "
                f"login` first ({err[-1] if err else 'no output'})")
        token = proc.stdout.strip()
        if not token:
            raise RuntimeError("gcloud returned an empty access token")
        # gcloud does not report expiry; its tokens live ~60 min.
        return token, time.time() + 3300

    def access_token(self) -> str:
        mode = self.auth_mode
        if (self._token and self._token_mode == mode
                and time.time() < self._token_exp - _TOKEN_MARGIN_S):
            return self._token
        minted, expiry = (self._mint_service_account_token()
                          if mode == "service_account"
                          else self._mint_gcloud_token())
        self._token, self._token_exp, self._token_mode = minted, expiry, mode
        return minted

    @property
    def project_id(self) -> str:
        """Explicit setting > service-account key's project > gcloud config."""
        explicit = (getattr(self.settings, "gcp_project_id", "") or "").strip()
        if explicit:
            return explicit
        if self.auth_mode == "service_account":
            try:
                return self._service_account_info().get("project_id", "")
            except RuntimeError:
                return ""
        binary = find_gcloud_binary()
        if not binary:
            return ""
        try:
            proc = subprocess.run(  # noqa: S603
                [binary, "config", "get-value", "project"],
                capture_output=True, text=True, timeout=GCLOUD_TIMEOUT)
        except subprocess.TimeoutExpired:
            return ""
        value = proc.stdout.strip()
        return "" if value in ("", "(unset)") else value

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.access_token()}"}

    def _project_or_raise(self, project: str = "") -> str:
        project = project or self.project_id
        if not project:
            raise RuntimeError("no GCP project resolved — set gcp_project_id, "
                               "or pass a project explicitly")
        return project

    # ---------------- read-only inventory ----------------

    def list_projects(self, limit: int = 30) -> list[dict]:
        resp = httpx.get(
            "https://cloudresourcemanager.googleapis.com/v1/projects",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 100))}, timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"project_id": p.get("projectId", ""),
                 "name": p.get("name", ""),
                 "state": p.get("lifecycleState", ""),
                 "url": ("https://console.cloud.google.com/home/dashboard"
                         f"?project={p.get('projectId', '')}")}
                for p in resp.json().get("projects", [])[:limit]]

    def list_buckets(self, project: str = "", limit: int = 50) -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get("https://storage.googleapis.com/storage/v1/b",
                         headers=self._headers(),
                         params={"project": project,
                                 "maxResults": max(1, min(limit, 200))},
                         timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"name": b.get("name", ""),
                 "location": b.get("location", ""),
                 "storage_class": b.get("storageClass", ""),
                 "created": b.get("timeCreated", ""),
                 "url": ("https://console.cloud.google.com/storage/browser/"
                         f"{b.get('name', '')}?project={project}")}
                for b in resp.json().get("items", [])]

    def list_run_services(self, project: str = "", region: str = "-",
                          limit: int = 50) -> list[dict]:
        """Cloud Run services; region "-" aggregates all regions."""
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://run.googleapis.com/v2/projects/{project}/locations/"
            f"{region or '-'}/services",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 100))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for svc in resp.json().get("services", [])[:limit]:
            # v2 names are projects/<p>/locations/<region>/services/<name>
            parts = (svc.get("name", "") or "").split("/")
            name = parts[-1] if parts else ""
            location = parts[3] if len(parts) > 3 else ""
            out.append({"name": name, "region": location,
                        "uri": svc.get("uri", ""),
                        "last_deployed": svc.get("updateTime", ""),
                        "url": ("https://console.cloud.google.com/run/detail/"
                                f"{location}/{name}?project={project}")})
        return out

    def list_bucket_objects(self, bucket: str, prefix: str = "",
                            limit: int = 50) -> list[dict]:
        resp = httpx.get(
            f"https://storage.googleapis.com/storage/v1/b/{bucket}/o",
            headers=self._headers(),
            params={"prefix": prefix, "maxResults": max(1, min(limit, 500))},
            timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"name": o.get("name", ""), "size": o.get("size", ""),
                 "updated": o.get("updated", ""),
                 "content_type": o.get("contentType", ""),
                 "url": ("https://console.cloud.google.com/storage/browser/_details/"
                         f"{bucket}/{o.get('name', '')}")}
                for o in resp.json().get("items", [])[:limit]]

    def list_compute_instances(self, project: str = "", limit: int = 50) -> list[dict]:
        """Aggregated across all zones. Zones with no instances report a
        "warning" key instead of "instances" — skip those."""
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://compute.googleapis.com/compute/v1/projects/{project}"
            "/aggregated/instances",
            headers=self._headers(),
            params={"maxResults": max(1, min(limit, 500))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for zone_key, zone_data in resp.json().get("items", {}).items():
            if "warning" in zone_data:
                continue
            zone = zone_key.split("/")[-1]
            for inst in zone_data.get("instances", []):
                nic = (inst.get("networkInterfaces") or [{}])[0]
                access = (nic.get("accessConfigs") or [{}])[0]
                out.append({
                    "name": inst.get("name", ""), "zone": zone,
                    "machine_type": (inst.get("machineType", "") or "").split("/")[-1],
                    "status": inst.get("status", ""),
                    "internal_ip": nic.get("networkIP", ""),
                    "external_ip": access.get("natIP", ""),
                    "url": ("https://console.cloud.google.com/compute/instancesDetail/"
                            f"zones/{zone}/instances/{inst.get('name', '')}"
                            f"?project={project}")})
        return out[:limit]

    def list_gke_clusters(self, project: str = "") -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://container.googleapis.com/v1/projects/{project}"
            "/locations/-/clusters",
            headers=self._headers(), timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"name": c.get("name", ""), "location": c.get("location", ""),
                 "status": c.get("status", ""),
                 "node_count": c.get("currentNodeCount", 0),
                 "version": c.get("currentMasterVersion", ""),
                 "url": ("https://console.cloud.google.com/kubernetes/clusters/details/"
                         f"{c.get('location', '')}/{c.get('name', '')}"
                         f"?project={project}")}
                for c in resp.json().get("clusters", [])]

    def list_functions(self, project: str = "", limit: int = 50) -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://cloudfunctions.googleapis.com/v2/projects/{project}"
            "/locations/-/functions",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 100))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for fn in resp.json().get("functions", [])[:limit]:
            # names are projects/<p>/locations/<region>/functions/<name>
            parts = (fn.get("name", "") or "").split("/")
            name = parts[-1] if parts else ""
            region = parts[3] if len(parts) > 3 else ""
            trigger = fn.get("eventTrigger", {}).get("eventType") or "https"
            out.append({
                "name": name, "region": region, "state": fn.get("state", ""),
                "runtime": fn.get("buildConfig", {}).get("runtime", ""),
                "trigger": trigger,
                "url": ("https://console.cloud.google.com/functions/details/"
                        f"{region}/{name}?project={project}")})
        return out

    def list_sql_instances(self, project: str = "") -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://sqladmin.googleapis.com/v1/projects/{project}/instances",
            headers=self._headers(), timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"name": i.get("name", ""),
                 "database_version": i.get("databaseVersion", ""),
                 "region": i.get("region", ""), "state": i.get("state", ""),
                 "tier": i.get("settings", {}).get("tier", ""),
                 "url": ("https://console.cloud.google.com/sql/instances/"
                         f"{i.get('name', '')}/overview?project={project}")}
                for i in resp.json().get("items", [])]

    def list_pubsub_topics(self, project: str = "", limit: int = 50) -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://pubsub.googleapis.com/v1/projects/{project}/topics",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 1000))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for t in resp.json().get("topics", [])[:limit]:
            # names are projects/<p>/topics/<name>
            name = (t.get("name", "") or "").split("/")[-1]
            out.append({"name": name,
                        "url": ("https://console.cloud.google.com/cloudpubsub/topic/detail/"
                                f"{name}?project={project}")})
        return out

    def list_secrets(self, project: str = "", limit: int = 50) -> list[dict]:
        """Metadata ONLY (name, createTime, labels) — never fetches secret
        payloads/versions; no method in this provider ever will."""
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://secretmanager.googleapis.com/v1/projects/{project}/secrets",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 100))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for s in resp.json().get("secrets", [])[:limit]:
            # names are projects/<p>/secrets/<name>
            name = (s.get("name", "") or "").split("/")[-1]
            out.append({"name": name, "created": s.get("createTime", ""),
                        "labels": s.get("labels", {}),
                        "url": ("https://console.cloud.google.com/security/secret-manager/"
                                f"secret/{name}/versions?project={project}")})
        return out

    def list_service_accounts(self, project: str = "") -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://iam.googleapis.com/v1/projects/{project}/serviceAccounts",
            headers=self._headers(), timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"email": a.get("email", ""),
                 "display_name": a.get("displayName", ""),
                 "disabled": a.get("disabled", False),
                 "url": ("https://console.cloud.google.com/iam-admin/serviceaccounts/"
                         f"details/{a.get('uniqueId', '')}?project={project}")}
                for a in resp.json().get("accounts", [])]

    def list_builds(self, project: str = "", limit: int = 20) -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://cloudbuild.googleapis.com/v1/projects/{project}/builds",
            headers=self._headers(),
            params={"pageSize": max(1, min(limit, 100))}, timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for b in resp.json().get("builds", [])[:limit]:
            source = b.get("source", {}).get("repoSource", {})
            out.append({
                "id": b.get("id", ""), "status": b.get("status", ""),
                "repo": source.get("repoName", ""),
                "branch": source.get("branchName", ""),
                "created": b.get("createTime", ""),
                "url": b.get("logUrl", "")})
        return out

    def list_build_triggers(self, project: str = "") -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://cloudbuild.googleapis.com/v1/projects/{project}/triggers",
            headers=self._headers(), timeout=TIMEOUT)
        resp.raise_for_status()
        return [{"id": t.get("id", ""), "name": t.get("name", ""),
                 "description": t.get("description", ""),
                 "disabled": t.get("disabled", False),
                 "config": t.get("filename", "") or "inline build config",
                 "url": ("https://console.cloud.google.com/cloud-build/triggers/edit/"
                         f"{t.get('id', '')}?project={project}")}
                for t in resp.json().get("triggers", [])]

    def list_bq_datasets(self, project: str = "") -> list[dict]:
        project = self._project_or_raise(project)
        resp = httpx.get(
            f"https://bigquery.googleapis.com/bigquery/v2/projects/{project}/datasets",
            headers=self._headers(), timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for d in resp.json().get("datasets", []):
            dataset_id = d.get("datasetReference", {}).get("datasetId", "")
            out.append({"dataset_id": dataset_id, "location": d.get("location", ""),
                        "url": ("https://console.cloud.google.com/bigquery?project="
                                f"{project}&d={dataset_id}&p={project}&page=dataset")})
        return out

    def read_logs(self, project: str = "", filter: str = "", severity: str = "",
                  hours: int = 1, limit: int = 30) -> list[dict]:
        """Read-only Cloud Logging tail. filter is ANDed with a timestamp
        window (now - hours) and, if given, a minimum severity."""
        project = self._project_or_raise(project)
        since = (datetime.now(timezone.utc) - timedelta(hours=max(1, hours))
                 ).strftime("%Y-%m-%dT%H:%M:%SZ")
        clauses = [f'timestamp >= "{since}"']
        if filter:
            clauses.append(f"({filter})")
        if severity:
            clauses.append(f"severity>={severity.upper()}")
        combined = " AND ".join(clauses)
        resp = httpx.post(
            "https://logging.googleapis.com/v2/entries:list",
            headers=self._headers(),
            json={"resourceNames": [f"projects/{project}"], "filter": combined,
                  "orderBy": "timestamp desc", "pageSize": max(1, min(limit, 1000))},
            timeout=TIMEOUT)
        resp.raise_for_status()
        out = []
        for e in resp.json().get("entries", [])[:limit]:
            payload = e.get("textPayload")
            if payload is None:
                json_payload = e.get("jsonPayload")
                if isinstance(json_payload, dict) and "message" in json_payload:
                    payload = json_payload["message"]
                elif json_payload is not None:
                    payload = str(json_payload)
                else:
                    payload = ""
            payload = str(payload)[:300]
            out.append({"timestamp": e.get("timestamp", ""),
                        "severity": e.get("severity", ""),
                        "resource_type": e.get("resource", {}).get("type", ""),
                        "text": payload})
        return out

    # ---------------- staged writes (approval flow ONLY) ----------------

    def run_build_trigger(self, trigger_id: str, project: str = "",
                          branch: str = "") -> dict:
        """Start a Cloud Build trigger run. Never call directly from a chat
        read tool — this mutates; it must only be reached after a staged
        write is approved."""
        project = self._project_or_raise(project)
        resp = httpx.post(
            f"https://cloudbuild.googleapis.com/v1/projects/{project}"
            f"/triggers/{trigger_id}:run",
            headers=self._headers(),
            json={"branchName": branch or "main"}, timeout=TIMEOUT)
        resp.raise_for_status()
        meta = resp.json().get("metadata", {}).get("build", {})
        return {"build_id": meta.get("id", ""), "url": meta.get("logUrl", "")}

    def set_instance_power(self, instance: str, zone: str, on: bool,
                           project: str = "") -> dict:
        """Start or stop a Compute Engine instance. Never call directly from a
        chat read tool — this mutates; it must only be reached after a staged
        write is approved."""
        project = self._project_or_raise(project)
        action = "start" if on else "stop"
        resp = httpx.post(
            f"https://compute.googleapis.com/compute/v1/projects/{project}"
            f"/zones/{zone}/instances/{instance}/{action}",
            headers=self._headers(), json={}, timeout=TIMEOUT)
        resp.raise_for_status()
        op = resp.json()
        return {"operation": op.get("name", ""), "status": op.get("status", "")}


def create_gcp_provider(settings) -> GCPProvider | None:
    """Factory used by the container: a provider exists when either auth
    path is available; every call still surfaces precise errors if the
    session/key turns out to be unusable."""
    if gcp_detected(settings):
        return GCPProvider(settings=settings)
    return None
