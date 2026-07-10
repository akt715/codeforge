"""CI/CD adapters: GitHub Actions and Jenkins. Flows trigger a pipeline,
poll it to completion, and branch on the outcome (`result` = success/failure),
so a build gate sits between "PR raised" and "notify/merge" steps."""

from __future__ import annotations

import time

import httpx

from codeforge.integrations.base import CICDProvider, register_cicd_provider
from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector


@register_cicd_provider("github_actions")
@connector(ConnectorManifest(
    id="github_actions", kind="cicd", title="GitHub Actions",
    capabilities=("trigger", "run_status"),
    config=(ConfigField("github_token", secret=True),)))
class GitHubActionsCICD(CICDProvider):
    """Workflow-dispatch based. `pipeline` is the workflow file name
    (ci.yml) or numeric workflow id; a repo URL is required because Actions
    runs belong to a repository."""

    name = "github_actions"

    def __init__(self, settings=None, token: str = ""):
        self.token = token or (settings.github_token if settings else "")
        self.api = "https://api.github.com"

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json"}

    def _slug(self, repo_url: str) -> str:
        from codeforge.integrations.git_providers import _slug
        if not repo_url:
            raise ValueError("github_actions needs a repository URL")
        return _slug(repo_url)

    def trigger(self, pipeline: str, ref: str = "", inputs: dict | None = None,
                repo_url: str = "") -> dict:
        slug = self._slug(repo_url)
        ref = ref or "main"
        resp = httpx.post(
            f"{self.api}/repos/{slug}/actions/workflows/{pipeline}/dispatches",
            headers=self._headers(),
            json={"ref": ref, **({"inputs": inputs} if inputs else {})}, timeout=30)
        resp.raise_for_status()
        # dispatch returns 204 with no run id — poll for the run it created
        deadline = time.time() + 30
        while time.time() < deadline:
            runs = httpx.get(
                f"{self.api}/repos/{slug}/actions/workflows/{pipeline}/runs",
                headers=self._headers(),
                params={"event": "workflow_dispatch", "branch": ref,
                        "per_page": 1}, timeout=30)
            runs.raise_for_status()
            rows = runs.json().get("workflow_runs", [])
            if rows:
                run = rows[0]
                return {"run_id": str(run["id"]), "url": run.get("html_url", ""),
                        "status": run.get("status", "queued")}
            time.sleep(2)
        return {"run_id": "", "url": "", "status": "queued",
                "note": "dispatched; run id not visible yet"}

    def run_status(self, run_id: str, repo_url: str = "") -> dict:
        slug = self._slug(repo_url)
        resp = httpx.get(f"{self.api}/repos/{slug}/actions/runs/{run_id}",
                         headers=self._headers(), timeout=30)
        resp.raise_for_status()
        run = resp.json()
        status = run.get("status", "")            # queued | in_progress | completed
        conclusion = run.get("conclusion") or ""  # success | failure | cancelled | ...
        return {"run_id": str(run_id), "status": status,
                "url": run.get("html_url", ""),
                "result": conclusion if status == "completed" else ""}


@register_cicd_provider("jenkins")
@connector(ConnectorManifest(
    id="jenkins", kind="cicd", title="Jenkins",
    capabilities=("trigger", "run_status"),
    config=(ConfigField("jenkins_base_url"), ConfigField("jenkins_user"),
            ConfigField("jenkins_api_token", secret=True))))
class JenkinsCICD(CICDProvider):
    """`pipeline` is the job name (folders as folder/job). Triggering returns
    a queue item; the queue resolves to a build number once the job starts, so
    run ids are `<job>#<build>` — or `queue:<job>#<item>` while still queued."""

    name = "jenkins"

    def __init__(self, settings=None):
        self.base = settings.jenkins_base_url.rstrip("/")
        self.auth = (settings.jenkins_user, settings.jenkins_api_token)

    def _job_path(self, job: str) -> str:
        return "/".join(f"job/{part}" for part in job.strip("/").split("/"))

    def trigger(self, pipeline: str, ref: str = "", inputs: dict | None = None,
                repo_url: str = "") -> dict:
        params = dict(inputs or {})
        if ref:
            params.setdefault("BRANCH", ref)
        path = self._job_path(pipeline)
        endpoint = "buildWithParameters" if params else "build"
        resp = httpx.post(f"{self.base}/{path}/{endpoint}", auth=self.auth,
                          params=params or None, timeout=30)
        resp.raise_for_status()
        queue_url = resp.headers.get("Location", "").rstrip("/")
        queue_item = queue_url.rsplit("/", 1)[-1] if queue_url else ""
        # the queue item resolves to a build number when the job leaves the queue
        deadline = time.time() + 30
        while queue_item and time.time() < deadline:
            q = httpx.get(f"{self.base}/queue/item/{queue_item}/api/json",
                          auth=self.auth, timeout=30)
            if q.status_code == 404:      # Jenkins expires resolved queue items
                break
            q.raise_for_status()
            executable = q.json().get("executable") or {}
            if executable.get("number"):
                return {"run_id": f"{pipeline}#{executable['number']}",
                        "url": executable.get("url", ""), "status": "in_progress"}
            time.sleep(2)
        return {"run_id": f"queue:{pipeline}#{queue_item}", "url": queue_url,
                "status": "queued"}

    def run_status(self, run_id: str, repo_url: str = "") -> dict:
        if run_id.startswith("queue:"):
            job, item = run_id[len("queue:"):].rsplit("#", 1)
            q = httpx.get(f"{self.base}/queue/item/{item}/api/json",
                          auth=self.auth, timeout=30)
            if q.status_code != 404:
                q.raise_for_status()
                executable = (q.json().get("executable") or {})
                if not executable.get("number"):
                    return {"run_id": run_id, "status": "queued", "url": "", "result": ""}
                run_id = f"{job}#{executable['number']}"
            else:
                raise RuntimeError(f"jenkins queue item {item} expired before starting")
        job, number = run_id.rsplit("#", 1)
        resp = httpx.get(f"{self.base}/{self._job_path(job)}/{number}/api/json",
                         auth=self.auth, timeout=30)
        resp.raise_for_status()
        build = resp.json()
        building = build.get("building", False)
        result = (build.get("result") or "").lower()   # success | failure | aborted
        return {"run_id": run_id,
                "status": "in_progress" if building else "completed",
                "url": build.get("url", ""),
                "result": "" if building else result}
