"""Git provider implementations. GitHub is fully implemented; GitLab,
Bitbucket, and Azure DevOps follow the same REST shape (create-PR only —
extend per docs/EXTENDING.md)."""

from __future__ import annotations

import re
import time

import httpx

from codeforge.integrations.base import GitProvider, register_git_provider
from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector


def _slug(repo_url: str) -> str:
    m = re.search(r"[:/]([\w.-]+/[\w.-]+?)(?:\.git)?/?$", repo_url)
    if not m:
        raise ValueError(f"cannot parse repo slug from {repo_url}")
    return m.group(1)


@register_git_provider("github")
@connector(ConnectorManifest(
    id="github", kind="git", title="GitHub",
    capabilities=("create_pull_request", "get_issue", "get_pull_request",
                  "repo_slug", "list_issues", "list_pull_requests",
                  "list_labels", "list_milestones", "list_releases", "fork",
                  "comment_on_issue", "create_issue"),
    config=(ConfigField("github_token", secret=True),)))
class GitHubProvider(GitProvider):
    name = "github"

    def __init__(self, settings=None, token: str = ""):
        self.token = token or (settings.github_token if settings else "")
        self.api = "https://api.github.com"

    def repo_slug(self, repo_url: str) -> str:
        return _slug(repo_url)

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json"}

    def can_push(self, repo_url: str) -> bool:
        """Whether the token user may push branches to this repository."""
        slug = self.repo_slug(repo_url)
        resp = httpx.get(f"{self.api}/repos/{slug}", headers=self._headers(), timeout=30)
        resp.raise_for_status()
        return bool((resp.json().get("permissions") or {}).get("push"))

    def ensure_fork(self, repo_url: str) -> dict:
        """Fork the repository into the token user's account (idempotent —
        GitHub returns the existing fork) and wait until it is ready to
        receive a push. Returns {slug, owner, url}."""
        slug = self.repo_slug(repo_url)
        resp = httpx.post(f"{self.api}/repos/{slug}/forks",
                          headers=self._headers(), timeout=30)
        resp.raise_for_status()          # 202 accepted (also for existing forks)
        data = resp.json()
        fork_slug = data.get("full_name") or ""
        if not fork_slug:
            me = httpx.get(f"{self.api}/user", headers=self._headers(), timeout=30)
            me.raise_for_status()
            fork_slug = f"{me.json()['login']}/{slug.split('/')[1]}"
        # forking is asynchronous — poll until the fork repo answers
        for _ in range(20):
            if httpx.get(f"{self.api}/repos/{fork_slug}", headers=self._headers(),
                         timeout=30).status_code == 200:
                break
            time.sleep(1.5)
        return {"slug": fork_slug, "owner": fork_slug.split("/")[0],
                "url": data.get("clone_url") or f"https://github.com/{fork_slug}.git"}

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        # head_branch may be cross-repo ("owner:branch") when the change was
        # pushed to a fork of repo_url
        slug = self.repo_slug(repo_url)
        resp = httpx.post(f"{self.api}/repos/{slug}/pulls", headers=self._headers(),
                          json={"title": title, "body": body, "head": head_branch,
                                "base": base_branch, "maintainer_can_modify": True},
                          timeout=30)
        if resp.status_code == 422 and "already exists" in resp.text:
            head = head_branch if ":" in head_branch \
                else f"{slug.split('/')[0]}:{head_branch}"
            existing = httpx.get(f"{self.api}/repos/{slug}/pulls",
                                 headers=self._headers(),
                                 params={"head": head},
                                 timeout=30).json()
            if existing:
                pr = existing[0]
                return {"url": pr["html_url"], "number": pr["number"], "existing": True}
        resp.raise_for_status()
        data = resp.json()
        return {"url": data["html_url"], "number": data["number"]}

    def get_issue(self, repo_url: str, number: int) -> dict:
        slug = self.repo_slug(repo_url)
        data = httpx.get(f"{self.api}/repos/{slug}/issues/{number}",
                         headers=self._headers(), timeout=30).json()
        return {"key": f"#{number}", "title": data.get("title", ""),
                "description": data.get("body") or "", "status": data.get("state", ""),
                "url": data.get("html_url", "")}

    def get_pull_request(self, repo_url: str, number: int) -> dict:
        """One PR with the review-relevant metadata a fetched issue lacks:
        head/base branches, draft state, and merge status."""
        slug = self.repo_slug(repo_url)
        data = httpx.get(f"{self.api}/repos/{slug}/pulls/{number}",
                         headers=self._headers(), timeout=30).json()
        return {"key": f"#{number}", "title": data.get("title", ""),
                "description": data.get("body") or "",
                "status": data.get("state", ""), "url": data.get("html_url", ""),
                "head": (data.get("head") or {}).get("ref", ""),
                "base": (data.get("base") or {}).get("ref", ""),
                "draft": data.get("draft", False),
                "merged": data.get("merged", False),
                "author": (data.get("user") or {}).get("login", "")}

    def _get_list(self, slug: str, path: str, params: dict) -> list[dict]:
        resp = httpx.get(f"{self.api}/repos/{slug}/{path}", headers=self._headers(),
                         params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def list_issues(self, repo_url: str, state: str = "open", labels: str = "",
                    limit: int = 30) -> list[dict]:
        slug = self.repo_slug(repo_url)
        # PRs are filtered out AFTER fetching (GitHub mixes them into
        # /issues), so fetch a full page — on PR-heavy repos the most recent
        # `limit` items can be almost entirely PRs, which used to return a
        # near-empty issue list.
        params = {"state": state, "per_page": 100}
        if labels:
            params["labels"] = labels
        data = self._get_list(slug, "issues", params)
        # GitHub's /issues endpoint returns PRs too — a PR is an issue with a
        # `pull_request` key; drop those so this is issues-only.
        return [{"number": i["number"], "title": i.get("title", ""),
                 "state": i.get("state", ""), "url": i.get("html_url", ""),
                 "labels": [lb["name"] for lb in i.get("labels", [])],
                 "author": (i.get("user") or {}).get("login", ""),
                 "comments": i.get("comments", 0),
                 "created_at": i.get("created_at", "")}
                for i in data if "pull_request" not in i][:limit]

    def list_pull_requests(self, repo_url: str, state: str = "open",
                           limit: int = 30) -> list[dict]:
        slug = self.repo_slug(repo_url)
        data = self._get_list(slug, "pulls", {"state": state, "per_page": min(limit, 100)})
        return [{"number": p["number"], "title": p.get("title", ""),
                 "state": p.get("state", ""), "url": p.get("html_url", ""),
                 "author": (p.get("user") or {}).get("login", ""),
                 "head": (p.get("head") or {}).get("ref", ""),
                 "base": (p.get("base") or {}).get("ref", ""),
                 "draft": p.get("draft", False),
                 "created_at": p.get("created_at", "")} for p in data][:limit]

    def list_labels(self, repo_url: str, limit: int = 100) -> list[dict]:
        slug = self.repo_slug(repo_url)
        data = self._get_list(slug, "labels", {"per_page": min(limit, 100)})
        return [{"name": lb["name"], "color": lb.get("color", ""),
                 "description": lb.get("description") or ""} for lb in data][:limit]

    def list_milestones(self, repo_url: str, state: str = "open",
                        limit: int = 50) -> list[dict]:
        slug = self.repo_slug(repo_url)
        data = self._get_list(slug, "milestones", {"state": state,
                                                   "per_page": min(limit, 100)})
        return [{"number": m["number"], "title": m.get("title", ""),
                 "state": m.get("state", ""), "url": m.get("html_url", ""),
                 "open_issues": m.get("open_issues", 0),
                 "closed_issues": m.get("closed_issues", 0),
                 "due_on": m.get("due_on") or ""} for m in data][:limit]

    def list_releases(self, repo_url: str, limit: int = 20) -> list[dict]:
        slug = self.repo_slug(repo_url)
        data = self._get_list(slug, "releases", {"per_page": min(limit, 100)})
        return [{"tag": r.get("tag_name", ""), "name": r.get("name") or "",
                 "url": r.get("html_url", ""), "draft": r.get("draft", False),
                 "prerelease": r.get("prerelease", False),
                 "published_at": r.get("published_at") or "",
                 "notes": (r.get("body") or "")[:2000]} for r in data][:limit]

    def comment_on_issue(self, repo_url: str, number: int, body: str) -> dict:
        """Comments work identically on issues and PRs (both are 'issues' in
        GitHub's comment API)."""
        slug = self.repo_slug(repo_url)
        resp = httpx.post(f"{self.api}/repos/{slug}/issues/{number}/comments",
                          headers=self._headers(), json={"body": body}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"id": data.get("id"), "url": data.get("html_url", ""), "number": number}

    def create_issue(self, repo_url: str, title: str, body: str,
                     labels: list[str] | None = None) -> dict:
        slug = self.repo_slug(repo_url)
        payload: dict = {"title": title, "body": body}
        if labels:
            payload["labels"] = labels
        resp = httpx.post(f"{self.api}/repos/{slug}/issues", headers=self._headers(),
                          json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"number": data["number"], "url": data.get("html_url", ""),
                "title": data.get("title", "")}


@register_git_provider("gitlab")
@connector(ConnectorManifest(
    id="gitlab", kind="git", title="GitLab",
    capabilities=("create_pull_request", "repo_slug"),
    config=(ConfigField("gitlab_token", secret=True),)))
class GitLabProvider(GitProvider):
    name = "gitlab"

    def __init__(self, settings=None, token: str = "", base_url: str = "https://gitlab.com"):
        self.token = token or (settings.gitlab_token if settings else "")
        self.api = f"{base_url}/api/v4"

    def repo_slug(self, repo_url: str) -> str:
        return _slug(repo_url)

    def _headers(self) -> dict:
        return {"PRIVATE-TOKEN": self.token}

    def _project(self, repo_url: str) -> str:
        return self.repo_slug(repo_url).replace("/", "%2F")

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        project = self._project(repo_url)
        resp = httpx.post(f"{self.api}/projects/{project}/merge_requests",
                          headers=self._headers(),
                          json={"title": title, "description": body,
                                "source_branch": head_branch, "target_branch": base_branch},
                          timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"url": data["web_url"], "number": data["iid"]}

    def get_issue(self, repo_url: str, number: int) -> dict:
        project = self._project(repo_url)
        resp = httpx.get(f"{self.api}/projects/{project}/issues/{number}",
                         headers=self._headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"key": f"#{number}", "title": data.get("title", ""),
                "description": data.get("description") or "",
                "status": data.get("state", ""), "url": data.get("web_url", "")}

    def list_issues(self, repo_url: str, state: str = "open", labels: str = "",
                    limit: int = 30) -> list[dict]:
        project = self._project(repo_url)
        # GitLab's own state vocabulary is opened/closed, not open/closed —
        # normalize so callers can pass either without knowing the quirk.
        gl_state = {"open": "opened"}.get(state, state)
        params: dict = {"state": gl_state, "per_page": min(limit, 100)}
        if labels:
            params["labels"] = labels
        resp = httpx.get(f"{self.api}/projects/{project}/issues",
                         headers=self._headers(), params=params, timeout=30)
        resp.raise_for_status()
        return [{"number": i["iid"], "title": i.get("title", ""),
                 "state": i.get("state", ""), "url": i.get("web_url", ""),
                 "labels": i.get("labels", []),
                 "author": (i.get("author") or {}).get("username", ""),
                 "comments": i.get("user_notes_count", 0),
                 "created_at": i.get("created_at", "")}
                for i in resp.json()][:limit]

    def list_pull_requests(self, repo_url: str, state: str = "open",
                           limit: int = 30) -> list[dict]:
        """GitLab calls these merge requests; the shape matches GitHub's
        list_pull_requests so chat/flow callers don't need to know which."""
        project = self._project(repo_url)
        gl_state = {"open": "opened"}.get(state, state)
        resp = httpx.get(f"{self.api}/projects/{project}/merge_requests",
                         headers=self._headers(),
                         params={"state": gl_state, "per_page": min(limit, 100)}, timeout=30)
        resp.raise_for_status()
        return [{"number": m["iid"], "title": m.get("title", ""),
                 "state": m.get("state", ""), "url": m.get("web_url", ""),
                 "author": (m.get("author") or {}).get("username", ""),
                 "head": m.get("source_branch", ""), "base": m.get("target_branch", ""),
                 "draft": m.get("draft", False),
                 "created_at": m.get("created_at", "")} for m in resp.json()][:limit]

    def comment_on_issue(self, repo_url: str, number: int, body: str) -> dict:
        project = self._project(repo_url)
        resp = httpx.post(f"{self.api}/projects/{project}/issues/{number}/notes",
                          headers=self._headers(), json={"body": body}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"id": data.get("id"), "url": "", "number": number}

    def create_issue(self, repo_url: str, title: str, body: str,
                     labels: list[str] | None = None) -> dict:
        project = self._project(repo_url)
        payload: dict = {"title": title, "description": body}
        if labels:
            payload["labels"] = ",".join(labels)
        resp = httpx.post(f"{self.api}/projects/{project}/issues",
                          headers=self._headers(), json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"number": data["iid"], "url": data.get("web_url", ""),
                "title": data.get("title", "")}


@register_git_provider("bitbucket")
@connector(ConnectorManifest(
    id="bitbucket", kind="git", title="Bitbucket",
    capabilities=("create_pull_request", "repo_slug"), sdk_only=True))
class BitbucketProvider(GitProvider):
    name = "bitbucket"

    def __init__(self, settings=None, username: str = "", app_password: str = ""):
        self.token = app_password
        self.username = username
        self.api = "https://api.bitbucket.org/2.0"

    def repo_slug(self, repo_url: str) -> str:
        return _slug(repo_url)

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        slug = self.repo_slug(repo_url)
        resp = httpx.post(f"{self.api}/repositories/{slug}/pullrequests",
                          auth=(self.username, self.token),
                          json={"title": title, "description": body,
                                "source": {"branch": {"name": head_branch}},
                                "destination": {"branch": {"name": base_branch}}},
                          timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"url": data["links"]["html"]["href"], "number": data["id"]}


@register_git_provider("azure_devops")
@connector(ConnectorManifest(
    id="azure_devops", kind="git", title="Azure DevOps Repos",
    capabilities=("create_pull_request", "repo_slug"), sdk_only=True))
class AzureDevOpsProvider(GitProvider):
    name = "azure_devops"

    def __init__(self, settings=None, organization: str = "", project: str = "", pat: str = ""):
        self.token = pat
        self.organization = organization
        self.project = project

    def repo_slug(self, repo_url: str) -> str:
        return _slug(repo_url)

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        repo_name = self.repo_slug(repo_url).split("/")[-1]
        url = (f"https://dev.azure.com/{self.organization}/{self.project}"
               f"/_apis/git/repositories/{repo_name}/pullrequests?api-version=7.0")
        resp = httpx.post(url, auth=("", self.token),
                          json={"title": title, "description": body,
                                "sourceRefName": f"refs/heads/{head_branch}",
                                "targetRefName": f"refs/heads/{base_branch}"},
                          timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"url": data.get("url", ""), "number": data.get("pullRequestId")}
