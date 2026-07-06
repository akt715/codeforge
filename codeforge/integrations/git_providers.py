"""Git provider implementations. GitHub is fully implemented; GitLab,
Bitbucket, and Azure DevOps follow the same REST shape (create-PR only —
extend per docs/EXTENDING.md)."""

from __future__ import annotations

import re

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
    capabilities=("create_pull_request", "get_issue", "repo_slug"),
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

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        slug = self.repo_slug(repo_url)
        resp = httpx.post(f"{self.api}/repos/{slug}/pulls", headers=self._headers(),
                          json={"title": title, "body": body, "head": head_branch,
                                "base": base_branch}, timeout=30)
        if resp.status_code == 422 and "already exists" in resp.text:
            existing = httpx.get(f"{self.api}/repos/{slug}/pulls",
                                 headers=self._headers(),
                                 params={"head": f"{slug.split('/')[0]}:{head_branch}"},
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

    def create_pull_request(self, repo_url, title, body, head_branch, base_branch) -> dict:
        project = self.repo_slug(repo_url).replace("/", "%2F")
        resp = httpx.post(f"{self.api}/projects/{project}/merge_requests",
                          headers={"PRIVATE-TOKEN": self.token},
                          json={"title": title, "description": body,
                                "source_branch": head_branch, "target_branch": base_branch},
                          timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {"url": data["web_url"], "number": data["iid"]}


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
