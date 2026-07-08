"""Issue tracker adapters: Jira and Linear. Used to hydrate 'Fix ticket
ABC-123' goals with the real ticket text before planning."""

from __future__ import annotations

import httpx

from codeforge.integrations.base import IssueTracker, register_issue_tracker
from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector


@register_issue_tracker("jira")
@connector(ConnectorManifest(
    id="jira", kind="issues", title="Jira",
    capabilities=("get_issue", "add_comment"),
    config=(ConfigField("jira_base_url"), ConfigField("jira_email"),
            ConfigField("jira_api_token", secret=True))))
class JiraTracker(IssueTracker):
    name = "jira"

    def __init__(self, settings=None):
        self.base = settings.jira_base_url.rstrip("/")
        self.auth = (settings.jira_email, settings.jira_api_token)

    def get_issue(self, key: str) -> dict:
        resp = httpx.get(f"{self.base}/rest/api/2/issue/{key}", auth=self.auth, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        fields = data.get("fields", {})
        return {"key": key, "title": fields.get("summary", ""),
                "description": fields.get("description") or "",
                "status": (fields.get("status") or {}).get("name", ""),
                "url": f"{self.base}/browse/{key}"}

    def add_comment(self, key: str, body: str) -> dict:
        resp = httpx.post(f"{self.base}/rest/api/2/issue/{key}/comment",
                          auth=self.auth, json={"body": body}, timeout=30)
        resp.raise_for_status()
        return {"id": resp.json().get("id", ""), "key": key}


@register_issue_tracker("linear")
@connector(ConnectorManifest(
    id="linear", kind="issues", title="Linear",
    capabilities=("get_issue",),
    config=(ConfigField("linear_api_key", secret=True),)))
class LinearTracker(IssueTracker):
    name = "linear"

    def __init__(self, settings=None):
        self.api_key = settings.linear_api_key

    def get_issue(self, key: str) -> dict:
        query = """query($id: String!) { issue(id: $id) {
                     identifier title description url state { name } } }"""
        resp = httpx.post("https://api.linear.app/graphql",
                          headers={"Authorization": self.api_key},
                          json={"query": query, "variables": {"id": key}}, timeout=30)
        resp.raise_for_status()
        issue = resp.json()["data"]["issue"]
        return {"key": issue["identifier"], "title": issue["title"],
                "description": issue.get("description") or "",
                "status": issue["state"]["name"], "url": issue["url"]}
