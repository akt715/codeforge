"""Issue tracker adapters: Jira, Azure Boards, ServiceNow, and Linear.
Reads hydrate 'Fix ticket ABC-123' goals with the real ticket text before
planning; writes (comment / update / transition) let flows drive the tracker
— the PM write-back surface of Phase 4."""

from __future__ import annotations

import httpx

from codeforge.integrations.base import IssueTracker, register_issue_tracker
from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector


@register_issue_tracker("jira")
@connector(ConnectorManifest(
    id="jira", kind="issues", title="Jira",
    capabilities=("get_issue", "add_comment", "update_issue",
                  "list_transitions", "transition_issue"),
    config=(ConfigField("jira_base_url"), ConfigField("jira_email"),
            ConfigField("jira_api_token", secret=True))))
class JiraTracker(IssueTracker):
    name = "jira"

    # normalized field names → Jira REST field names
    FIELD_MAP = {"title": "summary", "description": "description"}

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

    def update_issue(self, key: str, fields: dict) -> dict:
        payload = {self.FIELD_MAP.get(k, k): v for k, v in fields.items()}
        resp = httpx.put(f"{self.base}/rest/api/2/issue/{key}",
                         auth=self.auth, json={"fields": payload}, timeout=30)
        resp.raise_for_status()
        return {"key": key, "updated": sorted(payload)}

    def list_transitions(self, key: str) -> list[dict]:
        resp = httpx.get(f"{self.base}/rest/api/2/issue/{key}/transitions",
                         auth=self.auth, timeout=30)
        resp.raise_for_status()
        return [{"id": t["id"], "name": t["name"]}
                for t in resp.json().get("transitions", [])]

    def transition_issue(self, key: str, transition: str, comment: str = "") -> dict:
        wanted = transition.strip().lower()
        options = self.list_transitions(key)
        match = next((t for t in options
                      if t["name"].lower() == wanted or t["id"] == transition), None)
        if match is None:
            names = ", ".join(t["name"] for t in options) or "(none)"
            raise ValueError(f"no transition {transition!r} on {key}; available: {names}")
        body: dict = {"transition": {"id": match["id"]}}
        if comment:
            body["update"] = {"comment": [{"add": {"body": comment}}]}
        resp = httpx.post(f"{self.base}/rest/api/2/issue/{key}/transitions",
                          auth=self.auth, json=body, timeout=30)
        resp.raise_for_status()
        return {"key": key, "transition": match["name"]}


@register_issue_tracker("azure_boards")
@connector(ConnectorManifest(
    id="azure_boards", kind="issues", title="Azure Boards",
    capabilities=("get_issue", "add_comment", "update_issue",
                  "list_transitions", "transition_issue"),
    config=(ConfigField("azure_boards_org_url"),
            ConfigField("azure_boards_project"),
            ConfigField("azure_boards_pat", secret=True))))
class AzureBoardsTracker(IssueTracker):
    """Work items via the Azure DevOps REST API. Transitions are state-field
    writes (System.State) — Azure has no separate transition resource."""

    name = "azure_boards"
    FIELD_MAP = {"title": "System.Title", "description": "System.Description"}
    API = "api-version=7.0"

    def __init__(self, settings=None):
        self.base = settings.azure_boards_org_url.rstrip("/")
        self.project = settings.azure_boards_project
        self.auth = ("", settings.azure_boards_pat)

    def _item_url(self, key: str) -> str:
        return f"{self.base}/{self.project}/_apis/wit/workitems/{key}"

    def get_issue(self, key: str) -> dict:
        resp = httpx.get(f"{self._item_url(key)}?{self.API}", auth=self.auth, timeout=30)
        resp.raise_for_status()
        fields = resp.json().get("fields", {})
        return {"key": str(key), "title": fields.get("System.Title", ""),
                "description": fields.get("System.Description") or "",
                "status": fields.get("System.State", ""),
                "url": f"{self.base}/{self.project}/_workitems/edit/{key}"}

    def add_comment(self, key: str, body: str) -> dict:
        resp = httpx.post(
            f"{self.base}/{self.project}/_apis/wit/workItems/{key}/comments"
            f"?api-version=7.0-preview.3",
            auth=self.auth, json={"text": body}, timeout=30)
        resp.raise_for_status()
        return {"id": str(resp.json().get("id", "")), "key": str(key)}

    def _patch(self, key: str, ops: list[dict]) -> dict:
        resp = httpx.patch(f"{self._item_url(key)}?{self.API}", auth=self.auth,
                           headers={"Content-Type": "application/json-patch+json"},
                           json=ops, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def update_issue(self, key: str, fields: dict) -> dict:
        ops = [{"op": "add", "path": f"/fields/{self.FIELD_MAP.get(k, k)}", "value": v}
               for k, v in fields.items()]
        self._patch(key, ops)
        return {"key": str(key), "updated": sorted(fields)}

    def list_transitions(self, key: str) -> list[dict]:
        # allowed values for System.State on this item's work-item type
        resp = httpx.get(f"{self._item_url(key)}?$expand=fields&{self.API}",
                         auth=self.auth, timeout=30)
        resp.raise_for_status()
        current = resp.json().get("fields", {}).get("System.State", "")
        states = ("New", "Active", "Resolved", "Closed", "Removed")
        return [{"id": s, "name": s} for s in states if s != current]

    def transition_issue(self, key: str, transition: str, comment: str = "") -> dict:
        self._patch(key, [{"op": "add", "path": "/fields/System.State",
                           "value": transition}])
        if comment:
            self.add_comment(key, comment)
        return {"key": str(key), "transition": transition}


@register_issue_tracker("servicenow")
@connector(ConnectorManifest(
    id="servicenow", kind="issues", title="ServiceNow",
    capabilities=("get_issue", "add_comment", "update_issue",
                  "transition_issue"),
    config=(ConfigField("servicenow_instance_url"),
            ConfigField("servicenow_username"),
            ConfigField("servicenow_password", secret=True))))
class ServiceNowTracker(IssueTracker):
    """Incidents via the ServiceNow Table API, addressed by number
    (INC0010001). Transitions set the `state` field; comments go to
    `work_notes`."""

    name = "servicenow"
    FIELD_MAP = {"title": "short_description", "description": "description"}
    STATES = {"new": "1", "in progress": "2", "on hold": "3",
              "resolved": "6", "closed": "7", "cancelled": "8"}

    def __init__(self, settings=None):
        self.base = settings.servicenow_instance_url.rstrip("/")
        self.auth = (settings.servicenow_username, settings.servicenow_password)
        self.table = f"{self.base}/api/now/table/incident"

    def _record(self, number: str) -> dict:
        resp = httpx.get(self.table, auth=self.auth,
                         params={"number": number, "sysparm_limit": 1}, timeout=30)
        resp.raise_for_status()
        rows = resp.json().get("result", [])
        if not rows:
            raise KeyError(f"ServiceNow incident {number} not found")
        return rows[0]

    def get_issue(self, key: str) -> dict:
        rec = self._record(key)
        return {"key": rec.get("number", key),
                "title": rec.get("short_description", ""),
                "description": rec.get("description") or "",
                "status": rec.get("state", ""),
                "url": f"{self.base}/nav_to.do?uri=incident.do%3Fsys_id%3D{rec.get('sys_id', '')}"}

    def _patch(self, key: str, fields: dict) -> dict:
        rec = self._record(key)
        resp = httpx.patch(f"{self.table}/{rec['sys_id']}", auth=self.auth,
                           json=fields, timeout=30)
        resp.raise_for_status()
        return resp.json().get("result", {})

    def add_comment(self, key: str, body: str) -> dict:
        self._patch(key, {"work_notes": body})
        return {"id": "", "key": key}

    def update_issue(self, key: str, fields: dict) -> dict:
        payload = {self.FIELD_MAP.get(k, k): v for k, v in fields.items()}
        self._patch(key, payload)
        return {"key": key, "updated": sorted(payload)}

    def transition_issue(self, key: str, transition: str, comment: str = "") -> dict:
        state = self.STATES.get(transition.strip().lower(), transition)
        fields = {"state": state}
        if comment:
            fields["work_notes"] = comment
        self._patch(key, fields)
        return {"key": key, "transition": transition}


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
