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
    capabilities=("get_issue", "list_issues", "list_boards", "add_comment",
                  "update_issue", "list_transitions", "transition_issue"),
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

    def list_boards(self) -> list[dict]:
        resp = httpx.get(f"{self.base}/rest/api/3/project/search",
                         auth=self.auth, params={"maxResults": 100}, timeout=30)
        resp.raise_for_status()
        return [{"key": p["key"], "name": p.get("name", p["key"])}
                for p in resp.json().get("values", [])]

    def list_issues(self, project: str = "", assignee: str = "",
                    status: str = "", limit: int = 30) -> list[dict]:
        # Atlassian retired GET /rest/api/2/search (410 Gone, confirmed
        # live 2026-07-18) in favor of POST /rest/api/3/search/jql —
        # different HTTP method, versioned path, and response is
        # cursor-paginated (nextPageToken) rather than startAt/total, though
        # a single page covers our limit (<=100) so pagination isn't needed.
        clauses = []
        if project:
            clauses.append(f'project = "{project}"')
        if assignee:
            clauses.append(f'assignee = "{assignee}"')
        if status:
            clauses.append(f'status = "{status}"')
        jql = " AND ".join(clauses) + " ORDER BY updated DESC" if clauses \
            else "ORDER BY updated DESC"
        resp = httpx.post(f"{self.base}/rest/api/3/search/jql", auth=self.auth,
                          json={"jql": jql, "maxResults": min(limit, 100),
                                "fields": ["summary", "status", "assignee"]}, timeout=30)
        resp.raise_for_status()
        out = []
        for issue in resp.json().get("issues", []):
            fields = issue.get("fields", {})
            out.append({"key": issue["key"], "title": fields.get("summary", ""),
                        "status": (fields.get("status") or {}).get("name", ""),
                        "url": f"{self.base}/browse/{issue['key']}",
                        "assignee": (fields.get("assignee") or {}).get(
                            "displayName", "") or (fields.get("assignee") or {}).get(
                            "emailAddress", "")})
        return out[:limit]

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
    capabilities=("get_issue", "list_issues", "list_boards", "add_comment",
                  "update_issue", "list_transitions", "transition_issue"),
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

    def list_boards(self) -> list[dict]:
        resp = httpx.get(f"{self.base}/_apis/projects?{self.API}",
                         auth=self.auth, timeout=30)
        resp.raise_for_status()
        return [{"key": p["name"], "name": p.get("name", "")}
                for p in resp.json().get("value", [])]

    def get_issue(self, key: str) -> dict:
        resp = httpx.get(f"{self._item_url(key)}?{self.API}", auth=self.auth, timeout=30)
        resp.raise_for_status()
        fields = resp.json().get("fields", {})
        return {"key": str(key), "title": fields.get("System.Title", ""),
                "description": fields.get("System.Description") or "",
                "status": fields.get("System.State", ""),
                "url": f"{self.base}/{self.project}/_workitems/edit/{key}"}

    def list_issues(self, project: str = "", assignee: str = "",
                    status: str = "", limit: int = 30) -> list[dict]:
        proj = project or self.project
        clauses = [f"[System.TeamProject] = '{proj}'"]
        if assignee:
            clauses.append(f"[System.AssignedTo] = '{assignee}'")
        if status:
            clauses.append(f"[System.State] = '{status}'")
        wiql = ("SELECT [System.Id] FROM WorkItems WHERE "
                + " AND ".join(clauses) + " ORDER BY [System.ChangedDate] DESC")
        resp = httpx.post(f"{self.base}/{proj}/_apis/wit/wiql?{self.API}",
                          auth=self.auth, json={"query": wiql}, timeout=30)
        resp.raise_for_status()
        ids = [str(r["id"]) for r in resp.json().get("workItems", [])[:limit]]
        if not ids:
            return []
        resp = httpx.get(f"{self.base}/_apis/wit/workitems?{self.API}",
                         auth=self.auth, params={"ids": ",".join(ids)}, timeout=30)
        resp.raise_for_status()
        out = []
        for item in resp.json().get("value", []):
            fields = item.get("fields", {})
            out.append({"key": str(item["id"]), "title": fields.get("System.Title", ""),
                       "status": fields.get("System.State", ""),
                       "url": f"{self.base}/{proj}/_workitems/edit/{item['id']}",
                       "assignee": (fields.get("System.AssignedTo") or {}).get(
                           "displayName", "")})
        return out[:limit]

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
    capabilities=("get_issue", "list_issues", "add_comment", "update_issue",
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

    def list_issues(self, project: str = "", assignee: str = "",
                    status: str = "", limit: int = 30) -> list[dict]:
        # ServiceNow incidents have no "project/board" grouping — `project`
        # is accepted for interface parity but has nothing to filter on here.
        query_parts = []
        if assignee:
            query_parts.append(f"assigned_toLIKE{assignee}")
        if status:
            state = self.STATES.get(status.strip().lower(), status)
            query_parts.append(f"state={state}")
        params = {"sysparm_limit": min(limit, 100),
                  "sysparm_order_by": "sys_updated_on", "sysparm_order": "desc"}
        if query_parts:
            params["sysparm_query"] = "^".join(query_parts)
        resp = httpx.get(self.table, auth=self.auth, params=params, timeout=30)
        resp.raise_for_status()
        out = []
        for rec in resp.json().get("result", [])[:limit]:
            assigned = rec.get("assigned_to")
            assigned_name = (assigned.get("display_value", "")
                             if isinstance(assigned, dict) else assigned) or ""
            out.append({"key": rec.get("number", ""),
                       "title": rec.get("short_description", ""),
                       "status": rec.get("state", ""),
                       "url": f"{self.base}/nav_to.do?uri=incident.do%3Fsys_id%3D"
                              f"{rec.get('sys_id', '')}",
                       "assignee": assigned_name})
        return out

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
    capabilities=("get_issue", "list_issues", "list_boards"),
    config=(ConfigField("linear_api_key", secret=True),)))
class LinearTracker(IssueTracker):
    name = "linear"

    def __init__(self, settings=None):
        self.api_key = settings.linear_api_key

    def list_boards(self) -> list[dict]:
        query = "query { teams(first: 100) { nodes { key name } } }"
        resp = httpx.post("https://api.linear.app/graphql",
                          headers={"Authorization": self.api_key},
                          json={"query": query}, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise ValueError(body["errors"][0].get("message", "Linear query error"))
        return [{"key": t["key"], "name": t.get("name", t["key"])}
                for t in body["data"]["teams"]["nodes"]]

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

    def list_issues(self, project: str = "", assignee: str = "",
                    status: str = "", limit: int = 30) -> list[dict]:
        # `project` = team key (e.g. "ENG"); `assignee` matches the
        # assignee's display name (Linear's filter API has no email lookup
        # without an extra user-search round trip).
        filters = []
        if project:
            filters.append('team: { key: { eq: $project } }')
        if assignee:
            filters.append('assignee: { name: { eqIgnoreCase: $assignee } }')
        if status:
            filters.append('state: { name: { eqIgnoreCase: $status } }')
        filter_block = f"filter: {{ {', '.join(filters)} }}" if filters else ""
        query = f"""query($project: String, $assignee: String, $status: String) {{
                     issues(first: {min(limit, 100)}, {filter_block}
                            orderBy: updatedAt) {{
                       nodes {{ identifier title url state {{ name }}
                                assignee {{ name }} }} }} }}"""
        resp = httpx.post("https://api.linear.app/graphql",
                          headers={"Authorization": self.api_key},
                          json={"query": query, "variables": {
                              "project": project or None, "assignee": assignee or None,
                              "status": status or None}}, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        if body.get("errors"):
            raise ValueError(body["errors"][0].get("message", "Linear query error"))
        nodes = body["data"]["issues"]["nodes"]
        return [{"key": n["identifier"], "title": n["title"],
                 "status": n["state"]["name"], "url": n["url"],
                 "assignee": (n.get("assignee") or {}).get("name", "")}
                for n in nodes]
