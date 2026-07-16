"""Connector health checks: one cheap, non-intrusive probe per connector.

Each probe verifies reachability + credentials with the smallest read the
service offers (never a write — notifiers' webhooks would post a visible
message, so they report "untestable" instead). Probes talk REST directly from
settings rather than through the adapter classes: a health check must work
even for connectors that are configured but not the active choice for their
kind.
"""

from __future__ import annotations

import time

import httpx

TIMEOUT = 10


def _get(url: str, headers: dict | None = None, auth=None) -> httpx.Response:
    return httpx.get(url, headers=headers or {}, auth=auth, timeout=TIMEOUT,
                     follow_redirects=True)


def _ok(detail: str) -> dict:
    return {"ok": True, "detail": detail}


def _fail(detail: str) -> dict:
    return {"ok": False, "detail": detail[:300]}


def _untestable(detail: str) -> dict:
    return {"ok": None, "detail": detail}


def _http_probe(fn) -> dict:
    try:
        return fn()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        hint = " — check the credentials" if code in (401, 403) else ""
        return _fail(f"HTTP {code}{hint}")
    except Exception as exc:  # noqa: BLE001 — DNS, refused, TLS, timeout
        return _fail(str(exc))


def _github(token: str) -> dict:
    def call():
        r = _get("https://api.github.com/user",
                 {"Authorization": f"Bearer {token}"})
        r.raise_for_status()
        return _ok(f"authenticated as {r.json().get('login', '?')}")
    return _http_probe(call)


def probe_connector(connector_id: str, s) -> dict:
    """Health-check one connector against the current Settings. Returns
    {ok: true|false|null, detail} — ok=null means no safe probe exists."""

    if connector_id == "github":
        if not s.github_token:
            return _fail("not configured: github_token is empty")
        return _github(s.github_token)

    if connector_id == "github_actions":
        if not s.github_token:
            return _fail("not configured: github_token is empty")
        return _github(s.github_token)

    if connector_id == "gitlab":
        if not s.gitlab_token:
            return _fail("not configured: gitlab_token is empty")
        def call():
            r = _get("https://gitlab.com/api/v4/user",
                     {"PRIVATE-TOKEN": s.gitlab_token})
            r.raise_for_status()
            return _ok(f"authenticated as {r.json().get('username', '?')}")
        return _http_probe(call)

    if connector_id == "jira":
        if not (s.jira_base_url and s.jira_email and s.jira_api_token):
            return _fail("not configured: jira_base_url / jira_email / "
                         "jira_api_token required")
        def call():
            r = _get(f"{s.jira_base_url.rstrip('/')}/rest/api/2/myself",
                     auth=(s.jira_email, s.jira_api_token))
            r.raise_for_status()
            return _ok(f"authenticated as {r.json().get('displayName', '?')}")
        return _http_probe(call)

    if connector_id == "linear":
        if not s.linear_api_key:
            return _fail("not configured: linear_api_key is empty")
        def call():
            r = httpx.post("https://api.linear.app/graphql",
                           headers={"Authorization": s.linear_api_key},
                           json={"query": "{ viewer { name } }"}, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            if data.get("errors"):
                return _fail(str(data["errors"][0].get("message", "GraphQL error")))
            return _ok(f"authenticated as "
                       f"{data['data']['viewer'].get('name', '?')}")
        return _http_probe(call)

    if connector_id == "azure_boards":
        if not (s.azure_boards_org_url and s.azure_boards_pat):
            return _fail("not configured: azure_boards_org_url / "
                         "azure_boards_pat required")
        def call():
            r = _get(f"{s.azure_boards_org_url.rstrip('/')}/_apis/projects"
                     f"?$top=1&api-version=7.0", auth=("", s.azure_boards_pat))
            r.raise_for_status()
            return _ok("organization reachable, PAT accepted")
        return _http_probe(call)

    if connector_id == "servicenow":
        if not (s.servicenow_instance_url and s.servicenow_username
                and s.servicenow_password):
            return _fail("not configured: servicenow_instance_url / "
                         "username / password required")
        def call():
            r = _get(f"{s.servicenow_instance_url.rstrip('/')}/api/now/table/"
                     f"incident?sysparm_limit=1",
                     auth=(s.servicenow_username, s.servicenow_password))
            r.raise_for_status()
            return _ok("instance reachable, credentials accepted")
        return _http_probe(call)

    if connector_id == "jenkins":
        if not s.jenkins_base_url:
            return _fail("not configured: jenkins_base_url is empty")
        def call():
            auth = ((s.jenkins_user, s.jenkins_api_token)
                    if s.jenkins_user else None)
            r = _get(f"{s.jenkins_base_url.rstrip('/')}/api/json", auth=auth)
            r.raise_for_status()
            return _ok("Jenkins reachable")
        return _http_probe(call)

    if connector_id == "confluence":
        if not (s.confluence_base_url and s.confluence_email
                and s.confluence_api_token):
            return _fail("not configured: confluence_base_url / email / "
                         "api_token required")
        def call():
            r = _get(f"{s.confluence_base_url.rstrip('/')}/wiki/rest/api/"
                     f"space?limit=1",
                     auth=(s.confluence_email, s.confluence_api_token))
            r.raise_for_status()
            return _ok("Confluence reachable, credentials accepted")
        return _http_probe(call)

    if connector_id == "notion":
        if not s.notion_api_key:
            return _fail("not configured: notion_api_key is empty")
        def call():
            r = _get("https://api.notion.com/v1/users/me",
                     {"Authorization": f"Bearer {s.notion_api_key}",
                      "Notion-Version": "2022-06-28"})
            r.raise_for_status()
            return _ok(f"authenticated as {r.json().get('name') or 'integration'}")
        return _http_probe(call)

    if connector_id in ("slack", "teams", "google_chat"):
        url = {"slack": s.slack_webhook_url, "teams": s.teams_webhook_url,
               "google_chat": s.google_chat_webhook_url}[connector_id]
        if not url:
            return _fail("not configured: webhook URL is empty")
        return _untestable("webhook configured — testing would post a "
                           "visible message; use a flow's notify shape")

    if connector_id == "email":
        if not s.smtp_host:
            return _fail("not configured: smtp_host is empty")
        def call():
            import socket
            with socket.create_connection(
                    (s.smtp_host, int(s.smtp_port or 587)), timeout=TIMEOUT):
                return _ok(f"SMTP {s.smtp_host}:{s.smtp_port or 587} reachable "
                           "(credentials not verified without sending)")
        return _http_probe(call)

    if connector_id == "local_docs":
        return _untestable("reads local files at sync time — nothing to probe")

    if connector_id in ("claude_code", "codex", "copilot"):
        if not s.bridge_url:
            return _fail("not configured: bridge_url is empty — run "
                         "`codeforge bridge` (or the VS Code Claude Bridge)")
        def call():
            r = _get(s.bridge_url)
            r.raise_for_status()
            info = r.json() if "json" in r.headers.get(
                "content-type", "application/json") else {}
            if connector_id == "claude_code":
                return _ok("bridge reachable — runs your local `claude` CLI "
                           "session (account login, no API key)")
            if connector_id == "codex":
                if info.get("codex_available") is False:
                    return _fail("bridge reachable but no codex CLI found — "
                                 "sign in via the ChatGPT VS Code extension "
                                 "or put `codex` on PATH")
                return _ok("codex CLI available through the bridge "
                           "(ChatGPT account login, no API key)")
            # copilot: the standalone bridge delegates to the VS Code
            # extension; only report ok when this bridge claims support.
            if info.get("copilot_available"):
                return _ok("Copilot CLI available through the bridge "
                           "(GitHub account login)")
            return _untestable("bridge reachable — Copilot runs through the "
                               "VS Code Claude Bridge extension; test it by "
                               "probing an agent that uses it")
        return _http_probe(call)

    return _untestable("no non-intrusive health check available")


def timed_probe(connector_id: str, settings) -> dict:
    start = time.time()
    result = probe_connector(connector_id, settings)
    result["latency_ms"] = round((time.time() - start) * 1000)
    result["connector"] = connector_id
    return result
