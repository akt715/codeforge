"""Connector health checks: POST /api/connectors/{id}/test."""

from __future__ import annotations

import httpx

from codeforge.integrations import health


def test_unknown_connector_404(client):
    assert client.post("/api/connectors/nope/test").status_code == 404


def test_unconfigured_connector_reports_clearly(client):
    out = client.post("/api/connectors/github/test").json()
    assert out["ok"] is False and "not configured" in out["detail"]
    assert out["connector"] == "github" and "latency_ms" in out


def test_webhook_connectors_are_untestable_not_failing(client, container):
    container.reconfigure_connectors(slack_webhook_url="https://hooks.slack.com/x")
    out = client.post("/api/connectors/slack/test").json()
    assert out["ok"] is None and "visible message" in out["detail"]


def test_configured_github_probe_hits_user_endpoint(client, container, monkeypatch):
    container.reconfigure_connectors(github_token="ghp_test")
    seen = {}

    def fake_get(url, headers=None, auth=None, timeout=None, follow_redirects=None):
        seen["url"], seen["headers"] = url, headers or {}
        return httpx.Response(200, json={"login": "octocat"},
                              request=httpx.Request("GET", url))

    monkeypatch.setattr(health.httpx, "get", fake_get)
    out = client.post("/api/connectors/github/test").json()
    assert out["ok"] is True and "octocat" in out["detail"]
    assert seen["url"] == "https://api.github.com/user"
    assert seen["headers"]["Authorization"] == "Bearer ghp_test"


def test_auth_failure_surfaces_credential_hint(client, container, monkeypatch):
    container.reconfigure_connectors(github_token="ghp_bad")

    def fake_get(url, headers=None, auth=None, timeout=None, follow_redirects=None):
        resp = httpx.Response(401, json={}, request=httpx.Request("GET", url))
        raise httpx.HTTPStatusError("401", request=resp.request, response=resp)

    monkeypatch.setattr(health.httpx, "get", fake_get)
    out = client.post("/api/connectors/github/test").json()
    assert out["ok"] is False and "401" in out["detail"] \
        and "credentials" in out["detail"]
