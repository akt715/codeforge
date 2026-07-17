"""GitLab support: GitLabProvider's issue/MR read+write methods, and chat
routing a repo to GitHub vs. GitLab by host. Offline — httpx is monkeypatched.
"""

from __future__ import annotations

import json

import httpx
import pytest

from codeforge.integrations.git_providers import GitHubProvider, GitLabProvider


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("error", request=None, response=self)


GL_ISSUES = [
    {"iid": 3, "title": "Crash on save", "state": "opened",
     "web_url": "https://gitlab.com/acme/demo/-/issues/3",
     "labels": ["bug"], "author": {"username": "bob"},
     "user_notes_count": 2, "created_at": "2026-01-01T00:00:00Z"},
]
GL_MRS = [
    {"iid": 9, "title": "Fix crash", "state": "opened",
     "web_url": "https://gitlab.com/acme/demo/-/merge_requests/9",
     "author": {"username": "bob"}, "source_branch": "fix-crash",
     "target_branch": "main", "draft": False, "created_at": "2026-01-02T00:00:00Z"},
]


# ---------------- GitLabProvider methods -----------------------------------

def test_gitlab_list_issues_normalizes_shape_and_state(monkeypatch):
    seen = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        seen["url"], seen["params"], seen["headers"] = url, params, headers
        return _FakeResponse(GL_ISSUES)

    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get", fake_get)
    gl = GitLabProvider(token="tok")
    issues = gl.list_issues("https://gitlab.com/acme/demo", state="open")
    assert issues == [{"number": 3, "title": "Crash on save", "state": "opened",
                       "url": "https://gitlab.com/acme/demo/-/issues/3",
                       "labels": ["bug"], "author": "bob", "comments": 2,
                       "created_at": "2026-01-01T00:00:00Z"}]
    assert seen["params"]["state"] == "opened"  # open -> opened
    assert seen["headers"] == {"PRIVATE-TOKEN": "tok"}
    assert "acme%2Fdemo" in seen["url"]


def test_gitlab_get_issue(monkeypatch):
    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get",
                        lambda url, **kw: _FakeResponse(GL_ISSUES[0]))
    gl = GitLabProvider(token="tok")
    out = gl.get_issue("https://gitlab.com/acme/demo", 3)
    assert out == {"key": "#3", "title": "Crash on save", "description": "",
                   "status": "opened",
                   "url": "https://gitlab.com/acme/demo/-/issues/3"}


def test_gitlab_list_pull_requests_maps_merge_requests(monkeypatch):
    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get",
                        lambda url, **kw: _FakeResponse(GL_MRS))
    gl = GitLabProvider(token="tok")
    prs = gl.list_pull_requests("https://gitlab.com/acme/demo")
    assert prs == [{"number": 9, "title": "Fix crash", "state": "opened",
                    "url": "https://gitlab.com/acme/demo/-/merge_requests/9",
                    "author": "bob", "head": "fix-crash", "base": "main",
                    "draft": False, "created_at": "2026-01-02T00:00:00Z"}]


def test_gitlab_comment_and_create_issue(monkeypatch):
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json))
        if url.endswith("/notes"):
            return _FakeResponse({"id": 55})
        return _FakeResponse({"iid": 11, "web_url": "https://gitlab.com/acme/demo/-/issues/11",
                              "title": "New bug"})

    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.post", fake_post)
    gl = GitLabProvider(token="tok")
    out = gl.comment_on_issue("https://gitlab.com/acme/demo", 3, "looking into it")
    assert out == {"id": 55, "url": "", "number": 3}
    assert calls[0][2] == {"body": "looking into it"}

    out = gl.create_issue("https://gitlab.com/acme/demo", "New bug", "steps",
                          labels=["bug", "p1"])
    assert out == {"number": 11, "url": "https://gitlab.com/acme/demo/-/issues/11",
                   "title": "New bug"}
    assert calls[1][2] == {"title": "New bug", "description": "steps", "labels": "bug,p1"}


# ---------------- chat routes by repo host ----------------------------------

@pytest.fixture
def gitlab_repo(container, indexed_repo, monkeypatch):
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://gitlab.com/acme/demo", indexed_repo))
    container.chat.get_gitlab = lambda: GitLabProvider(token="tok")
    container.chat.get_github = lambda: GitHubProvider(token="ignored")

    def fake_get(url, headers=None, params=None, timeout=None):
        assert "gitlab.com" in url  # never routed to the GitHub provider
        return _FakeResponse(GL_ISSUES)

    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.get", fake_get)
    return indexed_repo


def test_chat_routes_github_issues_to_gitlab_by_host(container, gitlab_repo):
    chat = container.chat
    out = json.loads(chat._run_tool(gitlab_repo, {"tool": "github_issues", "args": {}}))
    assert out[0]["number"] == 3 and out[0]["title"] == "Crash on save"


def test_chat_advertises_read_tools_for_gitlab_only_setup(container):
    chat = container.chat
    chat.get_github = lambda: None
    chat.get_gitlab = lambda: GitLabProvider(token="tok")
    prompt = chat._system_prompt()
    assert "github_issues" in prompt and "github_prs" in prompt


def test_chat_write_tool_stages_against_gitlab_repo(container, gitlab_repo, monkeypatch):
    chat = container.chat
    monkeypatch.setattr("codeforge.integrations.git_providers.httpx.post",
                        lambda *a, **kw: (_ for _ in ()).throw(
                            AssertionError("staging must never call the API")))
    out = json.loads(chat._run_tool(gitlab_repo, {"tool": "github_create_issue",
                                                   "args": {"title": "t", "body": "b"}},
                                     conversation_id="c1"))
    assert out["proposed"]
    pending = chat.list_pending("c1")
    assert pending[0]["payload"]["connector"] == "github"  # staged label; execution routes by host


def test_chat_neither_provider_configured_for_gitlab_host(container, indexed_repo):
    container.db.execute("UPDATE repos SET url=? WHERE id=?",
                         ("https://gitlab.com/acme/demo", indexed_repo))
    chat = container.chat
    chat.get_github = lambda: None
    chat.get_gitlab = lambda: None
    out = chat._run_tool(indexed_repo, {"tool": "github_issues", "args": {}})
    assert "not configured" in out
