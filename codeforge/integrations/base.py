"""Integration contracts: git providers, issue trackers, notifiers.

Each has a registry so deployments can plug in their own implementations
without touching core code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable


class GitProvider(ABC):
    name: str = "base"
    token: str = ""

    @abstractmethod
    def create_pull_request(self, repo_url: str, title: str, body: str,
                            head_branch: str, base_branch: str) -> dict:
        """Returns {url, number, ...}."""

    @abstractmethod
    def repo_slug(self, repo_url: str) -> str:
        """'https://github.com/org/repo.git' → 'org/repo'."""


class IssueTracker(ABC):
    name: str = "base"

    @abstractmethod
    def get_issue(self, key: str) -> dict:
        """Returns {key, title, description, status, url}."""

    def add_comment(self, key: str, body: str) -> dict:
        """Write-back (optional capability; full PM write-back lands in Phase 4)."""
        raise NotImplementedError(f"{self.name} does not support comments yet")


class Notifier(ABC):
    name: str = "base"

    @abstractmethod
    def notify(self, title: str, message: str, url: str = "") -> bool: ...


class DocConnector(ABC):
    """Pulls external documents (wiki pages, notes) into the knowledge stores.

    fetch() returns normalized pages: {external_id, title, content, url} —
    KnowledgeService.sync_documents upserts them by external_id, so re-syncing
    updates changed pages instead of duplicating them.
    """

    name: str = "base"

    @abstractmethod
    def fetch(self, **options) -> list[dict]: ...


_GIT: dict[str, Callable] = {}
_TRACKERS: dict[str, Callable] = {}
_NOTIFIERS: dict[str, Callable] = {}
_DOCS: dict[str, Callable] = {}


def register_git_provider(name: str):
    def deco(cls):
        _GIT[name] = cls
        return cls
    return deco


def register_issue_tracker(name: str):
    def deco(cls):
        _TRACKERS[name] = cls
        return cls
    return deco


def register_notifier(name: str):
    def deco(cls):
        _NOTIFIERS[name] = cls
        return cls
    return deco


def register_doc_connector(name: str):
    def deco(cls):
        _DOCS[name] = cls
        return cls
    return deco


def _load_builtins() -> None:
    import codeforge.integrations.doc_connectors   # noqa: F401
    import codeforge.integrations.git_providers    # noqa: F401
    import codeforge.integrations.issue_trackers   # noqa: F401
    import codeforge.integrations.notifiers        # noqa: F401


def create_git_provider(settings) -> GitProvider | None:
    _load_builtins()
    if settings.github_token:
        return _GIT["github"](settings=settings)
    if settings.gitlab_token:
        return _GIT["gitlab"](settings=settings)
    return None


def github_provider_for(settings):
    """GitHub provider for repo-scoped browsing (issues/PRs/labels/milestones/
    releases). Separate from create_git_provider: that picks ONE provider for
    PR creation, while browsing specifically needs GitHub regardless of which
    provider is active."""
    _load_builtins()
    if settings.github_token:
        return _GIT["github"](settings=settings)
    return None


def create_issue_tracker(settings) -> IssueTracker | None:
    _load_builtins()
    if settings.jira_base_url and settings.jira_api_token:
        return _TRACKERS["jira"](settings=settings)
    if settings.linear_api_key:
        return _TRACKERS["linear"](settings=settings)
    return None


def create_notifiers(settings) -> list[Notifier]:
    _load_builtins()
    out = []
    if settings.slack_webhook_url:
        out.append(_NOTIFIERS["slack"](settings=settings))
    if settings.teams_webhook_url:
        out.append(_NOTIFIERS["teams"](settings=settings))
    return out


def create_doc_connectors(settings) -> list[DocConnector]:
    _load_builtins()
    out = []
    if settings.confluence_base_url and settings.confluence_api_token:
        out.append(_DOCS["confluence"](settings=settings))
    if settings.notion_api_key:
        out.append(_DOCS["notion"](settings=settings))
    return out
