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

    def comment_on_issue(self, repo_url: str, number: int, body: str) -> dict:
        """Write-back: post a comment on an issue or PR. Optional capability."""
        raise NotImplementedError(f"{self.name} does not support comments yet")

    def create_issue(self, repo_url: str, title: str, body: str,
                     labels: list[str] | None = None) -> dict:
        """Write-back: file a new issue. Optional capability."""
        raise NotImplementedError(f"{self.name} does not support creating issues yet")


class IssueTracker(ABC):
    name: str = "base"

    @abstractmethod
    def get_issue(self, key: str) -> dict:
        """Returns {key, title, description, status, url}."""

    def list_issues(self, project: str = "", assignee: str = "",
                    status: str = "", limit: int = 30) -> list[dict]:
        """Lists tickets on a board/project and/or assigned to a person —
        [{key, title, status, url, assignee}]. `project` is a board/project
        key (Jira project key, Azure Boards project, Linear team key);
        `assignee` is whatever identifier the tracker's API takes (Jira/
        ServiceNow: email or username; Linear: display name substring).
        Every filter is optional — no filters at all means "recent tickets
        across everything visible to this token", same shape as GitHub's
        list_issues. Optional capability."""
        raise NotImplementedError(f"{self.name} does not support listing tickets yet")

    def list_boards(self) -> list[dict]:
        """Boards/projects/teams this token can see — [{key, name}]. Lets a
        caller discover the right `project` value for list_issues instead of
        guessing a key. Optional capability (e.g. ServiceNow has no board/
        project grouping — incidents are flat)."""
        raise NotImplementedError(f"{self.name} does not support listing boards")

    def add_comment(self, key: str, body: str) -> dict:
        """Write-back (optional capability)."""
        raise NotImplementedError(f"{self.name} does not support comments yet")

    def update_issue(self, key: str, fields: dict) -> dict:
        """Updates issue fields (title/description/...). Optional capability."""
        raise NotImplementedError(f"{self.name} does not support updates yet")

    def list_transitions(self, key: str) -> list[dict]:
        """Available status transitions: [{id, name}]. Optional capability."""
        raise NotImplementedError(f"{self.name} does not support transitions yet")

    def transition_issue(self, key: str, transition: str, comment: str = "") -> dict:
        """Moves the issue to a new status (by transition/state name or id).
        Optional capability."""
        raise NotImplementedError(f"{self.name} does not support transitions yet")


class Notifier(ABC):
    name: str = "base"
    # Why the last notify() returned False (SMTP reply, HTTP status, …).
    # Surfaced by the flow `notify` node so a failed send is diagnosable from
    # the run instead of only from a server-log warning.
    last_error: str = ""

    @abstractmethod
    def notify(self, title: str, message: str, url: str = "") -> bool: ...

    def notify_approval(self, title: str, message: str, approve_url: str,
                        reject_url: str, details_url: str = "") -> bool:
        """Interactive approval request. Channels with native buttons override
        this; everyone else gets the links appended to a plain notification."""
        body = (f"{message}\n\nApprove: {approve_url}\nReject: {reject_url}")
        return self.notify(title, body, url=details_url)


class CICDProvider(ABC):
    """Triggers and monitors CI/CD pipelines so flows can gate on real builds.

    `run_status` must return {run_id, status, url, result} where `result` is
    "" while running and "success"/"failure"/... once finished — flows branch
    on it via edge `when` labels.
    """

    name: str = "base"

    @abstractmethod
    def trigger(self, pipeline: str, ref: str = "", inputs: dict | None = None,
                repo_url: str = "") -> dict:
        """Starts a pipeline; returns {run_id, url, status}."""

    @abstractmethod
    def run_status(self, run_id: str, repo_url: str = "") -> dict:
        """Returns {run_id, status, url, result}."""


class DocConnector(ABC):
    """Pulls external documents (wiki pages, notes) into the knowledge stores.

    fetch() returns normalized pages: {external_id, title, content, url} —
    KnowledgeService.sync_documents upserts them by external_id, so re-syncing
    updates changed pages instead of duplicating them.
    """

    name: str = "base"

    @abstractmethod
    def fetch(self, **options) -> list[dict]: ...

    def publish_page(self, title: str, body: str, space: str = "",
                     page_id: str = "") -> dict:
        """Write-back: create a page (space given, no page_id) or update one
        (page_id given). Optional capability — returns {id, url, title}."""
        raise NotImplementedError(f"{self.name} does not support publishing yet")


_GIT: dict[str, Callable] = {}
_TRACKERS: dict[str, Callable] = {}
_NOTIFIERS: dict[str, Callable] = {}
_DOCS: dict[str, Callable] = {}
_CICD: dict[str, Callable] = {}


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


def register_cicd_provider(name: str):
    def deco(cls):
        _CICD[name] = cls
        return cls
    return deco


def _load_builtins() -> None:
    import codeforge.integrations.agent_clis       # noqa: F401
    import codeforge.integrations.cicd             # noqa: F401
    import codeforge.integrations.doc_connectors   # noqa: F401
    import codeforge.integrations.gcp              # noqa: F401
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


def gitlab_provider_for(settings):
    """GitLab counterpart to github_provider_for: lets a GitHub-primary
    deployment (create_git_provider picks GitHub when both tokens are set)
    still browse/comment on GitLab-hosted repos from chat, instead of GitLab
    access silently disappearing whenever a GitHub token is also configured."""
    _load_builtins()
    if settings.gitlab_token:
        return _GIT["gitlab"](settings=settings)
    return None


def create_issue_tracker(settings) -> IssueTracker | None:
    _load_builtins()
    if settings.jira_base_url and settings.jira_api_token:
        return _TRACKERS["jira"](settings=settings)
    if settings.azure_boards_org_url and settings.azure_boards_pat:
        return _TRACKERS["azure_boards"](settings=settings)
    if settings.servicenow_instance_url and settings.servicenow_password:
        return _TRACKERS["servicenow"](settings=settings)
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
    if settings.google_chat_webhook_url:
        out.append(_NOTIFIERS["google_chat"](settings=settings))
    if settings.smtp_host and settings.smtp_to:
        out.append(_NOTIFIERS["email"](settings=settings))
    return out


def create_cicd_provider(settings) -> CICDProvider | None:
    _load_builtins()
    # Jenkins first: configuring it is an explicit opt-in, while a GitHub
    # token is usually present anyway for PR creation.
    if settings.jenkins_base_url and settings.jenkins_api_token:
        return _CICD["jenkins"](settings=settings)
    if settings.github_token:
        return _CICD["github_actions"](settings=settings)
    return None


def create_doc_connectors(settings) -> list[DocConnector]:
    _load_builtins()
    from codeforge.integrations.doc_connectors import gdrive_configured, sharepoint_configured
    out = []
    if settings.confluence_base_url and settings.confluence_api_token:
        out.append(_DOCS["confluence"](settings=settings))
    if settings.notion_api_key:
        out.append(_DOCS["notion"](settings=settings))
    # Via the shared predicate, not `google_drive_access_token`: gating on the
    # static token alone meant a Drive configured with the refresh-token trio —
    # the shape the docs recommend, and the only one that survives a long sync —
    # silently produced no connector at all.
    if gdrive_configured(settings):
        out.append(_DOCS["google_drive"](settings=settings))
    if sharepoint_configured(settings):
        out.append(_DOCS["sharepoint"](settings=settings))
    return out
