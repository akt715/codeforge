# ADR 0005 — Enterprise connector breadth: PM write-back, CI/CD gates, interactive approvals

Status: accepted · 2026-07-10

## Context

Phase 4 of the [ROADMAP](../ROADMAP.md): workflows must *drive* enterprise
systems, not just read them — update and transition tickets beyond Jira
comments, trigger and gate on real CI/CD runs, and let approvers resolve
flow gates from email/chat without opening the UI.

## Decision

**1. Write-back is part of the `IssueTracker` contract**
(`integrations/base.py`). The ABC gains `update_issue(key, fields)`,
`list_transitions(key)` and `transition_issue(key, transition, comment)` with
`NotImplementedError` defaults, so read-only trackers (Linear) stay valid.
Jira implements all three (transitions matched by name or id against the live
transition list); **Azure Boards** (work items via JSON-patch, transitions =
`System.State` writes) and **ServiceNow** (incidents via the Table API,
addressed by number, comments to `work_notes`) are new trackers. Normalized
field names (`title`, `description`) map per-tracker (`FIELD_MAP`), so one
flow definition works against any tracker. Nodes: `ticket_update`,
`ticket_transition`.

**2. CI/CD is a first-class connector kind** (`integrations/cicd.py`).
`CICDProvider.trigger(pipeline, ref, inputs, repo_url)` +
`run_status(run_id, repo_url)`; the status dict's `result` field is `""`
while running and `success`/`failure`/… once finished — exactly what flow
edge `when` labels match, so the *gate* is the existing branching mechanism,
not new engine machinery. GitHub Actions (workflow-dispatch; the created run
is found by polling since dispatch returns 204) and Jenkins (queue-item →
build-number resolution, run ids `job#build`) ship built-in. Nodes:
`ci_trigger`, `ci_wait` (poll with timeout; `trigger → wait → when=success/
failure` is the canonical build gate).

**3. Interactive approvals are signed links, not sessions**
(`approvals.py`, `GET /api/approvals/{token}`). A token is an
HMAC-SHA256-signed `{run_id, node_id, exp}` (default 7-day TTL); the link is
the whole credential, deliberately *outside* the API auth dependency. It
binds to one gate of one run: after that gate resolves, replay shows
"already resolved". The key is `approval_secret` or an auto-generated secret
persisted at `<data_dir>/approval.secret` (0600) so links survive restarts.
On `flow.awaiting_approval` the container fans out
`Notifier.notify_approval(title, msg, approve_url, reject_url)` — a new
base method whose default appends the links as text (Slack/Teams work
unchanged), while **email** (SMTP, HTML buttons) and **Google Chat**
(cardsV2 buttons) override it with native buttons. Links are built from
`public_base_url` (default `http://localhost:<api_port>`).

## Consequences

- One flow template gates on any tracker/CI combination; swapping Jira →
  Azure Boards is a Settings change, not a flow edit.
- Approval links are bearer credentials: anyone holding the link can resolve
  that one gate. Scope is a single gate + TTL; org-level RBAC/audit arrives
  in Phase 5.
- GitHub Actions run discovery after dispatch is eventually consistent; the
  trigger node may return `run_id=""` with a note if the run is not visible
  within 30s (rare; `ci_wait` then fails fast rather than hanging).
- Suite: 16 new tests in `tests/test_phase4.py`, all offline.
