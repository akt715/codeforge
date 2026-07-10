# ADR 0007 — Security & governance core + deep observability (Phases 5–6)

Status: accepted · 2026-07-10

## Context

Phase 5 requires the platform be deployable into an org: identified callers,
an audit trail, and admin control over which capabilities are usable.
Phase 6 requires every run be traceable and costed. Both are cross-cutting,
so they land as thin layers over existing seams rather than new subsystems.

## Decision

**1. API keys with ordered roles** (`security.py`, `auth` storage purpose).
Keys are `cfk_…` bearer tokens stored **only as SHA-256 hashes** (the
plaintext appears once, in the create response). Roles order strictly:
`viewer < operator < admin`. Enforcement is a single dependency:
reads need viewer, mutations operator, and the admin surfaces
(`/api/settings`, `/api/keys`, `/api/policies`, `/api/audit`, connector
writes) admin. The legacy `auth_token` setting remains valid as an admin
credential. **With no credentials configured the API stays open** —
single-user dev mode; creating the first key flips enforcement on. SSO/OIDC
is a deferred layer in front of this, not a replacement.

**2. Org policies enforce at the seams** (`PolicyService`, one `org`
document): `disabled_connectors` filters the container's service getters
(a disabled tracker simply resolves to `None` → nodes report "not
configured") and the connector catalog; `disabled_node_types` fails a flow
run in the runner before the node executes. No per-node ACL matrix — two
lists cover the governance need the phase defined.

**3. Audit is middleware, not call sites** (`AuditLog`, `audit` purpose).
Every mutating `/api/*` request is recorded (actor from the auth layer,
method+path, status); approval-link resolutions record as actor
`approval-link`. Reads are not recorded. Bodies are never stored — no
secret can leak into the trail.

**4. Usage metering is a provider wrapper** (`usage.py`). `TrackedLLM`
wraps the platform provider, the chat provider, and every per-agent build,
so all completions are metered with zero changes elsewhere. Providers
return plain text (no vendor usage payloads over the bridge), so tokens are
estimated (~4 chars/token) and cost comes from an indicative $/Mtok
prefix table — directional, not billing-grade, and labeled as such in the
API. A contextvar labels calls with `flow:<run>:<node>` around node
execution, which is what makes `GET /api/flow-runs/{id}/trace` able to
attribute LLM calls/tokens/cost per node. Node executions also feed the
Prometheus/JSON metrics (`flow_nodes_executed_total`, per-type counters,
failures).

## Consequences

- Existing single-user deployments see zero friction until they mint a key.
- Usage aggregates are in-memory (ring buffer + totals): they reset on
  restart and traces say so; persisting to the `audit` purpose is a
  follow-up if billing-grade history is needed.
- The audit trail grows unbounded in the document store; a retention sweep
  belongs to the same follow-up.
