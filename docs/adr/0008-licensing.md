# ADR 0008 — Commercial licensing & subscription model

Status: proposed · 2026-07-11

## Context

Phase 6 moves CodeForge from a developer project to a commercially
distributable product. We need a licensing model covering yearly
subscriptions, trials, developer and enterprise tiers, offline validation,
online activation, machine binding, and renewal — with protection against
casual piracy but **without** unnecessary complexity, and with a clean path
to a future SaaS offering.

Constraints that shape the design:

- CodeForge runs **on the customer's machine** (self-hosted server +
  browser UI). We cannot assume permanent internet access — enterprise
  networks are often egress-restricted.
- The product is Python + JS shipped as source-ish artifacts. Perfect
  copy protection is impossible and not worth pursuing; the goal is making
  honesty the path of least resistance ("casual piracy" protection).
- The license layer must not become a second product. One module, one
  signing key, one activation endpoint.

## Decision

**Signed license files (Ed25519), verified offline; a small activation
service for issuance and renewal.**

### 1. License artifact

A license is a JSON document signed with our private Ed25519 key:

```json
{
  "id": "lic_9f2c…",             // for revocation lists and support
  "edition": "developer",        // trial | developer | team | enterprise
  "licensee": "Jane Dev <jane@example.com>",
  "seats": 1,
  "machine": "mfp_a81b…",        // machine fingerprint hash; "" = unbound
  "issued_at": "2026-07-11",
  "expires_at": "2027-07-11",    // subscription period end
  "grace_days": 30,              // renew-window after expiry, product keeps working
  "features": ["flows", "agents", "connectors", "sso"]
}
```

- Verification needs only the **public key baked into the binary** —
  `nacl.signing.VerifyKey(...).verify(payload, sig)` — so validation is
  fully offline, deterministic, and testable.
- `expires_at` + `grace_days` implements yearly subscription + renewal:
  inside the grace window the product works and nags; past it, the product
  drops to read-only (view existing flows/runs; no new LLM work). We never
  brick access to the user's own data.
- Trial licenses are the same artifact with `edition: trial`, 14 days,
  machine-bound, issued self-service. No separate code path.
- Enterprise licenses set `machine: ""` (site license, no binding),
  higher/unlimited `seats`, and long `grace_days` — issued manually,
  works fully air-gapped forever within its term.

### 2. Activation & machine binding

- `codeforge activate <key>` (or the Settings → License page) POSTs the
  purchase key + machine fingerprint to `activate.codeforge.dev`; the
  service signs and returns the license file, which is stored at
  `<data_dir>/license.json`. That is the only required online moment.
- The machine fingerprint is a SHA-256 over stable host identifiers
  (platform machine-id / IOPlatformUUID, falling back to primary MAC),
  **hashed client-side** — the service never sees raw hardware IDs.
- Developer/team activations allow **2 fingerprints per seat** (laptop +
  desktop) before the service refuses, which is where casual sharing
  actually stops. Deactivation frees a slot; support can reset.
- Renewal = the service issues a new file with a later `expires_at`; the
  client polls the activation service at most once weekly **when online**
  and swaps the file silently. Offline installs renew by pasting a new
  file — same artifact, no special flow.

### 3. Enforcement inside the product

One module (`licensing.py`, ~150 lines): load file → verify signature →
check expiry/grace → check fingerprint (if bound) → expose
`License(edition, features, valid, days_left)` on the container.
Enforcement points, chosen to be few and meaningful:

- server startup logs + `GET /api/license` (Settings page banner, nag
  states: valid / renew-soon / grace / read-only);
- the LLM provider factory refuses new work in read-only state;
- feature flags gate edition-scoped surfaces (e.g. SSO, org policies →
  team/enterprise) at their existing API dependencies.

No license checks sprinkled through business logic, no phone-home
requirement at runtime, no obfuscation theater.

### 4. Anti-piracy stance

Ed25519 signatures make forging licenses computationally infeasible; the
activation service's fingerprint-slot limit stops key-sharing; a revocation
list (license `id`s) ships with product updates to invalidate leaked or
refunded keys. That is the proportionate ceiling: determined attackers can
patch the check out of any self-hosted product, and chasing them punishes
paying users. Updates + support are the durable incentive to stay licensed.

### 5. SaaS migration path

The license file's `edition`/`features`/`seats` map 1:1 onto subscription
plans. In SaaS mode the activation service becomes the billing-backed
entitlement service and `license.json` becomes a short-lived signed JWT
fetched at login — verification code, feature gates, and admin UI are
unchanged. Nothing in this design has to be discarded.

## Pricing / tier recommendation

| Edition    | Term         | Binding        | Intent                          |
|------------|--------------|----------------|---------------------------------|
| Trial      | 14 days      | 1 machine      | self-service evaluation         |
| Developer  | yearly       | 2 machines/seat| individuals, indie teams        |
| Team       | yearly       | 2 machines/seat| startups; unlocks SSO, policies |
| Enterprise | yearly       | unbound (site) | air-gapped OK, manual issuance  |

## Consequences

- Offline-first: a signed file plus a baked-in public key means zero
  runtime dependency on our infrastructure — the failure mode of the
  activation service being down is "new activations wait", never
  "customers' installs stop working".
- The only stateful service we must operate is small: issue, renew,
  deactivate, revoke. It can start as a single FastAPI app + Stripe
  webhooks.
- Read-only (not shutdown) on expiry keeps us defensible with enterprise
  procurement and avoids data-hostage complaints.
- Implementation is deliberately deferred until distribution (ADR-pending
  installer work) lands; this ADR fixes the contract so the Settings page,
  container, and CLI can grow against it.
