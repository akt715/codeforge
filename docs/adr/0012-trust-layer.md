# ADR 0012 — The trust layer

Status: accepted · Date: 2026-09-27

## Context

CodeForge's workflow puts a human at every consequential step: plan → diff → PR. The
gates were real, but the person at them was asked to approve a change while being
shown little more than the change itself — and afterwards nothing anyone outside the
room could check said the gates had been passed properly.

Every coding agent now ships a reviewer model and a "request review" step. None of
them answer the four questions a careful approver asks, or give an auditor anything
they can verify:

1. **What can this change break?** A diff shows what changed, not what depends on it.
2. **Would another model agree?** A reviewer from the same vendor as the author shares
   its blind spots; a single review hides how uncertain it was.
3. **Does the reviewer catch real bugs — in our code?** Benchmarks measure other
   people's code. Nobody measures the reviewer on the codebase it is reviewing.
4. **Can we prove what happened?** "The agent wrote it and a human approved it" is a
   claim. EU AI Act Art. 14 (human oversight) and Art. 12 (record keeping), SOC 2 and
   ISO 42001 all want evidence.

These were features F1, F3 and F4 in `docs/COMPETITIVE-DIFFERENTIATION.md`. They share
one property that makes them durable differentiation: a model vendor structurally
cannot offer them neutrally (a jury that routes work to competitors, a benchmark that
may rank a competitor's model first, evidence verifiable without the vendor).

## Decisions

The trust layer is a package, `codeforge/trust/`, with five pieces. Each is advisory
where it can be (a trust feature must never be the reason a workflow fails) and
enforced only where an operator explicitly asks for enforcement.

### 1. Blast radius (`trust/impact.py`)

Reach of a change, read off the persistent code graph — no model call, milliseconds
once the per-repo file graph is warm (cached, invalidated on re-index). Reverse BFS
over dependency edges gives rings (hops), covering tests, dependents; git gives churn
and owners; PageRank gives centrality. A risk score 0–100 is a weighted sum of six
bounded factors (reach, centrality, test gap, churn, size, public-API callers), always
reported *with its reasons*. Recorded at the plan gate (files the plan names) and the
diff gate (exact changed lines → changed symbols → their callers). The reviewer prompt
receives the rendered blast radius, so it checks the callers too.

Graph accuracy became a correctness requirement, and fixing it was part of this work:
name-matched references invented dependencies (`import time` resolved to a class
attribute called `time`; `Path(...)` to a nested function `path` via case-insensitive
LIKE; TypeScript calls resolved into Python). The linker now resolves per referrer,
never across language families, with module-aware Python imports and path-aware JS
imports; `resolve_qualified` uses case-sensitive GLOB; the JS parser no longer puts a
declaration on the blank line above it.

### 2. Review jury (`trust/jury.py`)

The same diff reviewed by several models — `provider:model[=label]` entries in
`jury_jurors`, mixing hosted APIs, account-login CLIs and local open-weights models.
Findings are clustered across jurors (same file, lines within ±3, or similar text) and
every cluster keeps all its members. The output leads with *agreement*: a consensus
finding, a majority finding, or a **disputed** one — high/medium severity raised by a
minority. Disputes are the point; nothing is averaged away. Vendor diversity is counted
by model family (`claude_local` and `anthropic` are one family).

A juror that cannot be built (no key) or fails is reported and excluded from the vote,
never counted as an approval; an unreadable review is an abstention (the single
reviewer now also fails *closed* — it used to default to "approve"). A jury is pinned
to the SHA-256 of the diff it judged and shows as stale if the diff moves.
`jury_auto` convenes one at every diff gate.

### 3. Reviewer canary (`trust/mutations.py`, `trust/canary.py`)

Mutation testing, pointed at the reviewer instead of the test suite. Functions are
sampled from the indexed repository (production code only), and one of eleven bug
classes is planted in each — boundary (`<`↔`<=`), inverted comparison, `and`↔`or`,
dropped negation, wrong arithmetic, loop bound off by one, deleted guard clause,
swapped arguments, swallowed exception, missing `await`, flipped flag. Python mutations
are AST-located and re-parsed; JS/TS mutations swap tokens between operands on code
lines that carry no string or comment.

A bare one-line mutation points at itself, so each is hidden inside a genuinely
behaviour-preserving **cover**: a local-variable rename (verified by mapping the new
name back and comparing ASTs), a docstring, or a JSDoc line. Covers alone are the
**controls**. Reviewers are told only "readability pass, no behaviour change
intended" — exactly how an agent's refactor would be presented.

A canary counts as *caught* only with an objection at the planted line (±3) — a
request-changes verdict or a medium/high finding there; objecting elsewhere is a
"lucky flag". Each model gets a catch rate and a false-alarm rate with Wilson
intervals and a **trust score** = balanced accuracy (50 = coin flip; approve-everything
lands at 50, object-everywhere-without-localising lands at 0). A per-operator breakdown
names each model's blind spots. Nothing is written to the repository.

### 4. Evidence packs (`trust/evidence.py`, `trust/ed25519.py`)

A pack records the request, plan, the diff and its hash, validation, the review, the
jury, the blast radius at both gates, **which model did each step** (recorded per step,
because the platform model can change mid-workflow), and every gate decision with the
approver's identity and role — automated approvals are labelled as automation, never
passed off as a person.

* **Signed with Ed25519** over a documented canonical JSON form, so any language's
  standard library can verify it. The key is created on first use at
  `<data_dir>/evidence.ed25519` (0600); the public key is published un-gated at
  `GET /api/evidence/public-key`. Verification is offline:
  `codeforge evidence verify pack.json --key <public key>`. The pure-Python signer is
  RFC 8032's reference algorithm, checked against the RFC test vectors and against
  `cryptography` (used automatically when installed).
* **Hash-chained ledger** (`evidence_ledger`): each entry's hash covers the previous
  entry's hash and the pack's payload hash, so deleting or editing any past pack breaks
  every link after it; `verify_ledger` names the first broken entry.
* **Issued at the moment of truth**: automatically when a workflow ends, and when its
  PR is opened. A later database edit produces a *new* pack that disagrees with the
  ledgered one; it cannot rewrite history. Unchanged workflows reuse their last pack.
* Every PR CodeForge opens carries a **trust report** — blast radius, jury verdict,
  approvals, models, and the pack/diff hashes — so reviewers on the forge see it.

### 5. Risk-adaptive gates (`trust/gates.py`)

Off by default. When on, a change whose blast-radius risk reaches the threshold must,
at the diff and PR gates: have a jury that judged this exact diff (convened
automatically; overriding a jury that asked for changes needs a written justification,
which the evidence pack signs), be approved by a role ≥ `min_role`, by someone other
than the plan's approver, and never by automation — a flow's `auto_approve` waits for a
person instead. Enforced server-side in `WorkflowEngine._approve`; the UI shows the
checklist. Low-risk changes are untouched.

## Surfaces

* UI: **Trust Center** (`#/trust/<tab>`: overview, blast radius what-if, canary,
  evidence verification, jury & gate settings) plus blast radius, jury panel, gate
  checklist and evidence actions on every code change.
* API: `/api/trust/*`, `/api/evidence/*`, `/api/workflows/{id}/{impact,jury,evidence,
  gate-check,decisions}`, `/api/repos/{id}/impact`, `PUT /api/settings/trust`,
  `PUT /api/policies/gates`.
* SDK (Python in-process + HTTP, TypeScript): `impact`, `convene_jury`, `evidence`,
  `verify_evidence`, `run_canary`.

## Consequences

* Review cost scales with jury size (one full-diff call per juror); canary cost is
  trials × jurors. Both are opt-in and priced in the UI before they run.
* The `mock` provider gained a `strict` reviewer persona so juries and canaries can be
  demonstrated and tested offline with a reviewer that disagrees. Its scores are the
  two ways a reviewer can be useless, and the UI says so.
* The evidence key must be backed up with the database. Losing it does not invalidate
  old packs (they carry their public key), but "is this *our* key" then has to be
  answered from the published fingerprint.
* HMAC was rejected for evidence: the verifier would need the secret.
* Blast radius is only as good as the code graph; languages without a parser show new
  files as having no dependents, which is reported as coverage, not hidden.
