"""Adapters onto the systems of record: policy admin, CRM, claims, DMS.

Two things about this layer are load-bearing.

**Reads and writes are not symmetric.** `lookup_policy` and `find_duplicates`
are cheap, idempotent and run on every claim. `create_claim` writes to the
insurer's book of record and runs *once*, only behind a recorded human approval
(see `pipeline.commit`). They live on separate ABCs so that distinction is
visible in the type system rather than in a comment somebody skips.

**Failure is a first-class outcome.** A policy admin system that times out must
not be indistinguishable from a policy that does not exist: the first is an
`EnrichmentError` the pipeline retries and then parks as an exception for an
operator; the second is a `POLICY_NOT_FOUND` blocker on the claim. Conflating
them silently rejects valid claims during an outage, which is the expensive
kind of wrong.

The default implementations are in-memory and seeded from
`data/claims_seed.json`, so the whole module runs with no external systems at
all — the same offline-by-default stance as the mock LLM provider.
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, TypeVar

import httpx

from codeforge.claims.schemas import ExtractedDocument

log = logging.getLogger("codeforge.claims.enrichment")

_T = TypeVar("_T")


class EnrichmentError(RuntimeError):
    """A system of record could not be reached or refused the call.

    Carries an exception `code` so `pipeline._stage` can file it without
    re-deriving one from the message text.
    """

    def __init__(self, message: str, code: str = "API_FAILURE"):
        super().__init__(message)
        self.code = code


def call_with_retry(fn: Callable[[], _T], attempts: int = 3, base_delay: float = 0.0,
                    what: str = "enrichment call") -> _T:
    """Run `fn`, retrying transient failures, then raise `EnrichmentError`.

    `base_delay` defaults to 0 rather than a sleep: these adapters are called
    from inside `pipeline._stage`, which already owns the backoff policy and
    the settings knob for it. A second, hidden sleep here would make the
    pipeline's own retry timing a lie.
    """
    last: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            return fn()
        except EnrichmentError:
            raise
        except httpx.HTTPStatusError as exc:
            # 4xx is the remote saying "your request is wrong" — retrying an
            # unchanged request cannot fix that, and 429 is handled separately
            # by the pipeline as a rate limit.
            status = exc.response.status_code
            if 400 <= status < 500 and status != 429:
                raise EnrichmentError(f"{what} rejected with HTTP {status}") from exc
            last = exc
        except Exception as exc:                      # noqa: BLE001 — transport, timeouts, parsing
            last = exc
        if base_delay and attempt < attempts - 1:
            time.sleep(base_delay * (2 ** attempt))
    raise EnrichmentError(f"{what} failed after {attempts} attempts: {last}") from last


class PolicySystem(ABC):
    name: str = "base"

    @abstractmethod
    def lookup_policy(self, policy_number: str) -> dict | None:
        """The policy record, or None when the number is genuinely unknown.

        None means "not found". Anything else that went wrong must raise.
        """


class CustomerSystem(ABC):
    name: str = "base"

    @abstractmethod
    def lookup_customer(self, customer_id: str = "", email: str = "") -> dict | None:
        """Resolve by id or email — brokers supply one or the other."""


class ClaimsSystem(ABC):
    name: str = "base"

    @abstractmethod
    def find_duplicates(self, policy_number: str, incident_date: str,
                        incident_type: str) -> list[dict]:
        """Existing claims that look like the same loss."""

    @abstractmethod
    def create_claim(self, payload: dict) -> dict:
        """Write a claim to the book of record. **Gated** — only ever called
        from `pipeline.commit`, which refuses to run without a recorded human
        approval."""


class DocumentSystem(ABC):
    name: str = "base"

    @abstractmethod
    def store_document(self, claim_id: str, doc: ExtractedDocument) -> str:
        """File a document against a claim; returns the DMS reference."""


@dataclass
class EnrichmentServices:
    """The four systems of record as one injectable bundle.

    A bundle rather than four constructor arguments on the pipeline for the
    same reason `FlowServices` exists: the set grows (a fraud bureau, a
    sanctions list) and every addition would otherwise change the signature of
    everything between here and the composition root.
    """

    policy: PolicySystem
    customer: CustomerSystem
    claims: ClaimsSystem
    documents: DocumentSystem
    #: Retry budget applied inside the adapters themselves. Kept alongside them
    #: so a deployment pointing at a flaky on-prem mainframe can raise it
    #: without touching pipeline-level retry.
    attempts: int = 3
    duplicate_window_days: int = 30

    # The pipeline asks the bundle, not the systems behind it. Reaching through
    # (`enrichment.policy.lookup_policy`) meant any bundle that was not shaped
    # exactly like this dataclass — a facade over one CRM, a test double —
    # failed with an AttributeError filed as UNKNOWN, losing the
    # `EnrichmentError` code the contract says must survive to the exception row.
    def lookup_policy(self, policy_number: str) -> dict | None:
        return self.policy.lookup_policy(policy_number)

    def lookup_customer(self, customer_id: str = "", email: str = "") -> dict | None:
        return self.customer.lookup_customer(customer_id=customer_id, email=email)


# --------------------------------------------------------------------------
# seed data
# --------------------------------------------------------------------------

#: Used when `data/claims_seed.json` is absent. Deliberately tiny — the real
#: fixture lives in the JSON file — but complete enough that the module is
#: usable straight from a fresh checkout.
BUILTIN_POLICIES: list[dict] = [
    {"policy_number": "POL-000123", "customer_id": "CUS-9001", "coverage_type": "auto",
     "status": "active", "effective_date": "2025-01-01", "expiry_date": "2027-01-01",
     "coverage_limit": 50000.0, "deductible": 500.0,
     "insured_name": "Jordan Reyes", "email": "jordan@example.com"},
]


def load_seed(data_dir: Path | str | None = None) -> dict:
    """Read `data/claims_seed.json`, falling back to the built-in fixture.

    Looked up relative to the configured data dir first and the repository
    `data/` second, so a deployment can ship its own seed without editing code
    and a checkout works with no configuration at all.
    """
    candidates: list[Path] = []
    if data_dir:
        candidates.append(Path(data_dir) / "claims_seed.json")
    candidates.append(Path(__file__).resolve().parents[2] / "data" / "claims_seed.json")
    for path in candidates:
        try:
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("ignoring unreadable claims seed %s: %s", path, exc)
    return {"policies": BUILTIN_POLICIES, "customers": [], "claims": []}


# --------------------------------------------------------------------------
# in-memory implementations (the default)
# --------------------------------------------------------------------------

class InMemoryPolicySystem(PolicySystem):
    name = "memory"

    def __init__(self, policies: list[dict] | None = None, data_dir=None):
        records = policies if policies is not None else load_seed(data_dir).get("policies", [])
        self._by_number = {str(p["policy_number"]).upper(): dict(p) for p in records}

    def lookup_policy(self, policy_number: str) -> dict | None:
        record = self._by_number.get((policy_number or "").strip().upper())
        return dict(record) if record else None

    def all(self) -> list[dict]:
        return [dict(p) for p in self._by_number.values()]


class InMemoryCustomerSystem(CustomerSystem):
    name = "memory"

    def __init__(self, customers: list[dict] | None = None, data_dir=None):
        seed = load_seed(data_dir) if customers is None else {"customers": customers,
                                                              "policies": []}
        records = list(seed.get("customers") or [])
        # A deployment that only seeds policies still needs customer lookups to
        # work, so derive the obvious customer record from each policy rather
        # than making every seed file repeat the same names twice.
        for policy in seed.get("policies") or []:
            if policy.get("customer_id") and not any(
                    c.get("customer_id") == policy["customer_id"] for c in records):
                records.append({"customer_id": policy["customer_id"],
                                "name": policy.get("insured_name", ""),
                                "email": policy.get("email", ""),
                                "policies": [policy["policy_number"]]})
        self._records = records

    def lookup_customer(self, customer_id: str = "", email: str = "") -> dict | None:
        for record in self._records:
            if customer_id and record.get("customer_id") == customer_id:
                return dict(record)
            if email and (record.get("email") or "").lower() == email.lower():
                return dict(record)
        return None


class InMemoryClaimsSystem(ClaimsSystem):
    """Claims book of record. `create_claim` appends, so a committed claim is
    then visible to `find_duplicates` — which is how a genuine resubmission of
    the same loss gets caught on the second pass."""

    name = "memory"

    def __init__(self, claims: list[dict] | None = None, data_dir=None,
                 window_days: int = 30):
        self._claims = list(claims if claims is not None else load_seed(data_dir).get("claims", []))
        self.window_days = window_days

    def find_duplicates(self, policy_number: str, incident_date: str,
                        incident_type: str) -> list[dict]:
        target = _parse_iso(incident_date)
        policy = (policy_number or "").strip().upper()
        matches = []
        for claim in self._claims:
            if (claim.get("policy_number") or "").strip().upper() != policy:
                continue
            if incident_type and claim.get("incident_type") and \
                    claim["incident_type"].lower() != incident_type.lower():
                continue
            other = _parse_iso(claim.get("incident_date", ""))
            # No parseable date on either side falls back to policy+type alone.
            # A near-duplicate flagged for a human is a far cheaper mistake than
            # a duplicate payout waved through.
            if target and other and abs((target - other).days) > self.window_days:
                continue
            matches.append(dict(claim))
        return matches

    def create_claim(self, payload: dict) -> dict:
        record = {**payload, "claim_number": payload.get("claim_number")
                  or f"CLM-{len(self._claims) + 1:06d}",
                  "created_at": time.time()}
        self._claims.append(record)
        return dict(record)

    def all(self) -> list[dict]:
        return [dict(c) for c in self._claims]


class InMemoryDocumentSystem(DocumentSystem):
    name = "memory"

    def __init__(self):
        self._stored: dict[str, list[str]] = {}

    def store_document(self, claim_id: str, doc: ExtractedDocument) -> str:
        reference = f"dms://{claim_id}/{doc.doc_id}"
        self._stored.setdefault(claim_id, []).append(reference)
        return reference

    def references(self, claim_id: str) -> list[str]:
        return list(self._stored.get(claim_id, []))


# --------------------------------------------------------------------------
# REST implementations for real deployments
# --------------------------------------------------------------------------

@dataclass
class _RestBase:
    """Base URL + bearer token over httpx. No vendor SDK, same as everywhere
    else in CodeForge."""

    base_url: str = ""
    token: str = ""
    timeout_s: float = 30.0
    attempts: int = 3
    headers: dict = field(default_factory=dict)

    def _get(self, path: str, params: dict | None = None) -> dict | None:
        def call() -> dict | None:
            response = httpx.get(f"{self.base_url.rstrip('/')}{path}",
                                 params=params or {}, headers=self._headers(),
                                 timeout=self.timeout_s)
            # A 404 is data, not a failure: it means "no such policy".
            if response.status_code == 404:
                return None
            response.raise_for_status()
            return response.json()
        return call_with_retry(call, attempts=self.attempts, what=f"GET {path}")

    def _post(self, path: str, body: dict) -> dict:
        def call() -> dict:
            response = httpx.post(f"{self.base_url.rstrip('/')}{path}", json=body,
                                  headers=self._headers(), timeout=self.timeout_s)
            response.raise_for_status()
            return response.json()
        return call_with_retry(call, attempts=self.attempts, what=f"POST {path}")

    def _headers(self) -> dict:
        base = {"Accept": "application/json", **self.headers}
        if self.token:
            base["Authorization"] = f"Bearer {self.token}"
        return base


class RestPolicySystem(_RestBase, PolicySystem):
    name = "rest"

    def lookup_policy(self, policy_number: str) -> dict | None:
        return self._get(f"/policies/{policy_number}")


class RestCustomerSystem(_RestBase, CustomerSystem):
    name = "rest"

    def lookup_customer(self, customer_id: str = "", email: str = "") -> dict | None:
        if customer_id:
            return self._get(f"/customers/{customer_id}")
        return self._get("/customers", {"email": email}) if email else None


class RestClaimsSystem(_RestBase, ClaimsSystem):
    name = "rest"

    def find_duplicates(self, policy_number: str, incident_date: str,
                        incident_type: str) -> list[dict]:
        body = self._get("/claims", {"policy_number": policy_number,
                                     "incident_date": incident_date,
                                     "incident_type": incident_type})
        return list(body.get("claims", []) if isinstance(body, dict) else body or [])

    def create_claim(self, payload: dict) -> dict:
        return self._post("/claims", payload)


class RestDocumentSystem(_RestBase, DocumentSystem):
    name = "rest"

    def store_document(self, claim_id: str, doc: ExtractedDocument) -> str:
        body = self._post(f"/claims/{claim_id}/documents",
                          {"filename": doc.filename, "doc_type": doc.doc_type.value,
                           "media_type": doc.media_type, "text": doc.full_text})
        return str(body.get("reference") or body.get("id") or "")


def create_enrichment(settings) -> EnrichmentServices:
    """Build the enrichment bundle from settings.

    A configured policy API URL switches the *policy* system to REST while the
    rest stay in-memory, because that is the realistic migration order: an
    insurer exposes read-only policy lookup long before it lets an automation
    write claims.
    """
    data_dir = getattr(settings, "data_dir", None)
    window = int(getattr(settings, "claims_duplicate_window_days", 30) or 30)
    attempts = int(getattr(settings, "claims_retry_attempts", 3) or 3)
    api_url = getattr(settings, "claims_policy_api_url", "") or ""
    token = getattr(settings, "claims_policy_api_token", "") or ""

    policy: PolicySystem
    if api_url:
        policy = RestPolicySystem(base_url=api_url, token=token, attempts=attempts)
    else:
        policy = InMemoryPolicySystem(data_dir=data_dir)
    return EnrichmentServices(
        policy=policy,
        customer=InMemoryCustomerSystem(data_dir=data_dir),
        claims=InMemoryClaimsSystem(data_dir=data_dir, window_days=window),
        documents=InMemoryDocumentSystem(),
        attempts=attempts, duplicate_window_days=window)


_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _parse_iso(value: str) -> date | None:
    match = _ISO_DATE.match((value or "").strip()[:10])
    if not match:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def within_days(left: str, right: str, days: int) -> bool:
    """True when two ISO dates are within `days` of each other. Unparseable
    input is treated as "cannot rule it out" — see `find_duplicates`."""
    a, b = _parse_iso(left), _parse_iso(right)
    if not a or not b:
        return True
    return abs(a - b) <= timedelta(days=days)
