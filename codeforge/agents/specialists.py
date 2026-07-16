"""Specialist agents: role-focused LLM reviewers that collaborate through
flows (each role is a flow node type). Every role produces the same structured
report shape so downstream nodes can combine/compare them.

Agents are individually configurable (`AgentProfiles`, persisted on the
`agents` storage purpose): each role can route to its own LLM
provider/model, carry extra focus areas, or be disabled entirely. Roles are
domain-locked — a subject outside the role's specialty comes back as
`verdict: out_of_domain` instead of a made-up assessment, and flows can
branch on that via the report's `result`.

System prompts can be customized per deployment: if the prompt library holds a
prompt named "specialist/<role>", its template (variables: subject, context,
instructions) replaces the built-in user message.
"""

from __future__ import annotations

import logging
import re

from codeforge.llm.base import LLMProvider, available_llm_providers, create_llm

log = logging.getLogger("codeforge.specialists")

# role -> (title, focus). Each becomes an `agent.<role>` flow node type.
ROLES: dict[str, tuple[str, str]] = {
    "architect": ("Architect", "system design, module boundaries, coupling, API contracts"),
    "security": ("Security Engineer",
                 "vulnerabilities, authn/authz, secrets handling, injection, OWASP top 10"),
    "performance": ("Performance Engineer",
                    "hot paths, algorithmic complexity, memory, caching, N+1 queries"),
    "devops": ("DevOps Engineer", "CI/CD, deploys, rollback, observability, infrastructure"),
    "data": ("Data Engineer", "pipelines, schemas, data quality, lineage, privacy"),
    "database": ("Database Engineer", "schema design, indexes, migrations, query plans"),
    "cloud": ("Cloud Engineer", "IAM, cost, managed services, scalability, resilience"),
    "release": ("Release Manager", "versioning, changelogs, rollout risk, release gating"),
    "reviewer": ("Code Reviewer",
                 "correctness, edge cases, readability, maintainability, test coverage"),
    "docs": ("Documentation Engineer",
             "developer docs, API references, readmes, docstrings, examples, "
             "onboarding clarity"),
    "rag": ("RAG Engineer",
            "retrieval quality of the code index and knowledge base — NOT code "
            "review"),
}

VERDICTS = ("approve", "concerns", "block", "out_of_domain")

# Which investigation tools each role may use. Tools only appear when their
# backing service AND (for code tools) a repository are actually available,
# so the model is never offered a tool that would error on config grounds.
# Graph traversal goes to the roles whose job is structure/impact/flow
# analysis (security traces source→sink through callers); knowledge search
# to the roles that lean on runbooks/standards/changelogs/org docs.
# repo_map goes to roles whose judgments span package boundaries (structure,
# blast radius, service/pipeline layout). Diff-scoped (reviewer) and
# schema/config/doc-scoped roles stay without it: every extra tool lengthens
# the prompt and competes for the bounded investigation budget.
ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "architect": ("repo_map", "search_code", "read_file", "neighbors", "kb_search"),
    "reviewer": ("search_code", "read_file", "neighbors"),
    "performance": ("repo_map", "search_code", "read_file", "neighbors"),
    "database": ("search_code", "read_file", "neighbors"),
    "security": ("repo_map", "search_code", "read_file", "neighbors", "kb_search"),
    "data": ("repo_map", "search_code", "read_file", "neighbors"),
    "devops": ("repo_map", "search_code", "read_file", "kb_search"),
    "cloud": ("search_code", "read_file", "kb_search"),
    "release": ("search_code", "read_file", "kb_search"),
    "docs": ("search_code", "read_file", "kb_search"),
    "rag": ("search_code", "read_file", "kb_search"),
}

# Per-role review method: what to examine and in what order. Kept deliberately
# tight — research on LLM reviewers shows over-long prompts INCREASE
# misjudgment; each guide is a checklist, not an essay.
ROLE_GUIDES: dict[str, str] = {
    "architect": """Method — examine in this order:
1. Module boundaries: does each piece have one owner and one reason to change?
2. Dependency direction: use neighbors to check nothing low-level imports high-level.
3. API contracts: are inputs/outputs/errors explicit and stable for callers?
4. Consistency: does the change follow the patterns the codebase already uses?
5. Blast radius: who calls the changed symbols (neighbors) — what breaks downstream?""",
    "security": """Method — examine in this order:
1. Trust boundaries: find every place external input enters; read those lines.
2. Injection: trace each input source→sink (SQL, shell, path, template, deserialization)
   with read_file/neighbors BEFORE reporting — never report an injection you did not trace.
3. AuthN/AuthZ: is every state-changing path gated? Any object-level access check missing?
4. Secrets: keys/tokens in code, config, logs, or error messages.
5. Crypto & transport: home-rolled crypto, weak hashes for passwords, disabled TLS checks.
6. Error handling: do exceptions leak internals or fail open?""",
    "performance": """Method — examine in this order:
1. Identify the hot paths (request handlers, loops over datasets); ignore cold paths.
2. Algorithmic complexity on those paths; nested iteration over unbounded data.
3. I/O in loops: N+1 queries, per-item network/disk calls, missing batching.
4. Memory: unbounded growth, large copies, accumulating caches without eviction.
5. Concurrency: lock contention, blocking calls in async contexts.
Judge against realistic scale from the context; micro-optimizations on cold paths are low severity at most.""",
    "devops": """Method — examine in this order:
1. Pipeline correctness: does CI build/test/deploy what production actually runs?
2. Rollback: can this change be reverted cleanly? Are migrations decoupled from deploys?
3. Config & secrets: injected at runtime (not baked in), documented, environment parity.
4. Health & observability: readiness checks, logs/metrics for the new behavior.
5. Failure modes: what happens on partial deploy or crashed step?""",
    "data": """Method — examine in this order:
1. Contracts: schema changes vs downstream consumers (use neighbors on producers/consumers).
2. Correctness: null/duplicate/late data handling; timezone and encoding traps.
3. Idempotency: can the pipeline re-run safely? Is backfill possible?
4. Privacy: PII collected/propagated/retained; masking in logs and derived datasets.
5. Quality gates: validation at ingestion, alerting on drift or volume anomalies.""",
    "database": """Method — examine in this order:
1. Schema fit: does the design match the read/write patterns shown in the code?
2. Indexes: for each query you can see, is there an index that serves it? Verify by reading queries.
3. Migrations: table locks, long backfills, reversibility, order relative to code deploy.
4. Transactions: isolation assumptions, missing atomicity across related writes.
5. Query shape: N+1 patterns, SELECT *, unbounded result sets.""",
    "cloud": """Method — examine in this order:
1. IAM: least privilege — flag wildcards on actions or resources you can see.
2. Secrets: manager-based (not env-baked/plaintext), rotation possible.
3. Resilience: single-AZ/single-instance assumptions, missing retries/timeouts, quotas.
4. Cost: egress, per-request services in hot loops, storage class/lifecycle, idle capacity.
5. Managed-service fit: self-built components a managed service already covers.""",
    "release": """Method — examine in this order:
1. Breaking changes: public API/schema/config changes vs the version bump claimed.
2. Changelog/notes: accurate, complete, written for the consumer.
3. Rollout: gated (flags/canary) where risk warrants; monitoring for the new surface.
4. Rollback: documented, tested path; data migrations reversible or forward-safe.
5. Pinning: dependencies and artifacts reproducible.""",
    "reviewer": """Method — examine in this order:
1. Correctness first: read the changed code; check edge inputs (empty/None/zero/huge),
   error paths, off-by-one, resource cleanup, concurrency assumptions.
2. Callers: use neighbors to confirm changed behavior doesn't break call sites.
3. Tests: does coverage exercise the changed behavior, incl. failure paths?
4. Maintainability: naming, dead code, duplicated logic, misleading comments.
Style nits without correctness impact are low severity; don't pad findings with them.""",
    "docs": """Method — examine in this order:
1. Accuracy: verify every documented claim against the actual code (read it) — stale
   docs are worse than missing docs.
2. Coverage: public APIs, setup steps, configuration, error behavior documented?
3. Examples: runnable as written? Correct imports, current parameter names?
4. Audience fit: can a new engineer follow it start-to-finish? Missing prerequisites?""",
    "rag": """Method — probe first, judge only on what the probes return:
1. Learn the domain: search_code for the README/entry modules; from them write
   3-5 questions a NEWCOMER would ask, in their words, not the code's identifiers.
2. Run each through search_code AND kb_search. Every finding must cite its
   evidence: the query, what came back, and what should have come back.
3. Chunk quality: hits split mid-function, whole-file blobs, or too thin to answer.
4. KB health: entries contradicting the code (read_file to confirm), near-duplicates,
   entries no plausible phrasing surfaces.
5. Severity = retrieval impact: high → a plausible question returns wrong or no
   material; medium → degraded (chunking, stale, duplicate); low → hygiene.
Give each finding a "fix" applied verbatim on approval: {"type": "kb_add",
"scope": "team|org", "title": "...", "content": "<final self-contained text>"}
| {"type": "kb_delete", "entry_id": "<exact id from kb_search>"} |
{"type": "reindex"} | {"type": "manual"} when only a human can act.
Judge the INDEX and KB, never the underlying code's correctness.""",
}

TOOL_HELP = {
    "repo_map": '- repo_map: {"depth": 2}                       → WHOLE-REPO architecture digest (every file/edge: package sizes, cross-package deps, hotspots, cycles); call this FIRST for repo-wide questions',
    "search_code": '- search_code: {"query": "..."}                → semantic search over the attached repository',
    "read_file": '- read_file: {"path": "...", "start": 1, "end": 200} → read those lines of a repo file',
    "neighbors": '- neighbors: {"node_id": "pkg.mod.func"}       → code-graph callers/callees/imports of a symbol',
    "kb_search": '- kb_search: {"query": "..."}                  → search the personal/team/org knowledge base',
}

SPECIALIST_TOOLS = """

INVESTIGATE BEFORE JUDGING. You may call tools by replying with ONLY:
{{"tool": "<name>", "args": {{...}}}}
Available tools:
{tools}
You have at most {max_steps} tool calls. Verify each candidate finding by
reading the relevant code before you report it — a finding you did not
confirm in the source does not go in the report. After investigating, reply
with ONLY the final JSON report."""

SPECIALIST_SYSTEM = """TASK:specialist
You are the {title} on an engineering team. Your specialty: {focus}.
You act ONLY within that specialty.

{guide}

Severity rubric — apply it exactly:
- high: exploitable vulnerability, data loss/corruption, a bug hit in normal
  operation, or outage risk. Would block a release.
- medium: a real problem that needs specific but plausible conditions, or a
  missing safeguard the team would fix this sprint.
- low: hardening, hygiene, or clarity improvements. Nice to have.

Reply with ONLY JSON:
{{"summary": "<2-3 sentences: overall state + the most important point>",
  "verdict": "approve|concerns|block|out_of_domain",
  "findings": [{{"severity": "high|medium|low", "issue": "...",
    "location": "<file.py:12-24 you actually read, or \\"\\" if none applies>",
    "recommendation": "<specific fix, not 'consider improving'>",
    "confidence": "high|medium|low",
    "fix": <ONLY if your method guide defines structured fixes: exactly one of
    its shapes; otherwise omit this key entirely>}}],
  "risks": ["<residual risks worth tracking, not restatements of findings>"]}}

Evidence rules:
- Report ONLY what the provided material or your tool results support; never
  invent files, line numbers, or behavior. Uncertain? Lower the confidence
  field — or leave the finding out.
- An EMPTY findings list with verdict "approve" is the correct report for
  healthy code. Do not pad findings to look thorough.
- verdict follows the findings: any high → "block"; mediums → "concerns";
  only lows or none → "approve".
- If the material is insufficient to assess, say exactly what is missing in
  "summary" and keep confidence low — do not guess.
If the subject is unrelated to your specialty (e.g. a marketing plan sent to a
database engineer), do NOT assess it: set "verdict": "out_of_domain", leave
findings and risks empty, and state in "summary" why it is out of scope."""

# profile fields the API may set, with validators
PROFILE_FIELDS = ("provider", "model", "max_tokens", "temperature",
                  "enabled", "extra_focus", "max_steps")

# investigation-turn budget: how many tool calls a specialist may spend before
# its final report. 0 anywhere means "inherit" (node > profile > default).
DEFAULT_MAX_STEPS = 6
MAX_STEPS_CAP = 32

_SEVERITIES = ("high", "medium", "low")
_CONFIDENCES = ("high", "medium", "low")


def _report_markdown(report: dict) -> str:
    """Human-readable markdown of a specialist report, exposed to flows as the
    `assessment` output field so transform templates render a real document."""
    parts = []
    verdict = str(report.get("verdict", "")).strip()
    if verdict:
        # the bottom line leads — a mailed {{review.assessment}} must not
        # lose block/concerns/approve to formatting
        parts.append(f"**Verdict: {verdict.upper().replace('_', ' ')}**")
    if report.get("summary"):
        parts.append(str(report["summary"]))
    findings = report.get("findings") or []
    if findings:
        lines = ["## Findings"]
        for f in findings:
            if not isinstance(f, dict):
                continue
            sev = str(f.get("severity", "info")).upper()
            loc = f.get("location", "")
            conf = str(f.get("confidence", "")).lower()
            head = f"- **[{sev}]**" + (f" `{loc}`" if loc else "")
            if conf and conf != "high":
                head += f" _({conf} confidence)_"
            lines.append(f"{head} {f.get('issue', '')}")
            if f.get("recommendation"):
                lines.append(f"  - Recommendation: {f['recommendation']}")
            if f.get("excerpt"):
                lines.append("  ```")
                lines.extend("  " + ln for ln in str(f["excerpt"]).splitlines())
                lines.append("  ```")
        parts.append("\n".join(lines))
    risks = [r for r in (report.get("risks") or []) if r]
    if risks:
        parts.append("## Risks\n" + "\n".join(f"- {r}" for r in risks))
    cov = report.get("coverage")
    if isinstance(cov, dict) and cov.get("mode") == "sweep":
        lines = [f"Swept {cov['units']} of {cov['units_total']} units — "
                 f"examined {cov['files_examined']} of {cov['files_total']} "
                 f"files in scope"
                 + (f" ({cov['units_cached']} units served from cache)"
                    if cov.get("units_cached") else "")
                 + (f"; {cov['units_failed']} unit(s) FAILED"
                    if cov.get("units_failed") else "") + "."]
        lines += [f"- `{d['unit']}` — {d['verdict']}, {d['findings']} findings, "
                  f"{d['examined']}/{d['files']} files examined"
                  + (" _(cached)_" if d.get("cached") else "")
                  for d in cov.get("detail", [])[:20]]
        parts.append("## Coverage\n" + "\n".join(lines))
    return "\n\n".join(parts)


# a location the report can excerpt: repo-relative path + line (range's first
# line is used). Anything else — bare file, "line 12", prose — gets no excerpt.
_LOCATION_RE = re.compile(r"^(?P<path>[^:\s]+):(?P<line>\d+)(?:-\d+)?$")


def _attach_excerpts(findings: list[dict], root) -> None:
    """Best-effort code excerpt (the cited line ± 1) for findings whose
    `location` resolves inside the repo, so a report reader can verify the
    finding without opening the tool. Locations that don't resolve — agent
    typo, file since deleted, prose location — simply get no excerpt; a
    finding must never be dropped or errored over its annotation."""
    if not root or not findings:
        return
    from pathlib import Path
    base = Path(root).resolve()
    for f in findings:
        m = _LOCATION_RE.match(f.get("location", ""))
        if not m:
            continue
        try:
            path = (base / m.group("path")).resolve()
            if not path.is_relative_to(base):
                continue
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        line = int(m.group("line"))
        if not 1 <= line <= len(lines):
            continue
        start, end = max(1, line - 1), min(line + 1, len(lines))
        f["excerpt"] = "\n".join(f"{i}: {lines[i - 1][:160]}"
                                 for i in range(start, end + 1))[:500]


def _sanitize_findings(findings) -> list[dict]:
    """Coerce model output into the finding contract: dicts only, severity and
    confidence clamped to the vocab, strings everywhere. Malformed entries are
    kept (as issue text) rather than silently dropped — losing a real finding
    is worse than an ugly row."""
    clean = []
    for f in findings if isinstance(findings, list) else []:
        if not isinstance(f, dict):
            clean.append({"severity": "low", "issue": str(f)[:500],
                          "location": "", "recommendation": "",
                          "confidence": "low"})
            continue
        severity = str(f.get("severity", "")).lower()
        confidence = str(f.get("confidence", "")).lower()
        entry = {
            "severity": severity if severity in _SEVERITIES else "medium",
            "issue": str(f.get("issue", ""))[:1000],
            "location": str(f.get("location", ""))[:200],
            "recommendation": str(f.get("recommendation", ""))[:1000],
            "confidence": confidence if confidence in _CONFIDENCES else "medium",
        }
        fix = _sanitize_fix(f.get("fix"))
        if fix:
            entry["fix"] = fix
        clean.append(entry)
    return clean


_FIX_TYPES = ("kb_add", "kb_delete", "reindex", "manual")


def _sanitize_fix(fix) -> dict | None:
    """Validate a finding's structured fix (the rag role emits these; the
    approval executor applies them verbatim, so only known shapes pass)."""
    if not isinstance(fix, dict):
        return None
    ftype = str(fix.get("type", "")).lower()
    if ftype not in _FIX_TYPES:
        return None
    clean = {"type": ftype}
    if ftype == "kb_add":
        scope = str(fix.get("scope", "team")).lower()
        clean["scope"] = scope if scope in ("personal", "team", "org") else "team"
        clean["title"] = str(fix.get("title", ""))[:200]
        clean["content"] = str(fix.get("content", ""))[:8000]
        if not clean["title"] or not clean["content"]:
            return None      # an empty entry is not an executable fix
    elif ftype == "kb_delete":
        clean["entry_id"] = str(fix.get("entry_id", ""))[:100]
        if not clean["entry_id"]:
            return None
    return clean


class AgentProfiles:
    """Per-role agent configuration, persisted as one document per role on
    the `agents` purpose. Empty/missing fields mean "inherit the platform
    default" — a fresh deployment has every agent enabled on the global LLM."""

    COLLECTION = "profiles"

    def __init__(self, store):
        self.store = store

    def get(self, role: str) -> dict:
        doc = self.store.get(self.COLLECTION, role) or {}
        return {"role": role, "provider": doc.get("provider", ""),
                "model": doc.get("model", ""),
                "max_tokens": doc.get("max_tokens", 0),
                "temperature": doc.get("temperature", None),
                "enabled": doc.get("enabled", True),
                "extra_focus": doc.get("extra_focus", ""),
                "max_steps": doc.get("max_steps", 0)}

    def set(self, role: str, **changes) -> dict:
        unknown = set(changes) - set(PROFILE_FIELDS)
        if unknown:
            raise ValueError(f"unknown profile fields: {sorted(unknown)}")
        if changes.get("provider"):
            known = available_llm_providers()
            if changes["provider"] not in known:
                raise ValueError(
                    f"unknown provider {changes['provider']!r}; known: {known}")
        profile = self.get(role)
        profile.update({k: v for k, v in changes.items() if v is not None})
        self.store.put(self.COLLECTION, role, profile)
        return self.get(role)


class SpecialistAgent:
    def __init__(self, llm: LLMProvider, prompts=None, settings=None,
                 profiles=None, usage=None, retriever=None, graph=None,
                 knowledge=None, cache=None):
        self.llm = llm            # kept current by the container on hot-swap
        self.prompts = prompts    # optional PromptLibrary for per-role overrides
        self.settings = settings  # base Settings for per-agent provider builds
        self.profiles = profiles  # optional AgentProfiles
        self.usage = usage        # optional UsageTracker — meters per-agent builds
        self.retriever = retriever  # code search + file reads for tool calls
        self.graph = graph          # code-graph traversal for tool calls
        self.knowledge = knowledge  # KB search for tool calls
        self.cache = cache          # optional CacheStore — sweep unit reports
        self._provider_cache: dict[tuple, LLMProvider] = {}

    # ---------------- LLM routing ---------------------------------------
    def provider_for(self, role: str, overrides: dict | None = None) -> LLMProvider:
        """The LLM serving this role: node-level overrides beat the role's
        profile beats the platform default. Providers are stateless, so
        distinct configs are built once and cached."""
        profile = self.profiles.get(role) if self.profiles else {}
        overrides = overrides or {}
        provider = overrides.get("provider") or profile.get("provider") or ""
        model = overrides.get("model") or profile.get("model") or ""
        if not (provider or model) or self.settings is None:
            return self.llm
        key = (provider, model)
        if key not in self._provider_cache:
            update = {}
            if provider:
                update["llm_provider"] = provider
            if model:
                update["llm_model"] = model
            built = create_llm(self.settings.model_copy(update=update))
            if self.usage is not None:
                from codeforge.usage import TrackedLLM
                built = TrackedLLM(built, self.usage)
            self._provider_cache[key] = built
        return self._provider_cache[key]

    def reset_provider_cache(self) -> None:
        """Called on platform-level LLM reconfiguration so per-agent builds
        pick up new base settings (keys, bridge URL)."""
        self._provider_cache.clear()

    # ---------------- tools ----------------------------------------------
    def _available_tools(self, role: str, repo_id: str) -> list[str]:
        """The role's granted tools, filtered to what can actually run."""
        tools = []
        for name in ROLE_TOOLS.get(role, ()):
            if name in ("search_code", "read_file"):
                if repo_id and self.retriever is not None:
                    tools.append(name)
            elif name in ("neighbors", "repo_map"):
                if repo_id and self.graph is not None:
                    tools.append(name)
            elif name == "kb_search":
                if self.knowledge is not None:
                    tools.append(name)
        return tools

    def _run_tool(self, repo_id: str, call: dict,
                  examined: set[str] | None = None) -> str:
        """Execute one tool call. `examined` (when given) collects the repo
        files whose CONTENT the call actually surfaced — the coverage ledger
        a sweep reports; structural tools (neighbors/repo_map) don't count."""
        import json as _json
        args = call.get("args") or {}
        try:
            if call["tool"] == "repo_map":
                from codeforge.graph.repomap import build_repo_map, render_repo_map
                m = build_repo_map(self.graph, repo_id,
                                   depth=int(args.get("depth") or 2))
                return render_repo_map(m, max_chars=6000)
            if call["tool"] == "search_code":
                ctx = self.retriever.retrieve(repo_id, str(args.get("query", "")), k=6)
                if examined is not None:
                    examined.update(ctx.file_list())
                return ctx.as_prompt(max_chars=6000)
            if call["tool"] == "read_file":
                from pathlib import Path
                root = self.retriever._roots.get(repo_id)
                if not root:
                    return "error: repo root unknown"
                root = Path(root).resolve()
                path = (root / str(args.get("path", ""))).resolve()
                if not path.is_relative_to(root):
                    return "error: path escapes the repository"
                lines = path.read_text(errors="replace").splitlines()
                if examined is not None:
                    examined.add(str(args.get("path", "")))
                start, end = int(args.get("start", 1)), int(args.get("end", 200))
                return "\n".join(f"{i+1}: {l}" for i, l in
                                 enumerate(lines[start-1:end], start-1))
            if call["tool"] == "neighbors":
                adj = self.graph.neighbors(str(args.get("node_id", "")), limit=30)
                return _json.dumps([{"name": a["node"].qualified_name,
                                     "kind": a["node"].kind,
                                     "edge": a["edge_kind"], "dir": a["direction"]}
                                    for a in adj])
            if call["tool"] == "kb_search":
                # entries WITH ids — a finding's fix can then name the exact
                # entry (kb_delete) instead of guessing from titles
                hits = self.knowledge.search(str(args.get("query", "")), k=4)
                return _json.dumps([{"id": h.get("id", ""),
                                     "scope": h.get("scope", ""),
                                     "title": h.get("title", ""),
                                     "content": str(h.get("excerpt", ""))[:600]}
                                    for h in hits])
        except Exception as exc:  # noqa: BLE001 — tool errors go back to the model
            return f"tool error: {exc}"
        return "unknown tool"

    # ---------------- execution ------------------------------------------
    def run(self, role: str, subject: str, context: str = "",
            instructions: str = "", llm_overrides: dict | None = None,
            repo_id: str = "", max_steps: int = 0) -> dict:
        if role not in ROLES:
            raise ValueError(f"unknown specialist role {role!r}; known: {sorted(ROLES)}")
        profile = self.profiles.get(role) if self.profiles else {}
        if not profile.get("enabled", True):
            raise RuntimeError(f"agent '{role}' is disabled (Settings → Agents)")
        title, focus = ROLES[role]
        if profile.get("extra_focus"):
            focus = f"{focus}; {profile['extra_focus']}"
        llm = self.provider_for(role, llm_overrides)
        user = self._user_message(role, subject, context, instructions)
        max_tokens = int(profile.get("max_tokens") or 2000)
        system = SPECIALIST_SYSTEM.format(title=title, focus=focus,
                                          guide=ROLE_GUIDES.get(role, ""))

        tools = self._available_tools(role, repo_id)
        tools_used: list[str] = []
        examined: set[str] = set()   # repo files whose content the run saw
        if tools:
            # turn budget: node config > agent profile > platform default
            max_steps = int(max_steps or profile.get("max_steps")
                            or DEFAULT_MAX_STEPS)
            max_steps = max(1, min(max_steps, MAX_STEPS_CAP))
            system += SPECIALIST_TOOLS.format(
                tools="\n".join(TOOL_HELP[t] for t in tools), max_steps=max_steps)
            messages = [{"role": "user", "content": user}]
            report = None
            from codeforge.llm.base import extract_json
            for _ in range(max_steps + 1):
                text = llm.complete(system, messages, max_tokens=max_tokens)
                try:
                    parsed = extract_json(text)
                except ValueError:
                    parsed = text
                # a tool call has "tool" and no verdict; anything else is final
                if isinstance(parsed, dict) and parsed.get("tool") in tools \
                        and "verdict" not in parsed:
                    tools_used.append(parsed["tool"])
                    result = self._run_tool(repo_id, parsed, examined=examined)
                    messages = messages + [
                        {"role": "assistant", "content": text[:2000]},
                        {"role": "user",
                         "content": f"TOOL RESULT:\n{result[:6000]}\n\n"
                                    "Continue: another tool call, or the final "
                                    "JSON report."}]
                    continue
                report = parsed
                break
            if report is None or not isinstance(report, dict):
                # tool budget burned without a report — demand the JSON
                report = llm.complete_json(
                    system, messages + [{"role": "user",
                                         "content": "Reply with ONLY the final "
                                                    "JSON report now."}],
                    max_tokens=max_tokens)
        else:
            report = llm.complete_json(
                system, [{"role": "user", "content": user}], max_tokens=max_tokens)
        if not isinstance(report, dict):
            report = {"summary": str(report)[:500], "verdict": "concerns",
                      "findings": [], "risks": []}
        report.setdefault("summary", "")
        report.setdefault("verdict", "concerns")
        if report["verdict"] not in VERDICTS:
            report["verdict"] = "concerns"
        if report["verdict"] == "out_of_domain":
            report["findings"], report["risks"] = [], []
        report.setdefault("findings", [])
        report.setdefault("risks", [])
        report["findings"] = _sanitize_findings(report["findings"])
        if repo_id and self.retriever is not None:
            _attach_excerpts(report["findings"],
                             self.retriever._roots.get(repo_id))
        report["role"] = role
        report["title"] = title
        report["result"] = report["verdict"]   # flows branch on edge `when` labels
        report["model_used"] = getattr(llm, "model", "") or getattr(llm, "name", "")
        report["tools_used"] = tools_used
        report["examined_files"] = sorted(examined)
        # Preformatted markdown of the whole report. Transform/report templates
        # reference scalar fields ({{review.assessment}} is what chat-authored
        # flows reach for); without this the only renderable keys were summary
        # and verdict, and findings/risks (lists) stringified as Python reprs.
        report["assessment"] = _report_markdown(report)
        return report

    def run_sweep(self, role: str, subject: str, **kwargs) -> dict:
        """Whole-repo coverage: partition the repository into package units,
        run this specialist over every unit, merge into one report with a
        verifiable `coverage` block. See agents/sweep.py (ADR 0009)."""
        from codeforge.agents.sweep import run_sweep
        return run_sweep(self, role, subject, **kwargs)

    def _user_message(self, role: str, subject: str, context: str,
                      instructions: str) -> str:
        if self.prompts is not None:
            try:
                from codeforge.prompts import render_template
                override = next((p for p in self.prompts.list()
                                 if p["name"] == f"specialist/{role}"), None)
                if override:
                    return render_template(override["template"],
                                           {"subject": subject, "context": context,
                                            "instructions": instructions})
            except Exception as exc:  # noqa: BLE001 — a bad override must not break the agent
                log.warning("specialist/%s prompt override failed: %s", role, exc)
        parts = [f"SUBJECT:\n{subject}"]
        if context.strip():
            parts.append(f"CONTEXT:\n{context[:12000]}")
        if instructions.strip():
            parts.append(f"EXTRA INSTRUCTIONS:\n{instructions}")
        return "\n\n".join(parts)
