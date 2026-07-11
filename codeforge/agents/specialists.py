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
}

VERDICTS = ("approve", "concerns", "block", "out_of_domain")

# Which investigation tools each role may use. Tools only appear when their
# backing service AND (for code tools) a repository are actually available,
# so the model is never offered a tool that would error on config grounds.
# Graph traversal goes to the roles whose job is structure/impact analysis;
# knowledge search to the roles that lean on runbooks/changelogs/org docs.
ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    "architect": ("search_code", "read_file", "neighbors"),
    "reviewer": ("search_code", "read_file", "neighbors"),
    "performance": ("search_code", "read_file", "neighbors"),
    "database": ("search_code", "read_file", "neighbors"),
    "security": ("search_code", "read_file"),
    "data": ("search_code", "read_file"),
    "devops": ("search_code", "read_file", "kb_search"),
    "cloud": ("search_code", "read_file", "kb_search"),
    "release": ("search_code", "read_file", "kb_search"),
    "docs": ("search_code", "read_file", "kb_search"),
}

TOOL_HELP = {
    "search_code": '- search_code: {"query": "..."}                → semantic search over the attached repository',
    "read_file": '- read_file: {"path": "...", "start": 1, "end": 200} → read those lines of a repo file',
    "neighbors": '- neighbors: {"node_id": "pkg.mod.func"}       → code-graph callers/callees/imports of a symbol',
    "kb_search": '- kb_search: {"query": "..."}                  → search the personal/team/org knowledge base',
}

SPECIALIST_TOOLS = """

Before answering you may investigate. To call a tool, reply with ONLY:
{{"tool": "<name>", "args": {{...}}}}
Available tools:
{tools}
You have at most {max_steps} tool calls; after that reply with ONLY the final
JSON report. Ground findings in what the tools actually returned."""

SPECIALIST_SYSTEM = """TASK:specialist
You are the {title} on an engineering team. Your specialty: {focus}.
You act ONLY within that specialty. Assess the subject strictly from that
perspective. Reply with ONLY JSON:
{{"summary": "<2-3 sentences>", "verdict": "approve|concerns|block|out_of_domain",
  "findings": [{{"severity": "high|medium|low", "issue": "...", "recommendation": "..."}}],
  "risks": ["..."]}}
If the subject is unrelated to your specialty (e.g. a marketing plan sent to a
database engineer), do NOT assess it: set "verdict": "out_of_domain", leave
findings and risks empty, and state in "summary" why it is out of scope."""

# profile fields the API may set, with validators
PROFILE_FIELDS = ("provider", "model", "max_tokens", "temperature",
                  "enabled", "extra_focus")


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
                "extra_focus": doc.get("extra_focus", "")}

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
                 knowledge=None):
        self.llm = llm            # kept current by the container on hot-swap
        self.prompts = prompts    # optional PromptLibrary for per-role overrides
        self.settings = settings  # base Settings for per-agent provider builds
        self.profiles = profiles  # optional AgentProfiles
        self.usage = usage        # optional UsageTracker — meters per-agent builds
        self.retriever = retriever  # code search + file reads for tool calls
        self.graph = graph          # code-graph traversal for tool calls
        self.knowledge = knowledge  # KB search for tool calls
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
            elif name == "neighbors":
                if repo_id and self.graph is not None:
                    tools.append(name)
            elif name == "kb_search":
                if self.knowledge is not None:
                    tools.append(name)
        return tools

    def _run_tool(self, repo_id: str, call: dict) -> str:
        import json as _json
        args = call.get("args") or {}
        try:
            if call["tool"] == "search_code":
                ctx = self.retriever.retrieve(repo_id, str(args.get("query", "")), k=6)
                return ctx.as_prompt(max_chars=6000)
            if call["tool"] == "read_file":
                root = self.retriever._roots.get(repo_id)
                if not root:
                    return "error: repo root unknown"
                root = root.resolve()
                path = (root / str(args.get("path", ""))).resolve()
                if not path.is_relative_to(root):
                    return "error: path escapes the repository"
                lines = path.read_text(errors="replace").splitlines()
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
                return self.knowledge.as_context(str(args.get("query", "")), k=4)
        except Exception as exc:  # noqa: BLE001 — tool errors go back to the model
            return f"tool error: {exc}"
        return "unknown tool"

    # ---------------- execution ------------------------------------------
    def run(self, role: str, subject: str, context: str = "",
            instructions: str = "", llm_overrides: dict | None = None,
            repo_id: str = "") -> dict:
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
        system = SPECIALIST_SYSTEM.format(title=title, focus=focus)

        tools = self._available_tools(role, repo_id)
        tools_used: list[str] = []
        if tools:
            max_steps = 3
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
                    result = self._run_tool(repo_id, parsed)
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
        report["role"] = role
        report["title"] = title
        report["result"] = report["verdict"]   # flows branch on edge `when` labels
        report["model_used"] = getattr(llm, "model", "") or getattr(llm, "name", "")
        report["tools_used"] = tools_used
        return report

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
