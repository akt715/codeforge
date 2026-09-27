"""Composition root. All dependency wiring happens here and only here —
every component receives its collaborators through the constructor, so any
piece can be swapped (config) or faked (tests)."""

from __future__ import annotations

from codeforge.agents.chat import ConversationManager
from codeforge.answers import AnswerService
from codeforge.eval.service import create_eval_service
from codeforge.agents.context_aggregator import ContextAggregator
from codeforge.agents.executor import ExecutionEngine
from codeforge.agents.generator import CodeGenerator
from codeforge.agents.planner import Planner
from codeforge.agents.pr_manager import PRManager
from codeforge.agents.retriever import Retriever
from codeforge.agents.reviewer import Reviewer
from codeforge.agents.specialists import AgentProfiles, SpecialistAgent
from codeforge.agents.test_agent import TestAgent
from codeforge.agents.validator import Validator
import math
import re
import time

from codeforge.claims.classification import ClaimClassifier
from codeforge.claims.documents import create_document_ai
from codeforge.claims.enrichment import create_enrichment
from codeforge.claims.extraction import ClaimExtractor
from codeforge.claims.intake import ClaimIntake
from codeforge.claims.pipeline import ClaimsPipeline
from codeforge.claims.service import ClaimsService
from codeforge.claims.store import ClaimStore
from codeforge.claims.validation import ClaimValidator
from codeforge.vector.chunking import ChunkConfig
from codeforge.config import (BACKEND_CHOICES, EDITABLE_BACKEND_FIELDS,
                              EDITABLE_RETRIEVAL_FIELDS,
                              EDITABLE_CONNECTOR_FIELDS, EDITABLE_LLM_FIELDS,
                              SECRET_FIELDS, Settings, load_overrides, load_settings,
                              save_overrides)
from codeforge.context_configs import ContextConfigService
from codeforge.crawl.ingest import PageIngestor
from codeforge.crawl.service import CrawlService
from codeforge.sync.service import SyncService
from codeforge.db import Database
from codeforge.events import EventBus
from codeforge.flows.engine import FlowRunner, FlowServices
from codeforge.flows.model import FlowStore
from codeforge.flows.scheduler import FlowScheduler
from codeforge.ingestion.pipeline import PipelineService
from codeforge.approvals import ApprovalTokens
from codeforge.integrations.base import (create_cicd_provider, create_doc_connectors,
                                         create_git_provider, create_issue_tracker,
                                         create_notifiers, github_provider_for,
                                         gitlab_provider_for)
from codeforge.integrations.gcp import create_gcp_provider
from codeforge.integrations.gmail import create_gmail_provider
from codeforge.llm.base import available_llm_providers, create_llm, known_models_by_provider
from codeforge.knowledge import KnowledgeService
from codeforge.observability import setup_logging
from codeforge.orchestrator.workflow import WorkflowEngine
from codeforge.pending import PendingActions
from codeforge.prompts import PromptLibrary
from codeforge.resolver import ReferenceResolver
from codeforge.security import ApiKeyService, AuditLog, PolicyService
from codeforge.shares import ShareService
from codeforge.storage.router import StorageRouter, parse_purpose_overrides
from codeforge.usage import TrackedLLM, UsageTracker
from codeforge.vector.base import create_embedder
from codeforge.vector.rerank import create_reranker

# NO-BREAK SPACE, zero-width space/non-joiner/joiner, BOM. A password or token
# copy-pasted from a web page frequently carries these invisibly, but
# smtplib/httpx auth code encodes the value to ascii/latin-1 and raises deep
# inside the library with a position number, not a field name (exactly what
# "'ascii' codec can't encode character '\xa0'" was). Stripped only from
# connector credential fields at the point they're saved, so a bad paste is
# cleaned once instead of failing unrecognizably on every future send.
_INVISIBLE_CHARS = "".join(
    chr(cp) for cp in (0x00A0, 0x200B, 0x200C, 0x200D, 0xFEFF))
_INVISIBLE_CHARS_RE = re.compile(f"[{_INVISIBLE_CHARS}]")


def _strip_invisible_chars(value: str) -> str:
    return _INVISIBLE_CHARS_RE.sub("", value)


# Embedding models offered per provider in the settings UI, with the facts a
# user actually needs to choose between them. `free` is the deciding factor for
# most people and is not discoverable from the model id; `context` matters because
# a window smaller than the configured chunk size silently truncates every chunk.
EMBEDDING_MODEL_CATALOG: dict[str, list[dict]] = {
    "local": [
        {"id": "local-hash-256", "dim": 256, "free": True, "context": 0,
         "note": "Offline, no key. Lexical only — cannot match a paraphrase."},
        {"id": "local-hash-512", "dim": 512, "free": True, "context": 0,
         "note": "Offline, no key. Slightly better lexical resolution."},
    ],
    "ollama": [
        {"id": "nomic-embed-text", "dim": 768, "free": True, "context": 8192,
         "note": "Free, local, unmetered. 274MB, runs on CPU. 8k context. "
                 "Solid default for local RAG. `ollama pull nomic-embed-text`"},
        {"id": "bge-m3", "dim": 1024, "free": True, "context": 8192,
         "note": "Free, local. Strongest open multilingual/hybrid retrieval, 8k "
                 "context. Larger download. `ollama pull bge-m3`"},
        {"id": "mxbai-embed-large", "dim": 1024, "free": True, "context": 512,
         "note": "Free, local. Strong scores BUT only a 512-token window — smaller "
                 "than the default chunk size, so chunks get truncated. Lower "
                 "chunk_target_tokens to ~400 if you use this."},
        {"id": "snowflake-arctic-embed2", "dim": 1024, "free": True, "context": 8192,
         "note": "Free, local. Good retrieval, 8k context, E5-style prefixes."},
    ],
    "openai": [
        {"id": "text-embedding-3-large", "dim": 3072, "free": False, "context": 8191,
         "note": "$0.13/M tokens. Strong general retrieval, 8k input window."},
        {"id": "text-embedding-3-small", "dim": 1536, "free": False, "context": 8191,
         "note": "$0.02/M tokens. 6.5x cheaper, a little less accurate."},
    ],
    "gemini": [
        {"id": "gemini-embedding-001", "dim": 3072, "free": True, "context": 2048,
         "note": "Free tier but throttled to ~27k tokens/min, so a large first "
                 "ingest takes hours. Top of MTEB retrieval. Query/document aware."},
    ],
}


class Container:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        setup_logging(self.settings.log_level, self.settings.log_json)
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)

        self.db = Database(self.settings.db_path)
        self.bus = EventBus()
        # All storage goes through the purpose router: graph/vectors resolve to
        # the same backends as before unless storage_purposes repoints them.
        self.storage = StorageRouter(self.settings, db=self.db)
        self.graph = self.storage.store("graph")
        self.vectors = self.storage.store("vectors")
        self.embedder = create_embedder(self.settings)
        self.usage = UsageTracker()
        self.llm = TrackedLLM(create_llm(self.settings), self.usage)
        from codeforge.integrations.cli_login import CliLoginManager
        self.cli_login = CliLoginManager(on_claude_token=self._store_claude_token,
                                         on_complete=self._on_login_complete)

        self.pipeline = PipelineService(self.settings, self.db, self.graph,
                                        self.vectors, self.embedder, self.bus)

        self.retriever = Retriever(self.graph, self.vectors, self.embedder,
                                   settings=self.settings)
        for repo in self.db.query("SELECT id, local_path FROM repos"):
            self.retriever.set_repo_root(repo["id"], repo["local_path"])

        self.executor = ExecutionEngine(self.settings.workspaces_dir)
        self.git_provider = create_git_provider(self.settings)
        self.github_browser = github_provider_for(self.settings)
        self.gitlab_browser = gitlab_provider_for(self.settings)
        self.issue_tracker = create_issue_tracker(self.settings)
        self.notifiers = create_notifiers(self.settings)
        self.doc_connectors = create_doc_connectors(self.settings)
        self.cicd = create_cicd_provider(self.settings)
        self.gcp = create_gcp_provider(self.settings)
        self.gmail = self._create_mail_provider()
        self.approval_tokens = ApprovalTokens(self.settings.approval_secret,
                                              self.settings.data_dir)
        self.api_keys = ApiKeyService(self.storage.store("auth"))
        self.policies = PolicyService(self.storage.store("auth"))
        self.audit = AuditLog(self.storage.store("audit"))
        self.shares = ShareService(self.storage.store("auth"))

        # The reranker sits on the *tracked* LLM so its calls show up in usage
        # accounting like any other model call — it is not free, and a search
        # path that spends tokens invisibly is a bad surprise on the bill.
        self.reranker = create_reranker(self.settings, self.llm)
        # Retriever is built earlier (the pipeline needs it), so the reranker is
        # attached here rather than passed in — code search gets the same
        # rerank stage as knowledge search.
        self.retriever.reranker = self.reranker
        self.knowledge = KnowledgeService(self.storage.store("knowledge"),
                                          self.vectors, self.embedder,
                                          reranker=self.reranker,
                                          settings=self.settings)
        # Grounded Q&A over the same retrieval stack. On the tracked LLM for the
        # same reason the reranker is: an answer costs tokens.
        self.answers = AnswerService(self.knowledge, self.llm, self.settings)
        # Evaluation. Built last among the knowledge services because it
        # measures them — it holds the container itself so a target can be
        # resolved by name at run time rather than wired eagerly here.
        self.evals = create_eval_service(self)
        # Website crawling. Holds the knowledge service rather than a scope: a
        # source decides which scope its pages land in, so one crawler serves
        # personal bookmarks and an org-wide docs site without either being able
        # to see the other's pages.
        self.crawls = CrawlService(self.db, self.knowledge, bus=self.bus)
        # Pull-based sources (Google Drive, local folders). Takes the crawl
        # service's own registry, job service and progress broker rather than
        # building its own: one `knowledge_sources` table and one progress feed
        # behind two engines is what lets `GET /knowledge/jobs/{id}/stream` and
        # the source cards serve a Drive sync with no new endpoint. Settings are
        # passed because credentials and the local-folder allowlist live there,
        # and `apply_*` rebinds them on a runtime edit.
        self.syncs = SyncService(self.db, self.knowledge, sources=self.crawls.sources,
                                 jobs=self.crawls.jobs, broker=self.crawls.broker,
                                 settings=self.settings, bus=self.bus)
        # Live page/chunk counts for a source, built once and shared. The crawl
        # package's own counter is `PageIngestor`, so this reuses it rather than
        # writing a second pair of COUNT(*) statements that could disagree with
        # it about which tables define "indexed". Reaching the same numbers
        # through `CrawlService` would mean building that source's whole crawl
        # stack — including an httpx client nobody would close — to answer a
        # status poll. No scope is passed: counting is scope-independent, and
        # anything that *writes* gets its scope from the source it belongs to.
        self.crawl_counts = PageIngestor(self.db, self.knowledge)
        self.context_configs = ContextConfigService(self.storage.store("context_configs"))
        self.context_aggregator = ContextAggregator(self.retriever, self.knowledge)
        self.resolver = ReferenceResolver(
            self.pipeline, self.knowledge,
            get_doc_connectors=lambda: self.doc_connectors,
            on_repo_registered=lambda repo: self.retriever.set_repo_root(
                repo["id"], repo["local_path"]))

        # Blast radius over the code graph (trust layer). Built before the
        # workflow engine so every gate can record what a change reaches.
        from codeforge.trust.impact import ImpactAnalyzer
        self.impact = ImpactAnalyzer(self.graph, self.pipeline.get_repo, bus=self.bus)

        self.workflows = WorkflowEngine(
            db=self.db,
            retriever=self.retriever,
            planner=Planner(self.llm),
            generator=CodeGenerator(self.llm, self.retriever, self.executor,
                                    concurrency=self.settings.generation_concurrency),
            validator=Validator(self.executor, self.settings),
            reviewer=Reviewer(self.llm),
            pr_manager=PRManager(self.llm, self.git_provider),
            executor=self.executor,
            bus=self.bus,
            get_repo=self.pipeline.get_repo,
            context_aggregator=self.context_aggregator,
            max_retries=self.settings.max_generation_retries,
            impact=self.impact,
        )
        # Trust layer, part 2: the same diff judged by several models. Getters,
        # not references — both the settings (juror list) and the platform LLM
        # are replaced wholesale on a runtime reconfigure.
        from codeforge.trust.jury import JuryService
        self.jury = JuryService(self.db, self.workflows, self.workflows.reviewer, self.bus,
                                get_settings=lambda: self.settings,
                                get_llm=lambda: self.llm, usage=self.usage)
        # Part 3: signed, hash-chained evidence of each change — issued
        # automatically when a workflow ends, verifiable offline.
        from codeforge import __version__
        from codeforge.trust.evidence import EvidenceService, EvidenceSigner
        self.evidence = EvidenceService(
            self.db, self.workflows, self.pipeline.get_repo,
            EvidenceSigner(self.settings.data_dir), bus=self.bus, jury=self.jury,
            get_brand=lambda: self.settings.brand_name, version=__version__)
        # Part 4: how good is each reviewer model on THIS codebase? Known bugs
        # planted in the repo's own functions, scored per model.
        from codeforge.trust.canary import CanaryService
        self.canary = CanaryService(self.db, self.graph, self.pipeline.get_repo,
                                    self.workflows.reviewer, self.jury, self.bus)
        # Gates that scale with risk: off until an admin turns the policy on.
        from codeforge.trust.gates import GateGuard
        self.gates = GateGuard(self.storage.store("auth"), self.workflows, self.jury,
                               bus=self.bus)
        self.workflows.gate_guard = self.gates.check
        # Every PR CodeForge opens carries its own trust report.
        from codeforge.trust.evidence import trust_report_markdown
        self.workflows.trust_report = lambda wf_id: trust_report_markdown(
            self.evidence.issue(wf_id, reason="pull request opened"))
        self.prompts = PromptLibrary(self.storage.store("prompts"), llm=self.llm)
        # Propose-then-approve records for chat-authored actions (workflow
        # drafts today; connector-write approvals later). Generic store, its
        # own storage purpose.
        self.pending_actions = PendingActions(self.storage.store("pending_actions"))
        self.chat = ConversationManager(
            self.db, self._chat_llm(), self.retriever, self.graph,
            bus=self.bus, knowledge=self.knowledge, pending=self.pending_actions,
            # getters (not direct refs) + the same policy gate the flow
            # engine uses: a reconfigure/policy change takes effect on the
            # next chat turn without restarting the process.
            get_settings=lambda: self.settings,
            get_shares=lambda: self.shares,
            get_github=lambda: self._allowed(self.github_browser),
            get_gitlab=lambda: self._allowed(self.gitlab_browser),
            get_tracker=lambda: self._allowed(self.issue_tracker),
            get_doc_connectors=lambda: [d for d in self.doc_connectors
                                        if self.policies.connector_allowed(d.name)],
            get_cicd=lambda: self._allowed(self.cicd),
            get_gcp=lambda: self._allowed(self.gcp),
            get_gmail=lambda: self._allowed(self.gmail),
            get_notifiers=self._active_notifiers,
            resolver=self.resolver, get_repo=self.pipeline.get_repo,
            # flow authoring from chat — getters because flows/flow_runs are
            # constructed further down this __init__
            get_flows=lambda: self.flows, get_flow_runs=lambda: self.flow_runs,
            # rag_review (Part 3) — getter because SpecialistAgent is also
            # constructed further down this __init__
            get_specialists=lambda: self.specialists,
            # connector_status meta-tool: the full catalog (same payload as
            # GET /api/connectors), so the model can answer "is X connected"
            # directly instead of only inferring it from its own tool list.
            get_connector_catalog=lambda: self.connector_catalog())
        self.agent_profiles = AgentProfiles(self.storage.store("agents"))
        self.specialists = SpecialistAgent(self.llm, prompts=self.prompts,
                                           retriever=self.retriever, graph=self.graph,
                                           knowledge=self.knowledge,
                                           settings=self.settings,
                                           profiles=self.agent_profiles,
                                           usage=self.usage,
                                           cache=self.storage.store("cache"))
        self.test_agent = TestAgent(
            get_llm=lambda ov=None: self.specialists.provider_for("test", ov),
            retriever=self.retriever, executor=self.executor,
            get_repo=self.pipeline.get_repo)
        self.flows = FlowStore(self.storage.store("flows"))
        self.flow_runs = FlowRunner(
            self.storage.store("flows"), self.flows,
            FlowServices(retriever=self.retriever, knowledge=self.knowledge,
                         prompts=self.prompts, specialists=self.specialists,
                         workflows=self.workflows,
                         # getters: notifiers/tracker/github are rebuilt on
                         # reconfigure, and org policy filters them live
                         get_notifiers=self._active_notifiers,
                         get_tracker=lambda: self._allowed(self.issue_tracker),
                         get_doc_connectors=lambda: [
                             d for d in self.doc_connectors
                             if self.policies.connector_allowed(d.name)],
                         context_aggregator=self.context_aggregator,
                         context_configs=self.context_configs,
                         get_github=lambda: self._allowed(self.github_browser),
                         get_cicd=lambda: self._allowed(self.cicd),
                         get_repo=self.pipeline.get_repo,
                         resolver=self.resolver,
                         test_agent=self.test_agent,
                         agent_profiles=self.agent_profiles,
                         policies=self.policies,
                         approval_tokens=self.approval_tokens,
                         public_url=self.public_url),
            self.bus)
        self.flow_schedules = FlowScheduler(
            self.storage.store("flows"), self.flows, self.flow_runs, self.bus)
        self.claims = self._build_claims()

        self._wire_notifications()

    def _build_claims(self) -> ClaimsService:
        """Claims intake stack.

        Assembled here in full rather than behind a `create_claims(settings)`
        factory so that every collaborator is visible at the composition root —
        which document-AI adapter, which LLM, which systems of record. That
        visibility is the point of having a composition root at all, and it is
        what lets a test swap the policy system for a fake without the module
        exposing a seam for it.

        The extractor, validator and classifier all sit on the *tracked* LLM,
        so claims processing shows up in usage accounting like any other model
        call. A claims backlog that silently spends tokens is a bad surprise on
        the bill, exactly as it is for reranking.
        """
        store = ClaimStore(self.db)
        enrichment = create_enrichment(self.settings)
        extractor = ClaimExtractor(self.llm,
                                   threshold=self.settings.claims_confidence_threshold)
        validator = ClaimValidator(
            enrichment.policy, enrichment.claims, llm=self.llm,
            threshold=self.settings.claims_confidence_threshold,
            duplicate_window_days=self.settings.claims_duplicate_window_days)
        pipeline = ClaimsPipeline(
            store=store, doc_ai=create_document_ai(self.settings), extractor=extractor,
            validator=validator,
            classifier=ClaimClassifier(self.llm,
                                       threshold=self.settings.claims_confidence_threshold),
            enrichment=enrichment, events=self.bus, settings=self.settings)
        return ClaimsService(store=store, intake=ClaimIntake(self.settings),
                             pipeline=pipeline, validator=validator, events=self.bus,
                             settings=self.settings)

    def start_background(self) -> None:
        """Long-lived processes: scheduled sync + resuming interrupted workflows."""
        self.pipeline.start_scheduler()
        self.workflows.resume_all_after_restart()
        self.flow_runs.resume_after_restart()
        self.flow_schedules.start()

    # --- runtime reconfiguration ---------------------------------------
    def _chat_llm(self):
        """Agent Chat's provider: same provider, but `chat_model` (when set)
        swaps in a faster model — chat is latency-sensitive, workflows are not."""
        if self.settings.chat_model and self.settings.chat_model != self.settings.llm_model:
            return TrackedLLM(create_llm(self.settings.model_copy(
                update={"llm_model": self.settings.chat_model})), self.usage)
        return self.llm

    @property
    def _llm_holders(self) -> tuple:
        """Every component that caches the LLM provider reference."""
        return (self.workflows.planner, self.workflows.generator,
                self.workflows.reviewer, self.workflows.pr_manager, self.chat,
                self.prompts, self.specialists, self.answers)

    def reconfigure_llm(self, **changes) -> dict:
        """Hot-swap the LLM provider at runtime and persist the choice.

        Providers are stateless REST wrappers, so we can rebuild and re-inject
        the new one into every agent without restarting. Raises ValueError if
        the requested provider is misconfigured (nothing is mutated on failure).
        """
        changes = {k: v for k, v in changes.items()
                   if k in EDITABLE_LLM_FIELDS and v is not None}
        candidate = self.settings.model_copy(update=changes)
        new_llm = TrackedLLM(create_llm(candidate), self.usage)  # validates first
        self.settings = candidate
        self._rebind_settings()                  # every holder, not just the router
        self.llm = new_llm
        for holder in self._llm_holders:
            holder.llm = new_llm
        self.chat.llm = self._chat_llm()         # chat may use a faster model
        self.evals.reconfigure(candidate, new_llm)
        # per-agent providers derive from base settings — rebuild on demand
        self.specialists.settings = candidate
        self.specialists.reset_provider_cache()
        save_overrides(self.settings.data_dir, changes)
        return self.settings_snapshot()

    def test_llm(self, **changes) -> dict:
        """Build a provider from current settings + optional overrides and probe
        it. Never mutates state — used by the settings 'Test connection' button."""
        changes = {k: v for k, v in changes.items()
                   if k in EDITABLE_LLM_FIELDS and v is not None}
        candidate = self.settings.model_copy(update=changes)
        try:
            provider = create_llm(candidate)
        except ValueError as exc:
            return {"ok": False, "provider": candidate.llm_provider, "error": str(exc)}
        start = time.time()
        try:
            reply = provider.probe()
        except Exception as exc:  # noqa: BLE001 — surface any failure to the UI
            return {"ok": False, "provider": candidate.llm_provider,
                    "model": candidate.llm_model, "error": str(exc)}
        return {"ok": True, "provider": candidate.llm_provider,
                "model": candidate.llm_model,
                "latency_ms": round((time.time() - start) * 1000),
                "sample": (reply or "").strip()[:200]}

    def reconfigure_branding(self, brand_name: str | None = None,
                             brand_accent: str | None = None) -> dict:
        """White-label the deployment at runtime: product name in the UI and
        client reports, accent color in the UI. Persisted like other runtime
        overrides."""
        changes: dict = {}
        if brand_name is not None:
            name = brand_name.strip()
            if not name:
                raise ValueError("brand_name cannot be empty")
            changes["brand_name"] = name[:60]
        if brand_accent is not None:
            accent = brand_accent.strip()
            if accent and not re.fullmatch(r"#[0-9a-fA-F]{6}", accent):
                raise ValueError("brand_accent must be a #rrggbb hex color")
            changes["brand_accent"] = accent
        if not changes:
            raise ValueError("no branding fields provided")
        self.settings = self.settings.model_copy(update=changes)
        self._rebind_settings()
        save_overrides(self.settings.data_dir, changes)
        return self.branding()

    def branding(self) -> dict:
        return {"name": self.settings.brand_name or "CodeForge",
                "accent": self.settings.brand_accent or ""}

    def _store_claude_token(self, token: str) -> None:
        """Persist the OAuth token minted by the in-product `claude
        setup-token` sign-in, ahead of `_on_login_complete` switching the
        platform provider onto it (or, if the platform is already
        claude_local, hot-applying it to the live provider immediately)."""
        self.settings = self.settings.model_copy(
            update={"claude_oauth_token": token})
        self._rebind_settings()
        save_overrides(self.settings.data_dir, {"claude_oauth_token": token})
        if self.settings.llm_provider == "claude_local":
            self.reconfigure_llm(llm_provider="claude_local")

    # account-login CLI connector id -> the local provider it authenticates
    _LOGIN_PROVIDERS = {"claude_code": "claude_local", "codex": "codex_local"}

    def _on_login_complete(self, connector_id: str) -> None:
        """A Sign in flow just finished successfully: make it useful without
        a second trip to Settings by switching the platform LLM provider
        onto it — but ONLY starting from the offline default (mock) or the
        legacy bridge-routed equivalent. A deliberately chosen provider
        (an API key, ollama, or another account-login CLI signed in first)
        is never overridden — sign-in still saves the session either way,
        just without silently taking over the platform default."""
        target = self._LOGIN_PROVIDERS.get(connector_id)
        if not target or self.settings.llm_provider == target:
            return
        bridge_equivalent = {"claude_code": "bridge", "codex": "codex"}.get(connector_id)
        if self.settings.llm_provider not in ("mock", bridge_equivalent):
            return
        try:
            self.reconfigure_llm(llm_provider=target)
        except ValueError:
            pass  # binary vanished between probe and switch — leave as-is

    def reconfigure_connectors(self, **changes) -> dict:
        """Apply connector credentials at runtime and persist them. Integrations
        are stateless REST adapters, so they are simply rebuilt; empty strings
        clear a credential (unconfigure)."""
        changes = {k: v for k, v in changes.items()
                   if k in EDITABLE_CONNECTOR_FIELDS and v is not None}
        if not changes:
            raise ValueError("no connector fields provided")
        changes = {k: (_strip_invisible_chars(v) if isinstance(v, str) else v)
                   for k, v in changes.items()}
        self.settings = self.settings.model_copy(update=changes)
        # Rebinds `syncs` too, which is what makes a Drive credential saved
        # here visible to a google_drive *source* without a restart.
        self._rebind_settings()
        self.git_provider = create_git_provider(self.settings)
        self.github_browser = github_provider_for(self.settings)
        self.gitlab_browser = gitlab_provider_for(self.settings)
        self.issue_tracker = create_issue_tracker(self.settings)
        self.notifiers = create_notifiers(self.settings)
        self.doc_connectors = create_doc_connectors(self.settings)
        if "bridge_url" in changes and self.settings.llm_provider in (
                "bridge", "codex", "copilot"):
            # the active LLM caches the bridge endpoint — rebuild it so the
            # agent-CLI connectors point where the user just said
            self.reconfigure_llm(bridge_url=self.settings.bridge_url)
        self.cicd = create_cicd_provider(self.settings)
        self.gcp = create_gcp_provider(self.settings)
        self.gmail = self._create_mail_provider()
        self.workflows.pr_manager.git_provider = self.git_provider
        save_overrides(self.settings.data_dir, changes)
        return self.connector_catalog()

    #: Attributes that hold their own reference to a `Settings`. Kept as one
    #: list because the alternative — each reconfigure path rebinding the subset
    #: it believes it affects — is what broke Google Drive: `SyncService` reads
    #: `knowledge_local_roots` (a *retrieval* field) and the Drive credentials (a
    #: *connector* field) from the same object, so the connector path rebound
    #: storage while the retrieval path rebound syncs, and neither was wrong
    #: about its own fields. A collaborator that stores a Settings goes here and
    #: no reconfigure path has to remember it exists.
    _SETTINGS_HOLDERS: tuple[str, ...] = (
        "storage", "retriever", "knowledge", "answers", "syncs", "specialists")

    def _rebind_settings(self) -> None:
        """Point every settings-holding collaborator at the current object.

        `Settings` is immutable and every reconfigure path replaces
        `self.settings` with a copy, so anything still holding the previous
        object silently keeps serving the configuration the user just changed.
        Silently is the operative word: the UI reports success, the credential
        is on disk, and the feature keeps saying "not configured" until a
        restart.
        """
        for name in self._SETTINGS_HOLDERS:
            holder = getattr(self, name, None)
            if holder is not None:
                holder.settings = self.settings

    def _create_mail_provider(self):
        """The mailbox provider behind the three `gmail_*` chat tools.

        "gmail" is the attribute name because the chat tool path is wired to it
        (`get_gmail=lambda: self._allowed(self.gmail)`); the thing it holds is
        whichever provider can read mail. Gmail's OAuth grant wins when both are
        configured: it is scoped to gmail.readonly, revocable on its own from the
        Google account page, and never puts a password that opens the whole
        mailbox (and every other app using it) into CodeForge's secret store.
        IMAP is the fallback for users who have an app password and no OAuth app.
        """
        gmail = create_gmail_provider(self.settings)
        if gmail is not None:
            return gmail
        from codeforge.integrations.imap_mail import create_imap_mail_provider
        return create_imap_mail_provider(self.settings)

    def _allowed(self, integration):
        """The integration, unless org policy disabled it."""
        if integration is None or not self.policies.connector_allowed(integration.name):
            return None
        return integration

    def _active_notifiers(self) -> list:
        return [n for n in self.notifiers
                if self.policies.connector_allowed(n.name)]

    def connector_catalog(self) -> list[dict]:
        from codeforge.integrations.imap_mail import imap_mail_detected
        from codeforge.integrations.manifest import describe_connectors
        active = {p.name for p in [self.git_provider, self.github_browser,
                                   self.gitlab_browser, self.issue_tracker,
                                   self.cicd, self.gcp, self.gmail] if p}
        # `self.gmail` holds only the winner of the two mail providers, so a
        # configured IMAP mailbox would show as inactive whenever Gmail OAuth
        # is also set. Both cards are honest about being usable credentials.
        if imap_mail_detected(self.settings):
            active.add("imap_mail")
        active |= {n.name for n in self.notifiers}
        active |= {d.name for d in self.doc_connectors}
        active |= self._active_agent_clis()
        catalog = describe_connectors(self.settings, active)
        disabled = set(self.policies.get()["disabled_connectors"])
        for entry in catalog:
            entry["disabled"] = entry["id"] in disabled
            if entry["disabled"]:
                entry["active"] = False
        return catalog

    def _active_agent_clis(self) -> set[str]:
        """Agent-CLI connectors currently serving LLM traffic: the platform
        provider plus every enabled agent profile's provider override."""
        from codeforge.agents.specialists import ROLES
        from codeforge.integrations.agent_clis import PROVIDER_CONNECTORS
        providers = {self.settings.llm_provider}
        try:
            for role in list(ROLES) + ["test"]:
                profile = self.agent_profiles.get(role)
                if profile.get("enabled", True) and profile.get("provider"):
                    providers.add(profile["provider"])
        except Exception:  # profiles store unavailable — platform default only
            pass
        return {PROVIDER_CONNECTORS[p] for p in providers
                if p in PROVIDER_CONNECTORS}

    def set_pending_backend_overrides(self, **changes) -> dict:
        """Persist storage-backend edits. These own live DB state and cannot be
        hot-swapped, so they are saved and applied on the next restart."""
        changes = {k: v for k, v in changes.items()
                   if k in EDITABLE_BACKEND_FIELDS and v is not None}
        for field, allowed in BACKEND_CHOICES.items():
            if field in changes and changes[field] not in allowed:
                raise ValueError(
                    f"invalid {field}: {changes[field]!r}; allowed: {list(allowed)}")
        if "storage_purposes" in changes:
            parse_purpose_overrides(changes["storage_purposes"])  # raises on bad input
        save_overrides(self.settings.data_dir, changes)
        return {"restart_required": True,
                "saved": [k for k in changes if k not in SECRET_FIELDS]}

    def probe_embedder(self, provider: str = "", model: str = "", api_key: str = "",
                       dim: int = 0, base_url: str = "") -> dict:
        """Try a candidate embedding config without committing to it.

        Embedding backends can only change on restart (they own an index whose
        vectors have a fixed dimension), which makes a bad key or a typo'd model
        id an expensive mistake to discover: the server comes back up with a
        broken embedder and ingestion fails. So the UI tests first — same reason
        the LLM card has a Test button.

        The candidate settings are built in memory only; nothing is persisted and
        the live embedder is untouched.
        """
        import time as _time

        provider = (provider or self.settings.embedding_provider).strip()
        allowed = BACKEND_CHOICES["embedding_provider"]
        if provider not in allowed:
            raise ValueError(f"invalid embedding_provider: {provider!r}; allowed: {list(allowed)}")

        update: dict = {"embedding_provider": provider}
        if model:
            update["embedding_model"] = model
        if dim:
            update["embedding_dim"] = dim
        if api_key:
            key_field = {"openai": "openai_api_key", "gemini": "gemini_api_key"}.get(provider)
            if key_field:
                update[key_field] = _strip_invisible_chars(api_key)
        if base_url and provider == "ollama":
            update["ollama_url"] = _strip_invisible_chars(base_url)
        candidate = self.settings.model_copy(update=update)

        started = _time.perf_counter()
        try:
            embedder = create_embedder(candidate)
            doc = embedder.embed(["CodeForge embedding health check."])
            query = embedder.embed_query(["embedding health check"])
        except Exception as exc:                      # noqa: BLE001 — report, never raise
            return {"ok": False, "provider": provider, "model": model,
                    "error": f"{type(exc).__name__}: {exc}"[:400]}

        if not doc or not doc[0]:
            return {"ok": False, "provider": provider, "model": model,
                    "error": "provider returned an empty embedding"}

        # Ollama models absent from the known-model table report dim 0 until
        # probed; the probe call above resolves it, so read it back.
        resolve = getattr(embedder, "resolve_dim", None)
        if callable(resolve) and not embedder.dim:
            resolve()

        norm = math.sqrt(sum(v * v for v in doc[0]))
        asymmetric = bool(getattr(embedder, "asymmetric", False))
        # A real asymmetric provider must return different vectors for the same
        # text under the two task types; if it does not, the task-type hint is
        # being ignored and query-side accuracy is being left on the table.
        differs = bool(query and query[0] != doc[0])
        result = {
            "ok": True, "provider": provider, "model": embedder.name,
            "dim": embedder.dim, "latency_ms": round((_time.perf_counter() - started) * 1000),
            "normalized": abs(norm - 1.0) < 0.01,
            "asymmetric": asymmetric,
            "task_types_active": differs if asymmetric else None,
        }
        describe = getattr(embedder, "describe", None)
        if callable(describe):
            info = describe()
            result["rpm"], result["tpm"] = info.get("rpm", 0), info.get("tpm", 0)
            result["local"] = bool(info.get("local"))
            window = int(info.get("context_window") or 0)
            if window:
                result["context_window"] = window
                # A window narrower than the configured chunk means every chunk
                # is silently clipped. mxbai-embed-large's 512 tokens is the
                # common trap, being smaller than the 512-token default target
                # once the contextual prefix is added.
                target = int(getattr(self.settings, "chunk_target_tokens", 512) or 512)
                if window < target + 64:
                    result["window_warning"] = (
                        f"Model window is {window} tokens but chunks target {target}. "
                        f"Chunks will be truncated — lower chunk_target_tokens to "
                        f"about {max(64, window - 128)}.")

        current_dim = self.embedder.dim
        if embedder.dim != current_dim:
            result["reindex_required"] = True
            result["note"] = (
                f"Dimension changes from {current_dim} to {embedder.dim}. Existing "
                "vectors are unusable at the new size — reindex after restarting.")
        return result

    def reconfigure_embeddings(self, provider: str = "", model: str = "", dim: int = 0,
                               api_key: str = "", rpm: int | None = None,
                               tpm: int | None = None, base_url: str = "") -> dict:
        """Change the embedding configuration, hot-applying what is safe to.

        The distinction matters and is not obvious from the outside:

        * **Credentials and pacing** do not affect the vector space at all. A new
          key or a different rate limit produces the same embeddings from the
          same model, so the embedder is simply rebuilt in place and the change
          takes effect immediately.
        * **Provider, model or dimension** changes the vector space. Existing
          vectors become meaningless (or the wrong length outright), and the ANN
          index is typed to a fixed dimension. Hot-swapping would leave the
          index holding two incompatible embedding spaces at once, which is
          nearly impossible to diagnose from search results. Those are staged
          and applied on restart, followed by a reindex.

        Returns `restart_required` and `reindex_required` so the caller can say
        which of the two happened instead of guessing.
        """
        s = self.settings
        provider = (provider or s.embedding_provider).strip()
        allowed = BACKEND_CHOICES["embedding_provider"]
        if provider not in allowed:
            raise ValueError(f"invalid embedding_provider: {provider!r}; allowed: {list(allowed)}")
        model = (model or "").strip()
        key_field = {"openai": "openai_api_key", "gemini": "gemini_api_key"}.get(provider, "")

        space_changed = (provider != s.embedding_provider
                         or (bool(model) and model != s.embedding_model)
                         or (bool(dim) and dim != s.embedding_dim))

        persist: dict = {}
        if api_key and key_field:
            persist[key_field] = _strip_invisible_chars(api_key)
        if rpm is not None:
            persist["embedding_rpm"] = int(rpm)
        if tpm is not None:
            persist["embedding_tpm"] = int(tpm)
        # An endpoint move is not a vector-space change: the same model at a
        # different address produces the same embeddings, so it applies live.
        if base_url and provider == "ollama":
            persist["ollama_url"] = _strip_invisible_chars(base_url)

        if space_changed:
            staged = dict(persist)
            staged["embedding_provider"] = provider
            if model:
                staged["embedding_model"] = model
            if dim:
                staged["embedding_dim"] = dim
            save_overrides(s.data_dir, staged)
            # Credentials and pacing are not part of the vector space, so apply
            # them to the live settings even though the provider switch waits for
            # a restart. Otherwise the UI reports "no key saved" immediately after
            # the user saved one — technically true of the running config, and
            # actively misleading.
            if persist:
                self.settings = s.model_copy(update=persist)
                self._rebind_settings()
            return {"restart_required": True, "reindex_required": True,
                    "saved": [k for k in staged if k not in SECRET_FIELDS],
                    "credentials_saved": bool(api_key and key_field),
                    "note": "Embedding space changed. Restart, then reindex "
                            "(POST /api/knowledge/reindex) to rebuild vectors."}

        if not persist:
            raise ValueError("no embedding changes provided")

        # Same vector space — rebuild the embedder in place. Every holder gets the
        # new instance; a stale reference on the pipeline would keep writing
        # vectors with the old credentials.
        self.settings = s.model_copy(update=persist)
        self._rebind_settings()
        try:
            self.embedder = create_embedder(self.settings)
        except Exception as exc:                      # noqa: BLE001
            self.settings = s                         # roll back, keep serving
            self._rebind_settings()
            raise ValueError(f"embedding config rejected: {exc}") from exc
        self.pipeline.embedder = self.embedder
        self.retriever.embedder = self.embedder
        self.knowledge.embedder = self.embedder
        save_overrides(self.settings.data_dir, persist)
        return {"restart_required": False, "reindex_required": False,
                "saved": [k for k in persist if k not in SECRET_FIELDS],
                "retrieval": self.knowledge.describe_retrieval()}

    def reconfigure_trust(self, **changes) -> dict:
        """Apply trust-layer settings (the review jury) and persist them.

        The juror list is validated before anything is saved: an unknown
        provider is a typo the user should hear about now, not a juror that
        silently never sits. Whether each juror's *credentials* work is a
        separate, softer question — `jury.check()` answers it.
        """
        allowed = {"jury_jurors", "jury_auto"}
        changes = {k: v for k, v in changes.items() if k in allowed and v is not None}
        if not changes:
            raise ValueError("no trust settings provided")
        if "jury_jurors" in changes:
            from codeforge.trust.jury import known_llm_providers, parse_jurors
            text = str(changes["jury_jurors"]).strip()
            _, errors = parse_jurors(text, known_llm_providers())
            if errors:
                raise ValueError("; ".join(errors))
            changes["jury_jurors"] = text
        if "jury_auto" in changes:
            changes["jury_auto"] = bool(changes["jury_auto"])
        self.settings = self.settings.model_copy(update=changes)
        self._rebind_settings()
        save_overrides(self.settings.data_dir, changes)
        return self.jury.check()

    def reconfigure_retrieval(self, **changes) -> dict:
        """Apply retrieval/chunking tuning at runtime and persist it.

        Hot-applicable because nothing here owns database state: the knowledge
        service and retriever read these values at query time. The one caveat,
        returned to the caller rather than buried in a docstring, is that
        chunking changes only affect newly ingested documents — existing chunks
        keep their sizing until `POST /api/knowledge/reindex`.
        """
        changes = {k: v for k, v in changes.items()
                   if k in EDITABLE_RETRIEVAL_FIELDS and v is not None}
        if not changes:
            raise ValueError("no retrieval fields provided")
        for field, allowed in BACKEND_CHOICES.items():
            if field in changes and changes[field] not in allowed:
                raise ValueError(
                    f"invalid {field}: {changes[field]!r}; allowed: {list(allowed)}")
        self.settings = self.settings.model_copy(update=changes)
        self._rebind_settings()
        # Beyond the plain rebind: these two are *derived* from settings and
        # have to be rebuilt, not repointed.
        self.reranker = create_reranker(self.settings, self.llm)
        self.retriever.reranker = self.reranker
        self.knowledge.reranker = self.reranker
        self.knowledge.chunk_config = ChunkConfig.from_settings(self.settings)
        # The judge is derived from settings too, and is rebuilt rather than
        # repointed for the same reason the reranker is.
        self.evals.reconfigure(self.settings, self.llm)
        save_overrides(self.settings.data_dir, changes)
        chunk_changed = any(k.startswith("chunk_") for k in changes)
        return {"applied": list(changes),
                "reindex_recommended": chunk_changed,
                "retrieval": self.knowledge.describe_retrieval()}

    def settings_snapshot(self) -> dict:
        """Full settings view for the API/UI: active values, secret presence,
        the option catalog for dropdowns, and any edits pending a restart."""
        s = self.settings
        persisted = load_overrides(s.data_dir)
        pending = {k: persisted[k] for k in EDITABLE_BACKEND_FIELDS
                   if k in persisted and persisted[k] != getattr(s, k)
                   and k not in SECRET_FIELDS}
        return {
            "graph_backend": s.graph_backend, "vector_backend": s.vector_backend,
            "embedding_provider": s.embedding_provider, "embedding_model": s.embedding_model,
            "embedding_dim": s.embedding_dim,
            "embedding_rpm": s.embedding_rpm, "embedding_tpm": s.embedding_tpm,
            # NB: `ollama_url` is already exposed further down (it is shared with
            # the LLM provider) — the embeddings card reads that same value.
            "document_backend": s.document_backend, "cache_backend": s.cache_backend,
            "storage_purposes": s.storage_purposes,
            "storage": self.storage.describe(),
            "retrieval": self.knowledge.describe_retrieval(),
            "retrieval_hybrid": s.retrieval_hybrid,
            "retrieval_candidates": s.retrieval_candidates,
            "retrieval_neighbor_expansion": s.retrieval_neighbor_expansion,
            "rerank_provider": s.rerank_provider, "rerank_model": s.rerank_model,
            "rerank_candidates": s.rerank_candidates,
            "rerank_min_score": s.rerank_min_score,
            "hybrid_dense_weight": s.hybrid_dense_weight,
            "hybrid_lexical_weight": s.hybrid_lexical_weight,
            "chunk_target_tokens": s.chunk_target_tokens,
            "chunk_max_tokens": s.chunk_max_tokens,
            "chunk_overlap_tokens": s.chunk_overlap_tokens,
            "chunk_contextualize": s.chunk_contextualize,
            "llm_provider": s.llm_provider, "llm_model": s.llm_model,
            "chat_model": s.chat_model,
            "llm_max_tokens": s.llm_max_tokens, "bridge_url": s.bridge_url,
            "data_dir": str(s.data_dir),
            "pipeline_concurrency": s.pipeline_concurrency,
            "sync_interval_minutes": s.sync_interval_minutes,
            "include_git_history": s.include_git_history,
            "format_command": s.format_command, "test_command": s.test_command,
            "lint_command": s.lint_command,
            "static_analysis_command": s.static_analysis_command,
            "anthropic_key_set": bool(s.anthropic_api_key),
            "openai_key_set": bool(s.openai_api_key),
            "gemini_key_set": bool(s.gemini_api_key),
            "ollama_key_set": bool(s.ollama_api_key),
            "ollama_url": s.ollama_url,
            "neo4j_password_set": bool(s.neo4j_password),
            "github_configured": bool(s.github_token),
            "jira_configured": bool(s.jira_base_url),
            "slack_configured": bool(s.slack_webhook_url),
            "auth_enabled": bool(s.auth_token),
            "brand_name": s.brand_name, "brand_accent": s.brand_accent,
            "catalog": {
                "llm_providers": available_llm_providers(),
                "llm_models": known_models_by_provider(),
                "graph_backends": list(BACKEND_CHOICES["graph_backend"]),
                "vector_backends": list(BACKEND_CHOICES["vector_backend"]),
                "embedding_providers": list(BACKEND_CHOICES["embedding_provider"]),
                "document_backends": list(BACKEND_CHOICES["document_backend"]),
                "cache_backends": list(BACKEND_CHOICES["cache_backend"]),
                "rerank_providers": list(BACKEND_CHOICES["rerank_provider"]),
                "embedding_models": EMBEDDING_MODEL_CATALOG,
            },
            "pending_restart": pending,
        }

    def public_url(self, path: str = "") -> str:
        base = (self.settings.public_base_url
                or f"http://localhost:{self.settings.api_port}").rstrip("/")
        return f"{base}{path}"

    def _wire_notifications(self) -> None:
        # Always subscribe: the handlers read self.notifiers at event time, so
        # notifiers configured later (via the connectors UI) start working
        # without re-wiring.
        def on_gate(event: dict) -> None:
            for notifier in self._active_notifiers():
                notifier.notify(
                    f"CodeForge: approval needed ({event.get('gate')})",
                    f"Workflow {event.get('workflow_id')} is waiting for your review.")

        def on_done(event: dict) -> None:
            pr = event.get("pr") or {}
            for notifier in self._active_notifiers():
                notifier.notify("CodeForge: workflow completed",
                                f"Workflow {event.get('workflow_id')} finished.",
                                url=pr.get("url", ""))

        def on_flow_gate(event: dict) -> None:
            """Flow gates get interactive approvals: one-click signed links
            that resolve the gate straight from email/chat."""
            run_id, node_id = event.get("run_id", ""), event.get("node_id", "")
            token = self.approval_tokens.sign(run_id, node_id)
            link = self.public_url(f"/api/approvals/{token}")
            for notifier in self._active_notifiers():
                notifier.notify_approval(
                    "CodeForge: flow approval needed",
                    (f"Flow run {run_id} is paused at '{node_id}'.\n"
                     f"{event.get('message', '')}").strip(),
                    approve_url=f"{link}?action=approve",
                    reject_url=f"{link}?action=reject",
                    details_url=self.public_url("/flows"))

        def on_flow_finished(event: dict) -> None:
            """Runs tagged deliver=True (scheduled retainer runs) send their
            branded report as a signed 30-day link when they finish."""
            if event.get("status") not in ("completed", "failed"):
                return
            run_id = event.get("run_id", "")
            try:
                run = self.flow_runs.get(run_id)
            except KeyError:
                return
            if not (run.get("meta") or {}).get("deliver"):
                return
            from codeforge.flows.report import REPORT_CLAIM
            token = self.approval_tokens.sign(run_id, REPORT_CLAIM,
                                              ttl_s=30 * 24 * 3600)
            brand = self.settings.brand_name or "CodeForge"
            for notifier in self._active_notifiers():
                notifier.notify(
                    f"{brand}: {run.get('flow_name', 'workflow')} "
                    f"{event['status']}",
                    f"Scheduled run finished ({event['status']}). "
                    "The full report is linked below.",
                    url=self.public_url(f"/api/reports/{token}"))

        self.bus.subscribe("workflow.awaiting_approval", on_gate)
        self.bus.subscribe("workflow.completed", on_done)
        self.bus.subscribe("flow.awaiting_approval", on_flow_gate)
        self.bus.subscribe("flow.finished", on_flow_finished)
