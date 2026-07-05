"""Composition root. All dependency wiring happens here and only here —
every component receives its collaborators through the constructor, so any
piece can be swapped (config) or faked (tests)."""

from __future__ import annotations

from codeforge.agents.chat import ConversationManager
from codeforge.agents.executor import ExecutionEngine
from codeforge.agents.generator import CodeGenerator
from codeforge.agents.planner import Planner
from codeforge.agents.pr_manager import PRManager
from codeforge.agents.retriever import Retriever
from codeforge.agents.reviewer import Reviewer
from codeforge.agents.validator import Validator
from codeforge.config import Settings, load_settings
from codeforge.db import Database
from codeforge.events import EventBus
from codeforge.graph.base import create_graph_store
from codeforge.ingestion.pipeline import PipelineService
from codeforge.integrations.base import (create_git_provider, create_issue_tracker,
                                         create_notifiers)
from codeforge.llm.base import create_llm
from codeforge.observability import setup_logging
from codeforge.orchestrator.workflow import WorkflowEngine
from codeforge.vector.base import create_embedder, create_vector_store


class Container:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        setup_logging(self.settings.log_level, self.settings.log_json)
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)

        self.db = Database(self.settings.db_path)
        self.bus = EventBus()
        self.graph = create_graph_store(self.settings, db=self.db)
        self.vectors = create_vector_store(self.settings, db=self.db)
        self.embedder = create_embedder(self.settings)
        self.llm = create_llm(self.settings)

        self.pipeline = PipelineService(self.settings, self.db, self.graph,
                                        self.vectors, self.embedder, self.bus)

        self.retriever = Retriever(self.graph, self.vectors, self.embedder)
        for repo in self.db.query("SELECT id, local_path FROM repos"):
            self.retriever.set_repo_root(repo["id"], repo["local_path"])

        self.executor = ExecutionEngine(self.settings.workspaces_dir)
        self.git_provider = create_git_provider(self.settings)
        self.issue_tracker = create_issue_tracker(self.settings)
        self.notifiers = create_notifiers(self.settings)

        self.workflows = WorkflowEngine(
            db=self.db,
            retriever=self.retriever,
            planner=Planner(self.llm),
            generator=CodeGenerator(self.llm, self.retriever, self.executor),
            validator=Validator(self.executor, self.settings),
            reviewer=Reviewer(self.llm),
            pr_manager=PRManager(self.llm, self.git_provider),
            executor=self.executor,
            bus=self.bus,
            get_repo=self.pipeline.get_repo,
            max_retries=self.settings.max_generation_retries,
        )
        self.chat = ConversationManager(self.db, self.llm, self.retriever, self.graph,
                                        bus=self.bus)

        self._wire_notifications()

    def start_background(self) -> None:
        """Long-lived processes: scheduled sync + resuming interrupted workflows."""
        self.pipeline.start_scheduler()
        self.workflows.resume_all_after_restart()

    def _wire_notifications(self) -> None:
        if not self.notifiers:
            return

        def on_gate(event: dict) -> None:
            for notifier in self.notifiers:
                notifier.notify(
                    f"CodeForge: approval needed ({event.get('gate')})",
                    f"Workflow {event.get('workflow_id')} is waiting for your review.")

        def on_done(event: dict) -> None:
            pr = event.get("pr") or {}
            for notifier in self.notifiers:
                notifier.notify("CodeForge: workflow completed",
                                f"Workflow {event.get('workflow_id')} finished.",
                                url=pr.get("url", ""))

        self.bus.subscribe("workflow.awaiting_approval", on_gate)
        self.bus.subscribe("workflow.completed", on_done)
