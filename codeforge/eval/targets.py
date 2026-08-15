"""The things an eval run measures.

A *target* runs one `TestCase` and reports what happened as a `Trace`. That is
the whole contract, and the discipline it enforces is that a target **never
scores anything**: metrics read traces, targets produce them. Keeping the two
apart is what lets the same knowledge base be measured by a different metric
set next quarter without re-running anything, and what stops a target from
quietly grading its own homework.

Two rules every target here obeys, because the runner depends on them:

* **A target does not raise.** An exception becomes `Trace(error=...)`. A run of
  200 cases must not die because case 37 hit a rate limit; it must report case
  37 as failed and carry on. `CaseResult.passed` already refuses to pass a case
  whose trace errored, so a swallowed exception cannot inflate a pass rate.
* **A target times itself.** `latency_ms` is measured around the *whole*
  execution including the failed path, since "it errored after 30 seconds" and
  "it errored immediately" are different bugs.

The targets differ in what they leave empty, and that is deliberate.
`KnowledgeRetrievalTarget` produces context and no output, which is the only way
to measure retrieval quality without a generator's prose confounding it;
`KnowledgeAnswerTarget` produces both, so groundedness is judged against exactly
the passages the answer was written from.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Protocol, runtime_checkable

from codeforge.eval.types import RetrievedChunk, TestCase, ToolCall, Trace

log = logging.getLogger("codeforge.eval.targets")

#: Matches `AnswerService.DEFAULT_K` and `search_chunks`' default. Repeated here
#: rather than imported so building a target never drags in the answer stack.
DEFAULT_K = 6

#: Error strings land in a stored document and are rendered in a table cell; a
#: full traceback belongs in the log, not in the run.
MAX_ERROR_CHARS = 500


@runtime_checkable
class EvalTarget(Protocol):
    """What the runner requires. Anything with a name and `run` qualifies —
    `CallableTarget` exists precisely so a plain function does too."""

    name: str

    def run(self, case: TestCase) -> Trace: ...


class _BaseTarget:
    """Timing and error containment, so no concrete target repeats them.

    Subclasses implement `_execute` and may raise freely; this wrapper is the
    single place where an exception is turned into a result. `latency_ms` is
    measured with `perf_counter` (monotonic) because a wall-clock adjustment
    mid-run would otherwise produce negative latencies.
    """

    name = "target"

    def run(self, case: TestCase) -> Trace:
        started = time.perf_counter()
        try:
            trace = self._execute(case)
        except Exception as exc:                 # noqa: BLE001 — see class docstring
            log.warning("target %s failed on case %s: %s", self.name, case.id, exc,
                        exc_info=True)
            trace = Trace(error=f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS])
        trace.latency_ms = (time.perf_counter() - started) * 1000.0
        return trace

    def _execute(self, case: TestCase) -> Trace:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Config worth recording on the run. Two runs of "the same target" with
        different `k` are not comparable, so the runner stores this."""
        return {"name": self.name}


# --------------------------------------------------------------------------
# Knowledge base
# --------------------------------------------------------------------------

class KnowledgeAnswerTarget(_BaseTarget):
    """`AnswerService.ask()` — retrieval *and* synthesis, the full user path.

    The abstention case is the subtle one. When the service declines to answer,
    `answered` is False but `output` is still the abstention sentence rather
    than an empty string, because that sentence is what the user sees and the
    hallucination metric has to be able to read it: an abstention scored against
    an empty output cannot be distinguished from a crash, and blanking it would
    turn the single most valuable correct behaviour into a missing datum.

    `context` is every retrieved source, not just the cited ones. Groundedness
    is judged against what the model was *shown*; scoring it against the
    post-hoc cited subset would mark an answer grounded whenever the model
    happened to cite whatever it invented from.
    """

    name = "knowledge_answer"

    def __init__(self, answers_service, scopes: list[str] | None = None,
                 k: int = DEFAULT_K):
        self.answers = answers_service
        self.scopes = list(scopes) if scopes else None
        self.k = int(k)

    def _execute(self, case: TestCase) -> Trace:
        answer = self.answers.ask(case.input, scopes=self.scopes, k=self.k)
        sources = list(getattr(answer, "sources", None) or [])
        cited = [s.n for s in sources if getattr(s, "cited", False)]
        return Trace(
            output=getattr(answer, "answer", "") or "",
            context=[_chunk_from_source(s) for s in sources],
            extra={
                "answered": bool(getattr(answer, "answered", False)),
                "cited": cited,
                "sources": len(sources),
                # A quote the model produced but that is not in the passage is a
                # fabrication the service already caught; carrying the count
                # means a metric (or a human) can see it without re-checking.
                "verified_quotes": sum(1 for s in sources
                                       if getattr(s, "quote_verified", False)),
                "warnings": list(getattr(answer, "warnings", None) or []),
                "strategy": dict(getattr(answer, "strategy", None) or {}),
            })

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "scopes": self.scopes, "k": self.k}


class KnowledgeRetrievalTarget(_BaseTarget):
    """`KnowledgeService.search_chunks()` — retrieval with no generation.

    `output` stays empty on purpose. Context relevance measured through the
    answer path tells you the pipeline is healthy but not *which half* is sick;
    run this target on the same dataset and the retrieval score moves on its own
    when the embedder, reranker or chunker changes, with no LLM in the loop to
    mask it (and no LLM cost, so this suite can run on every commit).
    """

    name = "knowledge_retrieval"

    def __init__(self, knowledge_service, scopes: list[str] | None = None,
                 k: int = DEFAULT_K):
        self.knowledge = knowledge_service
        self.scopes = list(scopes) if scopes else None
        self.k = int(k)

    def _execute(self, case: TestCase) -> Trace:
        hits = self.knowledge.search_chunks(case.input, scopes=self.scopes, k=self.k) or []
        return Trace(context=[_chunk_from_hit(h) for h in hits],
                     extra={"hits": len(hits), "scopes": self.scopes, "k": self.k})

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "scopes": self.scopes, "k": self.k}


def _chunk_from_source(source: Any) -> RetrievedChunk:
    """`AnswerSource` → `RetrievedChunk`, keeping the passage as stored.

    `excerpt` is used verbatim: it is the text the model was shown and the text
    a verified quote was located in, so re-deriving or truncating it here would
    break the only chain that makes a citation checkable.
    """
    return RetrievedChunk(
        text=getattr(source, "excerpt", "") or "",
        title=getattr(source, "title", "") or "",
        url=getattr(source, "url", "") or "",
        section=getattr(source, "section", "") or "",
        chunk_id=getattr(source, "chunk_id", "") or "",
        score=float(getattr(source, "score", 0.0) or 0.0))


def _chunk_from_hit(hit: dict) -> RetrievedChunk:
    """One `search_chunks` row → `RetrievedChunk`.

    `text` before `excerpt`: search returns the neighbour-expanded body as
    `text` and a 1,200-char display cut as `excerpt`, and judging groundedness
    against the display cut would flag a claim as unsupported purely because the
    supporting sentence fell off the end of a preview.
    """
    return RetrievedChunk(
        text=str(hit.get("text") or hit.get("excerpt") or ""),
        title=str(hit.get("title") or ""),
        url=str((hit.get("source") or {}).get("url", "") or hit.get("url") or ""),
        section=str(hit.get("section") or hit.get("citation") or ""),
        chunk_id=str(hit.get("chunk_id") or hit.get("id") or ""),
        score=float(hit.get("score") or 0.0))


# --------------------------------------------------------------------------
# Arbitrary callables
# --------------------------------------------------------------------------

class CallableTarget(_BaseTarget):
    """Wraps `fn(case) -> Trace | str | dict` so anything can be evaluated.

    The coercions exist so the cheapest possible target — a function that
    returns a string — is one line, which is what makes this framework usable
    on a prompt or a helper that has nothing to do with the knowledge base. A
    dict goes through `Trace.from_dict`, so a caller who wants tool calls or
    context writes them in the trace's own vocabulary rather than a second one
    invented here.
    """

    def __init__(self, name: str, fn: Callable[[TestCase], Any]):
        self.name = name or "callable"
        self.fn = fn

    def _execute(self, case: TestCase) -> Trace:
        return _coerce_trace(self.fn(case))


def _coerce_trace(value: Any) -> Trace:
    if isinstance(value, Trace):
        return value
    if isinstance(value, dict):
        return Trace.from_dict(value)
    if value is None:
        return Trace()
    return Trace(output=str(value))


# --------------------------------------------------------------------------
# The chat agent
# --------------------------------------------------------------------------

#: `ConversationManager._progress` formats a tool step as
#: ``running tool <name>(<hint>)…``. Parsing it is the only way to see the tool
#: from outside chat.py — see `ChatAgentTarget`'s docstring.
_TOOL_STEP_RE = re.compile(r"running tool\s+([A-Za-z0-9_]+)\s*\((.*)\)", re.DOTALL)


class ChatAgentTarget(_BaseTarget):
    """The real tool-using agent, end to end.

    Runs one case as one turn of a fresh conversation and returns the reply plus
    the tools the agent actually ran. A conversation per case is not incidental:
    `ConversationManager` feeds the last 20 messages back as history, so reusing
    one conversation would let case 5 answer from case 4's context and quietly
    turn a suite of independent questions into a single stateful transcript.

    **How tool calls are observed, and what is lost.** `ConversationManager`
    returns only the final reply; the tool-call JSON is consumed inside its loop
    and never persisted. What *is* observable is the step feed: `_progress()`
    records one `kind="tool"` step per executed call and one `kind="tool_result"`
    step for what it returned, publishes both on the event bus as
    `chat.progress`, and `_save()` writes the whole list onto the assistant
    message, where `history()` hands it back. This target reads the persisted
    steps and falls back to the bus feed for a manager wired without one.

    The honest limitations, none of which can be fixed without editing chat.py:

    * **Tool arguments are not recoverable.** The step line carries `_arg_hint`,
      the first non-empty field of the args in a fixed priority order, truncated
      to 60 characters — a display string, not the arguments. `ToolCall.args` is
      therefore left **empty**, and the hint is kept in `trace.extra`. A metric
      comparing `TestCase.expected_tool_args` structurally will find nothing to
      compare against this target; tool *names* and their *order* are reliable,
      `expected_tools` is scorable, and args are not. Filling `args` with the
      hint would be worse than leaving it empty, since it would read as
      structured data and score as a mismatch on every call.
    * **A rejected call leaves no step.** `_tool_is_justified()` can veto a
      requested tool before it runs; that emits a `kind="model"` step instead,
      so the trace shows what executed, not what the model asked for. For
      measuring behaviour that is the right reading, but it means this target
      cannot distinguish "never wanted the tool" from "wanted it and was vetoed".
    * **The step buffer is capped** (`MAX_TURN_STEPS`), so a pathological loop
      loses its oldest steps rather than growing without bound.

    Bus capture is filtered by `conversation_id`, so several cases evaluated in
    parallel do not collect each other's steps.
    """

    name = "chat_agent"

    def __init__(self, chat, *, repo_id: str | None = None, bus=None,
                 title: str = "eval"):
        self.chat = chat
        self.repo_id = repo_id
        self.bus = bus if bus is not None else getattr(chat, "bus", None)
        self.title = title

    def _execute(self, case: TestCase) -> Trace:
        conversation = self.chat.create(self.repo_id, title=self.title)
        cid = conversation["id"] if isinstance(conversation, dict) else str(conversation)

        captured: list[dict] = []
        unsubscribe = self._subscribe(cid, captured)
        try:
            reply = self.chat.send(cid, case.input, self.repo_id)
        finally:
            if unsubscribe is not None:
                unsubscribe()

        output = reply.get("reply", "") if isinstance(reply, dict) else str(reply)
        # Prefer the persisted steps: they are the complete record of the turn,
        # while the bus is live and lossy by design. Fall back to what we
        # captured when the manager has no history to read (or none recorded).
        steps = self._persisted_steps(cid) or captured
        calls, hints = _tool_calls_from_steps(steps)
        return Trace(output=output, tool_calls=calls,
                     extra={"conversation_id": cid, "steps": steps,
                            "tool_arg_hints": hints,
                            "tool_args_observable": False})

    def _subscribe(self, conversation_id: str, sink: list[dict]):
        if self.bus is None:
            return None

        def handler(event: dict) -> None:
            if event.get("conversation_id") == conversation_id:
                sink.append({"detail": event.get("detail", ""),
                             "kind": event.get("kind", "info"),
                             "ts": event.get("ts", 0.0)})

        try:
            return self.bus.subscribe("chat.progress", handler)
        except Exception:                        # noqa: BLE001 — capture is best effort
            log.debug("could not subscribe to chat.progress", exc_info=True)
            return None

    def _persisted_steps(self, conversation_id: str) -> list[dict]:
        try:
            history = self.chat.history(conversation_id, limit=20) or []
        except Exception:                        # noqa: BLE001 — fall back to the bus
            log.debug("reading chat history for %s failed", conversation_id, exc_info=True)
            return []
        for message in reversed(history):
            if message.get("role") == "assistant":
                return list(message.get("steps") or [])
        return []

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "repo_id": self.repo_id,
                "tool_args_observable": False}


def _tool_calls_from_steps(steps: list[dict]) -> tuple[list[ToolCall], list[str]]:
    """Step feed → tool calls, in execution order.

    A `tool_result` step is attached to the call it follows rather than becoming
    a call of its own; without the pairing, a trace of one tool invocation reads
    as two. `args` stays empty — see `ChatAgentTarget` for why the hint is not
    good enough to put there.
    """
    calls: list[ToolCall] = []
    hints: list[str] = []
    for step in steps:
        kind, detail = step.get("kind", ""), str(step.get("detail") or "")
        if kind == "tool":
            match = _TOOL_STEP_RE.search(detail)
            if match is None:
                continue
            calls.append(ToolCall(name=match.group(1)))
            hints.append(match.group(2).strip())
        elif kind == "tool_result" and calls and calls[-1].result is None:
            calls[-1].result = detail
    return calls, hints


# --------------------------------------------------------------------------
# Factory
# --------------------------------------------------------------------------

#: Names the API and the CLI use. Keep in step with `create_target`.
TARGET_NAMES = ("knowledge_answer", "knowledge_retrieval", "chat_agent")


def create_target(name: str, container, **config) -> EvalTarget:
    """Build a named target from the container's live services.

    The container is passed rather than the individual services so a target
    always measures the *configured* system — the same embedder, reranker and
    provider the product is serving with. An eval run against a hand-built stack
    measures the stack, not the product.
    """
    if name == "knowledge_answer":
        return KnowledgeAnswerTarget(container.answers,
                                     scopes=config.get("scopes"),
                                     k=int(config.get("k", DEFAULT_K)))
    if name == "knowledge_retrieval":
        return KnowledgeRetrievalTarget(container.knowledge,
                                        scopes=config.get("scopes"),
                                        k=int(config.get("k", DEFAULT_K)))
    if name == "chat_agent":
        return ChatAgentTarget(container.chat, repo_id=config.get("repo_id"),
                               bus=getattr(container, "bus", None))
    raise ValueError(f"unknown eval target {name!r}; known: {list(TARGET_NAMES)}")
