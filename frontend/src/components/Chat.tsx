import { useEffect, useRef, useState } from "react";
import { api, BusEvent, FlowNode, FlowEdge, Repo } from "../api";
import Markdown from "./Markdown";
import { Icon, toast, confirmDialog } from "./ui";
import { StudioView } from "./Flows";

/* One thing the agent did on the way to an answer. `kind` drives how it is
   rendered — provenance (what it read, what a tool returned) reads differently
   from narration ("asking the model…"). */
interface ChatStep { detail: string; kind?: string; ts?: number }

interface Msg { role: string; content: string; steps?: ChatStep[] }
interface ConvoMeta { id: string; title?: string; created_at?: number }
interface ProgressEvent {
  id: string; topic: string; conversation_id?: string; detail?: string; kind?: string;
  ts?: number;   // server clock; the only thing that dates a step to a turn
}

/* The bus keeps a ring buffer, so this returns recent steps from *any* turn. */
const PROGRESS_EVENTS = "/api/events?topic=chat.progress&limit=20";

const STEP_ICON: Record<string, string> = {
  retrieval: "search", knowledge: "book", tool: "terminal",
  tool_result: "file", model: "cpu", info: "zap",
};

/* A workflow the agent created/updated/ran during this conversation —
   rendered as a card under the turn it happened in (chat.flow_action bus).
   Proposed drafts (state "pending") show a preview + Save/Discard; once the
   user saves or the draft is discarded/superseded the card flips state (which
   we also reconstruct from later created/draft_discarded events on reload). */
interface FlowCard {
  id: string; action: string; flowId: string; flowName: string;
  runId: string; anchor: number;
  draftId?: string; nodes?: FlowNode[]; edges?: FlowEdge[];
  requiredInputs?: string[]; description?: string;
  state?: "pending" | "saved" | "discarded";
}

const CARD_LABEL: Record<string, string> = {
  created: "Created workflow", updated: "Updated workflow",
  run_started: "Started a run of",
};

/* A connector write (Part 2) or RAG fix (Part 3) the agent proposed —
   rendered as an approval card under the turn it happened in, same
   chat.flow_action bus as workflow cards. Always starts "pending"; flips to
   "executed"/"discarded" in place when the matching *_executed/*_discarded
   event lands (also reconstructed on reload from those later events). */
interface PendingCard {
  id: string; pendingId: string; kind: "write" | "rag_fix"; anchor: number;
  tool?: string; connector?: string; preview: string;
  outcome?: Record<string, unknown>;
  state: "pending" | "executed" | "discarded";
}

const CONNECTOR_ICON: Record<string, string> = {
  github: "github", tracker: "tag", confluence: "book",
  cicd: "zap", notify: "bell",
};

const CONNECTOR_LABEL: Record<string, string> = {
  github: "GitHub", tracker: "Tracker", confluence: "Confluence",
  cicd: "CI/CD", notify: "Notification",
};

export default function Chat({ repo, onOpenStudio }: {
  repo: Repo | null; onOpenStudio?: (view: StudioView) => void;
}) {
  const [convoId, setConvoId] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [stage, setStage] = useState("");
  // Steps of the in-flight turn, and the bus-event ids already folded into
  // them — the poll re-reads the same window every tick, so without the set
  // every step would be appended several times.
  const [liveSteps, setLiveSteps] = useState<ChatStep[]>([]);
  const seenSteps = useRef<Set<string>>(new Set());
  /* Timestamp of the newest step that already existed when this turn started —
     the line between what this turn did and what earlier ones did. */
  const stepFloor = useRef(0);
  // Mirror of liveSteps for the send() closure, which is created before the
  // first step exists and would otherwise read an empty array at the end.
  const liveStepsRef = useRef<ChatStep[]>([]);
  const [saved, setSaved] = useState<Set<number>>(new Set());
  const [flowCards, setFlowCards] = useState<FlowCard[]>([]);
  const [pendingCards, setPendingCards] = useState<PendingCard[]>([]);
  const [history, setHistory] = useState<ConvoMeta[]>([]);
  const [loadingConvo, setLoadingConvo] = useState(false);
  // Deleting history is irreversible, so the panel is opt-in and the bulk
  // clear inside it is a second, separate confirmation.
  const [managing, setManaging] = useState(false);
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearing, setClearing] = useState(false);
  const [historyNote, setHistoryNote] = useState("");
  const bottom = useRef<HTMLDivElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  // Whether the user is parked at the bottom. Auto-scroll only when they are,
  // so scrolling up to re-read an earlier turn isn't yanked back mid-stream.
  const pinned = useRef(true);
  const prevLen = useRef(0);
  const msgCount = useRef(0);
  msgCount.current = messages.length;

  const onScroll = () => {
    const el = scroller.current;
    if (!el) return;
    pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  // Per-repo memory of the last conversation the user had open, so closing and
  // reopening the app (or switching repos and back) resumes where they left
  // off instead of starting blank. The full transcript lives in the DB; this
  // only remembers *which* conversation to reload. Chat works without a repo
  // too (general questions, knowledge base, connectors, flow authoring) — that
  // mode gets its own slot.
  const lastKey = repo ? `cf-chat-last-${repo.id}` : "cf-chat-last-global";

  const refreshHistory = (rid?: string) =>
    api.get<ConvoMeta[]>(rid ? `/api/conversations?repo_id=${rid}` : "/api/conversations")
      .then(setHistory).catch(() => setHistory([]));

  /* Reset the view when the conversation being deleted is the one on screen —
     otherwise the transcript stays up and the next message would be sent to an
     id the server has already forgotten. */
  const forgetIfOpen = (cid: string) => {
    if (convoId !== cid) return;
    setConvoId(""); setMessages([]); setFlowCards([]); setPendingCards([]);
    localStorage.removeItem(lastKey);
  };

  const deleteConversation = async (cid: string, title: string) => {
    if (!await confirmDialog(
      `Delete "${title || "Untitled"}"?\n\nThis removes the transcript and any `
      + "pending actions in it. It cannot be undone.")) return;
    try {
      const r = await api.del<{ messages: number }>(`/api/conversations/${cid}`);
      forgetIfOpen(cid);
      setHistoryNote(`Deleted "${(title || "Untitled").slice(0, 40)}" `
                     + `(${r.messages} message${r.messages === 1 ? "" : "s"}).`);
      refreshHistory(repo?.id);
    } catch (e) { setHistoryNote(String(e)); }
  };

  /* Scoped to the selected repo when there is one: "clear history" from inside
     a repo's chat should not silently take the conversations belonging to every
     other repo as well. */
  const clearAll = async (includeShared: boolean) => {
    setClearing(true);
    try {
      const params = new URLSearchParams({ confirm: "delete" });
      if (repo?.id) params.set("repo_id", repo.id);
      if (includeShared) params.set("include_shared", "true");
      const r = await api.del<{ deleted: number; preserved_shared: number }>(
        `/api/conversations?${params}`);
      setConvoId(""); setMessages([]); setFlowCards([]); setPendingCards([]);
      localStorage.removeItem(lastKey);
      setHistoryNote(
        `Deleted ${r.deleted} conversation${r.deleted === 1 ? "" : "s"}.`
        + (r.preserved_shared
            ? ` Kept ${r.preserved_shared} started from a shared link.` : ""));
      setConfirmClear(false);
      refreshHistory(repo?.id);
    } catch (e) { setHistoryNote(String(e)); } finally { setClearing(false); }
  };

  // Load a past conversation's transcript + its flow/pending cards so a resumed
  // chat shows everything, including previously proposed workflow/action cards.
  // `fromMemory` = we're auto-resuming a remembered id (vs. a deliberate pick);
  // an empty/missing transcript then means the pointer is stale, so we drop it
  // rather than leave the user staring at a blank "resumed" chat.
  const loadConversation = async (cid: string, fromMemory = false) => {
    if (!cid) return;
    setLoadingConvo(true);
    try {
      const msgs = await api.get<Msg[]>(`/api/conversations/${cid}/messages`);
      const shown = msgs.filter((m) => m.role === "user" || m.role === "assistant");
      // A bogus/deleted id returns [] with HTTP 200 (not a 404), so treat an
      // empty auto-resume as a stale pointer and fall back to a fresh chat.
      if (shown.length === 0 && fromMemory) {
        localStorage.removeItem(lastKey);
        setConvoId(""); setMessages([]);
        return;
      }
      setMessages(shown);
      setConvoId(cid);
      setSaved(new Set());
      setFlowCards([]); setPendingCards([]);
      localStorage.setItem(lastKey, cid);
      // rebuild cards from the persisted event stream for this conversation
      await syncCards(cid);
    } catch {
      // network/other error on a remembered id — clear it and start fresh
      if (fromMemory) localStorage.removeItem(lastKey);
      setConvoId(""); setMessages([]);
    } finally {
      setLoadingConvo(false);
    }
  };

  const syncFlowCards = (cid: string, prefetched?: BusEvent[]) =>
    (prefetched ? Promise.resolve(prefetched)
      : api.get<BusEvent[]>("/api/events?topic=chat.flow_action&limit=50")).then((evs) => {
      const mine = evs.filter((e) => e.conversation_id === cid);
      setFlowCards((cards) => {
        let next = cards;
        const seen = new Set(cards.map((c) => c.id));
        const byDraft = (list: FlowCard[], draftId?: string) =>
          draftId ? list.findIndex((c) => c.draftId === draftId) : -1;

        for (const e of mine) {
          const draftId = e.draft_id;
          // A save/discard/supersede resolves an earlier proposed card — flip
          // its state in place instead of stacking a new card, so a reload
          // shows the final state, not a stale pending preview.
          if ((e.action === "created" || e.action === "draft_discarded") && draftId) {
            const idx = byDraft(next, draftId);
            if (idx >= 0) {
              const patched = [...next];
              patched[idx] = e.action === "created"
                ? { ...patched[idx], state: "saved", flowId: e.flow_id ?? patched[idx].flowId }
                : { ...patched[idx], state: "discarded" };
              next = patched;
              seen.add(e.id);
              continue;
            }
          }
          if (seen.has(e.id)) continue;
          seen.add(e.id);
          next = [...next, {
            id: e.id, action: e.action ?? "", flowId: e.flow_id ?? "",
            flowName: e.flow_name ?? "", runId: e.run_id ?? "",
            anchor: msgCount.current, draftId,
            nodes: e.nodes, edges: e.edges,
            requiredInputs: e.required_inputs, description: e.description,
            state: e.action === "proposed" ? "pending" : undefined,
          }];
        }
        return next === cards ? cards : next;
      });
    }).catch(() => {});

  const syncPendingCards = (cid: string, prefetched?: BusEvent[]) =>
    (prefetched ? Promise.resolve(prefetched)
      : api.get<BusEvent[]>("/api/events?topic=chat.flow_action&limit=50")).then((evs) => {
      const mine = evs.filter((e) => e.conversation_id === cid);
      setPendingCards((cards) => {
        let next = cards;
        const seen = new Set(cards.map((c) => c.id));
        const byPending = (list: PendingCard[], pendingId?: string) =>
          pendingId ? list.findIndex((c) => c.pendingId === pendingId) : -1;

        for (const e of mine) {
          const pendingId = e.pending_id;
          // A write_executed/write_discarded (or the rag_fix equivalents)
          // resolves an earlier proposed card in place — same pattern as
          // flow drafts above, so a reload shows the final state.
          const resolves = e.action === "write_executed" || e.action === "write_discarded"
            || e.action === "rag_fix_executed" || e.action === "rag_fix_discarded";
          if (resolves && pendingId) {
            const idx = byPending(next, pendingId);
            if (idx >= 0) {
              const patched = [...next];
              patched[idx] = {
                ...patched[idx],
                state: e.action?.endsWith("executed") ? "executed" : "discarded",
                outcome: e.outcome ?? patched[idx].outcome,
              };
              next = patched;
              seen.add(e.id);
              continue;
            }
          }
          if (seen.has(e.id)) continue;
          seen.add(e.id);
          if (e.action === "write_proposed" && pendingId) {
            next = [...next, {
              id: e.id, pendingId, kind: "write", anchor: msgCount.current,
              tool: e.tool, connector: e.connector, preview: e.preview ?? "",
              state: "pending",
            }];
          } else if (e.action === "rag_fixes_proposed" && e.fixes) {
            for (const fix of e.fixes) {
              if (next.some((c) => c.pendingId === fix.pending_id)) continue;
              next = [...next, {
                id: `${e.id}:${fix.pending_id}`, pendingId: fix.pending_id,
                kind: "rag_fix", anchor: msgCount.current,
                preview: fix.preview, state: "pending",
              }];
            }
          }
        }
        return next === cards ? cards : next;
      });
    }).catch(() => {});

  // Flow cards and pending-action cards are both reconstructed from the same
  // chat.flow_action event stream, so fetch it once and feed both updaters
  // instead of hitting /api/events twice per tick.
  const syncCards = (cid: string) =>
    api.get<BusEvent[]>("/api/events?topic=chat.flow_action&limit=50")
      .then((evs) => { syncFlowCards(cid, evs); syncPendingCards(cid, evs); })
      .catch(() => {});

  const approvePending = async (card: PendingCard) => {
    try {
      const r = await api.post<{ outcome: Record<string, unknown> }>(
        `/api/conversations/${convoId}/pending/${card.pendingId}/approve`, {});
      setPendingCards((cards) => cards.map((c) =>
        c.id === card.id ? { ...c, state: "executed", outcome: r.outcome } : c));
    } catch (e) { toast(e, "error"); }
  };

  const discardPending = async (card: PendingCard) => {
    try {
      await api.post(`/api/conversations/${convoId}/pending/${card.pendingId}/discard`, {});
      setPendingCards((cards) => cards.map((c) =>
        c.id === card.id ? { ...c, state: "discarded" } : c));
    } catch (e) { toast(e, "error"); }
  };

  const saveDraft = async (card: FlowCard) => {
    try {
      const flow = await api.post<{ id: string }>(
        `/api/conversations/${convoId}/drafts/${card.draftId}/save`, {});
      setFlowCards((cards) => cards.map((c) =>
        c.id === card.id ? { ...c, state: "saved", flowId: flow.id } : c));
    } catch (e) { toast(e, "error"); }
  };

  const discardDraft = async (card: FlowCard) => {
    try {
      await api.post(`/api/conversations/${convoId}/drafts/${card.draftId}/discard`, {});
      setFlowCards((cards) => cards.map((c) =>
        c.id === card.id ? { ...c, state: "discarded" } : c));
    } catch (e) { toast(e, "error"); }
  };

  const saveToMemory = async (i: number, content: string) => {
    try {
      await api.post("/api/knowledge/save-response",
        { scope: "personal", content, conversation_id: convoId });
      setSaved((s) => new Set(s).add(i));
    } catch (e) { toast(e, "error"); }
  };

  // Smooth-scroll only when a *new* message is appended; during token streaming
  // jump instantly so we don't queue a smooth animation on every delta (jank).
  useEffect(() => {
    const grew = messages.length > prevLen.current;
    prevLen.current = messages.length;
    if (pinned.current) {
      bottom.current?.scrollIntoView({ behavior: grew ? "smooth" : "auto" });
    }
  }, [messages, stage]);
  // On repo change (and first mount): load this repo's conversation list and
  // resume the last-open conversation from the DB if one is remembered. This is
  // what makes chats survive an app restart — nothing is kept only in memory.
  useEffect(() => {
    setConvoId(""); setMessages([]); setSaved(new Set());
    setFlowCards([]); setPendingCards([]);
    refreshHistory(repo?.id);
    const last = localStorage.getItem(lastKey);
    if (last) loadConversation(last, true);
  }, [repo?.id]);

  // While the agent works, stream its real progress (retrieval, tool calls,
  // model turns) from the event bus into the thinking indicator — and pick up
  // any workflows it creates/runs, or writes/rag-fixes it proposes, so their
  // cards appear mid-turn.
  //
  // This poll is a *live preview*, not the record: a step shorter than one
  // interval never lands here. The complete trace is written onto the message
  // server-side and fetched once the turn ends (see attachTrace), so nothing
  // the agent did is lost just because it happened quickly.
  useEffect(() => {
    if (!busy || !convoId) return;
    const t = setInterval(() => {
      api.get<ProgressEvent[]>(PROGRESS_EVENTS).then((evs) => {
        const mine = evs.filter((e) => e.conversation_id === convoId
                                    && (e.ts ?? 0) > stepFloor.current);
        if (mine.length) setStage(mine[mine.length - 1].detail || "");
        const fresh = mine.filter((e) => !seenSteps.current.has(e.id));
        if (fresh.length) {
          fresh.forEach((e) => seenSteps.current.add(e.id));
          setLiveSteps((cur) => {
            const next = [...cur,
              ...fresh.map((e) => ({ detail: e.detail || "", kind: e.kind }))];
            liveStepsRef.current = next;
            return next;
          });
        }
      }).catch(() => {});
      syncCards(convoId);
    }, 500);
    return () => clearInterval(t);
  }, [busy, convoId]);

  /* Replace the polled preview with the authoritative trace the server stored
     alongside the answer. Silent on failure: a missing trace is a cosmetic
     loss, and must never turn a delivered answer into an error. */
  const attachTrace = async (cid: string) => {
    try {
      const msgs = await api.get<Msg[]>(`/api/conversations/${cid}/messages`);
      const last = [...msgs].reverse().find((m) => m.role === "assistant");
      if (!last?.steps?.length) return;
      setMessages((cur) => {
        const idx = cur.map((m) => m.role).lastIndexOf("assistant");
        if (idx < 0) return cur;
        const next = [...cur];
        next[idx] = { ...next[idx], steps: last.steps };
        return next;
      });
    } catch { /* keep the polled preview */ }
  };

  /* Anchor the live step feed to *this* turn.

     Every step of the conversation is still sitting in the bus's ring buffer,
     and the poll asks for the last 20 on the topic regardless of which turn
     produced them — they all carry this conversation's id, so filtering by
     conversation keeps them all. Forgetting which ids were seen is not enough
     on its own: the same ids come back on the very next fetch and, with no
     memory of them, read as new. So record where the buffer already ends and
     take only what is published after it.

     The floor goes to Infinity synchronously first, because the poll starts
     the moment `busy` flips and would otherwise get a tick in against the
     previous turn's floor while this fetch is still in flight. */
  const anchorSteps = async () => {
    stepFloor.current = Infinity;
    try {
      const evs = await api.get<ProgressEvent[]>(PROGRESS_EVENTS);
      seenSteps.current = new Set(evs.map((e) => e.id));
      stepFloor.current = evs.reduce((newest, e) => Math.max(newest, e.ts ?? 0), 0);
    } catch {
      /* Couldn't read the buffer. Drop back to id-dedup alone rather than
         leaving the floor at Infinity, which would swallow the whole turn's
         preview; ids are never reused, so the set still filters the replay. */
      stepFloor.current = 0;
    }
  };

  const send = async () => {
    if (!text.trim()) return;
    const userText = text;
    setText("");
    setMessages((m) => [...m, { role: "user", content: userText }]);
    setBusy(true);
    setStage("starting…");
    setLiveSteps([]);
    liveStepsRef.current = [];
    void anchorSteps();
    let cid = convoId;
    try {
      if (!cid) {
        const convo = await api.post<{ id: string }>("/api/conversations",
          { repo_id: repo?.id ?? null, title: userText.slice(0, 60) });
        cid = convo.id;
        setConvoId(cid);
        localStorage.setItem(lastKey, cid);   // resume this one next time
        refreshHistory(repo?.id);
      }
      let started = false;
      let error = "";
      await api.postStream(`/api/conversations/${cid}/messages/stream`, { text: userText }, (evt) => {
        if (evt.type === "delta") {
          if (!started) {
            started = true;
            setStreaming(true);
            setStage("");
            setMessages((m) => [...m, { role: "assistant", content: evt.text }]);
          } else {
            setMessages((m) => {
              const next = [...m];
              next[next.length - 1] = { ...next[next.length - 1], content: next[next.length - 1].content + evt.text };
              return next;
            });
          }
        } else if (evt.type === "error") {
          error = evt.error;
        }
      });
      if (error) {
        setMessages((m) => started
          ? [...m.slice(0, -1), { role: "assistant", content: `Error: ${error}` }]
          : [...m, { role: "assistant", content: `Error: ${error}` }]);
      }
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", content: `Error: ${e}` }]);
    } finally {
      setBusy(false); setStreaming(false); setStage("");
      // Keep the polled steps on the answer straight away so the trace never
      // blinks out between the last token and the fetch below replacing it
      // with the server's complete version.
      setMessages((m) => {
        const idx = m.map((x) => x.role).lastIndexOf("assistant");
        if (idx < 0 || liveStepsRef.current.length === 0) return m;
        const next = [...m];
        next[idx] = { ...next[idx], steps: liveStepsRef.current };
        return next;
      });
      // catch a flow action / write proposal that landed after the poll's last tick
      if (cid) { syncCards(cid); attachTrace(cid); }
    }
  };

  return (
    <div>
      <div className="row spread" style={{ alignItems: "center" }}>
        <h1 style={{ margin: 0 }}>Agent Chat{repo ? ` — ${repo.name}` : ""}</h1>
        {history.length > 0 && (
          // Resume any past conversation for this repo. They persist in the DB,
          // so this list survives restarts; picking one reloads its transcript.
          <select value={convoId} disabled={busy || loadingConvo}
            title={busy ? "wait for the current reply to finish"
                        : "Resume a previous conversation"}
            onChange={(e) => e.target.value
              ? loadConversation(e.target.value)
              : (setConvoId(""), setMessages([]), setFlowCards([]),
                 setPendingCards([]), localStorage.removeItem(lastKey))}>
            <option value="">＋ New conversation</option>
            {history.map((h) => (
              <option key={h.id} value={h.id}>
                {(h.title || "Untitled").slice(0, 48)}
                {h.created_at ? ` · ${new Date(h.created_at * 1000).toLocaleDateString()}` : ""}
              </option>
            ))}
          </select>
        )}
        {history.length > 0 && (
          <button className="small" disabled={busy}
            title="Delete individual conversations, or clear the whole history"
            onClick={() => { setManaging(!managing); setConfirmClear(false); }}>
            <Icon name="trash" size={13} /> Manage history
          </button>
        )}
      </div>

      {managing && (
        <div className="card" style={{ marginTop: 10 }}>
          <div className="row spread" style={{ alignItems: "center" }}>
            <strong>Chat history</strong>
            <span className="small muted">
              {history.length} conversation{history.length === 1 ? "" : "s"}
              {repo ? ` in ${repo.name}` : ""}
            </span>
          </div>

          {historyNote && (
            <div className="small" style={{ marginTop: 6 }}>
              <span className="badge green">done</span> {historyNote}
            </div>
          )}

          <div style={{ maxHeight: 240, overflowY: "auto", margin: "8px 0" }}>
            {history.map((h) => (
              <div key={h.id} className="row spread"
                style={{ alignItems: "center", padding: "4px 0",
                         borderBottom: "1px solid var(--border, rgba(127,127,127,0.2))" }}>
                <span className="small" style={{ overflow: "hidden",
                                                 textOverflow: "ellipsis",
                                                 whiteSpace: "nowrap" }}>
                  {h.title || "Untitled"}
                  {h.id === convoId && <span className="badge blue"
                    style={{ marginLeft: 6 }}>open</span>}
                </span>
                <span className="row" style={{ flexShrink: 0 }}>
                  {h.created_at && (
                    <span className="small muted">
                      {new Date(h.created_at * 1000).toLocaleDateString()}
                    </span>
                  )}
                  <button className="small" disabled={busy}
                    title="Delete this conversation"
                    onClick={() => deleteConversation(h.id, h.title || "")}>
                    <Icon name="trash" size={12} />
                  </button>
                </span>
              </div>
            ))}
          </div>

          {/* Two steps, deliberately. The first click only reveals the choice;
              nothing is destroyed until a second, explicitly labelled one. */}
          {!confirmClear ? (
            <button className="small" disabled={busy || history.length === 0}
              onClick={() => setConfirmClear(true)}>
              Clear all history{repo ? ` for ${repo.name}` : ""}…
            </button>
          ) : (
            <div>
              <div className="small" style={{ marginBottom: 6 }}>
                <span className="badge red">irreversible</span>{" "}
                Delete {repo ? `every conversation in ${repo.name}` : "every conversation"},
                including transcripts and any pending actions inside them?
                Conversations started from a shared link are kept unless you
                choose otherwise.
              </div>
              <div className="row">
                <button className="small" disabled={clearing}
                  onClick={() => setConfirmClear(false)}>Cancel</button>
                <button className="small" disabled={clearing}
                  onClick={() => clearAll(false)}>
                  {clearing ? "Deleting…" : "Delete my conversations"}
                </button>
                <button className="small" disabled={clearing}
                  title="Also delete conversations visitors started through a shared link"
                  onClick={() => clearAll(true)}>
                  {clearing ? "Deleting…" : "Delete everything, including shared"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
      <div className="chat-box">
        <div className="chat-messages" ref={scroller} onScroll={onScroll}>
          {loadingConvo && <div className="muted">Loading conversation…</div>}
          {!loadingConvo && messages.length === 0 && (
            <div className="chat-empty">
              <div className="chat-empty-icon"><Icon name="message" size={22} /></div>
              <h3>{repo ? `Ask about ${repo.name}` : "Start a conversation"}</h3>
              <p className="muted">{repo
                ? "The agent retrieves relevant code via vector + graph search before answering."
                : "Knowledge base, connectors, workflow authoring — select a repository above to also ground answers in its code."}</p>
              <div className="chat-empty-suggest">
                {(repo
                  ? ["How does authentication work?", "Where is payment refund logic?",
                     "Summarize recent changes to this repo"]
                  : ["What connectors are configured?", "List my Jira boards",
                     "Build a code-review workflow"]
                ).map((s) => (
                  <button key={s} className="chat-suggest-chip" onClick={() => setText(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) => (
            <div key={i}>
              <div className={`msg ${m.role}`}>
                {m.role === "assistant"
                  ? (
                    <>
                      {m.steps && m.steps.length > 0 && <StepTrace steps={m.steps} />}
                      <Markdown>{m.content}</Markdown>
                      {!m.content.startsWith("Error:") && (
                        <div className="row" style={{ justifyContent: "flex-end", marginTop: 4 }}>
                          <button className="small" disabled={saved.has(i)}
                            title="Save this response to your personal knowledge store"
                            onClick={() => saveToMemory(i, m.content)}>
                            {saved.has(i) ? "✓ saved to memory" : "Save to memory"}
                          </button>
                        </div>
                      )}
                    </>
                  )
                  : m.content}
              </div>
              {flowCards
                .filter((c) => c.anchor === i + 1 && c.action !== "draft_discarded")
                .map((c) => (c.action === "proposed"
                  ? <DraftCard key={c.id} card={c} onOpenStudio={onOpenStudio}
                      onSave={() => saveDraft(c)} onDiscard={() => discardDraft(c)} />
                  : (
                    <div key={c.id} className="flow-card">
                      <Icon name="zap" />
                      <span>{CARD_LABEL[c.action] ?? c.action}{" "}
                        <b>{c.flowName || c.flowId}</b></span>
                      <span style={{ flex: 1 }} />
                      {c.runId
                        ? <button className="small" onClick={() =>
                            onOpenStudio?.({ kind: "run", runId: c.runId })}>
                            View run</button>
                        : <button className="small" onClick={() =>
                            onOpenStudio?.({ kind: "edit", flowId: c.flowId })}>
                            Open in Studio</button>}
                    </div>
                  )))}
              {pendingCards
                .filter((c) => c.anchor === i + 1)
                .map((c) => (
                  <PendingActionCard key={c.id} card={c}
                    onApprove={() => approvePending(c)}
                    onDiscard={() => discardPending(c)} />
                ))}
            </div>
          ))}
          {busy && !streaming && (
            <div className="msg assistant thinking" style={{ display: "block" }}>
              <div className="row" style={{ gap: 8 }}>
                <span className="dots"><span /><span /><span /></span>
                <span className="small">{stage || "thinking…"}</span>
              </div>
              {/* Everything already done this turn, newest last. The single
                  stage line above says what is happening *now*; this says what
                  it took to get here, which is the part that answers "why is
                  this slow?" and "did it actually look at my docs?". */}
              {liveSteps.length > 0 && (
                <div style={{ marginTop: 6 }}>
                  {liveSteps.map((s, n) => <StepRow key={n} step={s} />)}
                </div>
              )}
            </div>
          )}
          <div ref={bottom} />
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <input style={{ flex: 1 }} placeholder="How does authentication work?"
            value={text} onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !busy && send()} />
          <button className="primary" disabled={busy} onClick={send}>Send</button>
          <button onClick={() => {
            setConvoId(""); setMessages([]); setSaved(new Set());
            setFlowCards([]); setPendingCards([]);
            if (repo) localStorage.removeItem(lastKey);   // next msg starts fresh
          }}>New</button>
        </div>
      </div>
    </div>
  );
}

/* One line of the agent's account of itself. `tool_result` is monospaced
   because it is quoted output rather than narration, and the distinction is
   what lets you skim a trace for what came back. */
function StepRow({ step }: { step: ChatStep }) {
  const kind = step.kind || "info";
  return (
    <div className="row small muted" style={{ gap: 6, alignItems: "flex-start",
      padding: "1px 0" }}>
      <Icon name={STEP_ICON[kind] ?? "zap"} size={13} />
      <span className={kind === "tool_result" ? "mono" : ""}
        style={{ whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{step.detail}</span>
    </div>
  );
}

/* The finished trace, collapsed by default.

   Collapsed is the right default because the answer is what was asked for and
   the trace is evidence for it — but it stays one click away on every message,
   forever, rather than vanishing when the turn ends. The summary names the
   concrete things done (tools run, sources read) instead of just a count, so
   the common question "did it actually search my documents?" is answered
   without expanding anything. */
function StepTrace({ steps }: { steps: ChatStep[] }) {
  const [open, setOpen] = useState(false);
  const tools = steps.filter((s) => s.kind === "tool").length;
  const read = steps.filter((s) => s.kind === "retrieval" || s.kind === "knowledge").length;
  const parts = [
    `${steps.length} step${steps.length === 1 ? "" : "s"}`,
    tools ? `${tools} tool call${tools === 1 ? "" : "s"}` : "",
    read ? `${read} lookup${read === 1 ? "" : "s"}` : "",
  ].filter(Boolean);
  return (
    <div style={{ marginBottom: 6 }}>
      <button className="small" onClick={() => setOpen(!open)}
        title="What the agent did to produce this answer">
        <Icon name={open ? "minus" : "plus"} size={12} /> Behind the scenes · {parts.join(" · ")}
      </button>
      {open && (
        <div style={{ marginTop: 4, paddingLeft: 4,
          borderLeft: "2px solid var(--border, #ccc)" }}>
          {steps.map((s, i) => <StepRow key={i} step={s} />)}
        </div>
      )}
    </div>
  );
}

/* Read-only preview of a proposed workflow: a small SVG mini-graph laid out
   from the nodes' normalized x/y (left→right), plus name/description, the
   run inputs it needs, and Save/Discard. Deliberately self-contained — it does
   not use the full FlowCanvas. */
function DraftCard({ card, onSave, onDiscard, onOpenStudio }: {
  card: FlowCard;
  onSave: () => void; onDiscard: () => void;
  onOpenStudio?: (view: StudioView) => void;
}) {
  const state = card.state ?? "pending";
  const inputs = card.requiredInputs ?? [];
  return (
    <div className={`flow-draft${state === "discarded" ? " discarded" : ""}`}>
      <div className="fd-head">
        <Icon name="zap" />
        <span className="fd-title">{card.flowName || "Proposed workflow"}</span>
        <span className="fd-pill">
          {state === "saved" ? "saved" : state === "discarded" ? "discarded" : "proposed"}
        </span>
      </div>
      {card.description && <div className="fd-desc">{card.description}</div>}
      <MiniGraph nodes={card.nodes ?? []} edges={card.edges ?? []} />
      {inputs.length > 0 && (
        <div className="fd-inputs small">
          Needs inputs: {inputs.map((k, idx) => (
            <span key={k}>{idx > 0 ? " " : ""}<code>{k}</code></span>
          ))}
        </div>
      )}
      <div className="fd-actions">
        {state === "pending" && <>
          <button className="primary small" onClick={onSave}>
            <Icon name="check" /> Save to Studio</button>
          <button className="small" onClick={onDiscard}>Discard</button>
        </>}
        {state === "saved" && (
          <button className="small" onClick={() =>
            onOpenStudio?.({ kind: "edit", flowId: card.flowId })}>
            Open in Studio</button>
        )}
        {state === "discarded" && <span className="muted small">Draft discarded</span>}
      </div>
    </div>
  );
}

/* Approval card for a connector write (Part 2) or a RAG fix (Part 3) — always
   starts "pending" showing the human-readable preview the backend rendered,
   flips to "executed"/"discarded" once the user acts. Reuses .flow-draft
   styling (same propose-then-approve shape as workflow drafts) with a
   `.pending-action` variant for the connector-icon header. */
function PendingActionCard({ card, onApprove, onDiscard }: {
  card: PendingCard; onApprove: () => void; onDiscard: () => void;
}) {
  const icon = card.connector ? CONNECTOR_ICON[card.connector] ?? "zap" : "database";
  const label = card.kind === "rag_fix"
    ? "RAG fix"
    : CONNECTOR_LABEL[card.connector ?? ""] ?? card.connector ?? "Connector write";
  return (
    <div className={`flow-draft pending-action${card.state === "discarded" ? " discarded" : ""}`}>
      <div className="fd-head">
        <Icon name={icon} />
        <span className="fd-title">{label}</span>
        <span className="fd-pill">
          {card.state === "executed" ? "executed"
            : card.state === "discarded" ? "discarded" : "proposed"}
        </span>
      </div>
      <div className="fd-desc pending-action-preview">{card.preview}</div>
      {card.state === "executed" && card.outcome && (
        <div className="fd-inputs small">
          {(card.outcome.url as string)
            ? <a href={card.outcome.url as string} target="_blank" rel="noreferrer">
                view result</a>
            : <span className="muted">{JSON.stringify(card.outcome)}</span>}
        </div>
      )}
      <div className="fd-actions">
        {card.state === "pending" && <>
          <button className="primary small" onClick={onApprove}>
            <Icon name="check" /> Approve</button>
          <button className="small" onClick={onDiscard}>Discard</button>
        </>}
        {card.state === "executed" && <span className="muted small">Done</span>}
        {card.state === "discarded" && <span className="muted small">Discarded</span>}
      </div>
    </div>
  );
}

function MiniGraph({ nodes, edges }: { nodes: FlowNode[]; edges: FlowEdge[] }) {
  if (nodes.length === 0) return null;
  // Normalized x/y come left→right from the backend layout; scale the bounding
  // box into a compact viewport.
  const NW = 96, NH = 30, PAD = 14;
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const spanX = maxX - minX || 1, spanY = maxY - minY || 1;
  // target a wide, short strip; cap width so it never overflows the card
  const W = Math.min(560, 120 + spanX * 0.6);
  const H = 60 + spanY * 0.6;
  const pos = (n: FlowNode) => ({
    x: PAD + ((n.x - minX) / spanX) * (W - 2 * PAD - NW),
    y: PAD + ((n.y - minY) / spanY) * (H - 2 * PAD - NH),
  });
  const byId: Record<string, FlowNode> = {};
  nodes.forEach((n) => { byId[n.id] = n; });
  const trunc = (s: string) => (s.length > 14 ? s.slice(0, 13) + "…" : s);
  return (
    <svg className="fd-mini" viewBox={`0 0 ${W} ${H}`} width="100%"
      height={H} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      <defs>
        <marker id="fd-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3"
          orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="var(--muted)" /></marker>
      </defs>
      {edges.map((e, i) => {
        const s = byId[e.source], t = byId[e.target];
        if (!s || !t) return null;
        const a = pos(s), b = pos(t);
        return <line key={i} x1={a.x + NW} y1={a.y + NH / 2}
          x2={b.x} y2={b.y + NH / 2} stroke="var(--muted)" strokeWidth={1.2}
          markerEnd="url(#fd-arrow)" />;
      })}
      {nodes.map((n) => {
        const p = pos(n);
        return (
          <g key={n.id}>
            <rect x={p.x} y={p.y} width={NW} height={NH} rx={7}
              fill="var(--bg2)" stroke="var(--primary)" strokeWidth={1} />
            <text x={p.x + NW / 2} y={p.y + NH / 2 + 4} textAnchor="middle"
              fontSize={11} fill="var(--fg)">{trunc(n.label || n.id)}</text>
          </g>
        );
      })}
    </svg>
  );
}
