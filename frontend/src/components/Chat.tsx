import { useEffect, useRef, useState } from "react";
import { api, BusEvent, Repo } from "../api";
import Markdown from "./Markdown";
import { Icon } from "./ui";
import { StudioView } from "./Flows";

interface Msg { role: string; content: string }
interface ProgressEvent { id: string; topic: string; conversation_id?: string; detail?: string }

/* A workflow the agent created/updated/ran during this conversation —
   rendered as a card under the turn it happened in (chat.flow_action bus). */
interface FlowCard {
  id: string; action: string; flowId: string; flowName: string;
  runId: string; anchor: number;
}

const CARD_LABEL: Record<string, string> = {
  created: "Created workflow", updated: "Updated workflow",
  run_started: "Started a run of",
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
  const [saved, setSaved] = useState<Set<number>>(new Set());
  const [flowCards, setFlowCards] = useState<FlowCard[]>([]);
  const bottom = useRef<HTMLDivElement>(null);
  const msgCount = useRef(0);
  msgCount.current = messages.length;

  const syncFlowCards = (cid: string) =>
    api.get<BusEvent[]>("/api/events?topic=chat.flow_action&limit=50").then((evs) => {
      const mine = evs.filter((e) => e.conversation_id === cid);
      setFlowCards((cards) => {
        const seen = new Set(cards.map((c) => c.id));
        const fresh = mine.filter((e) => !seen.has(e.id)).map((e) => ({
          id: e.id, action: e.action ?? "", flowId: e.flow_id ?? "",
          flowName: e.flow_name ?? "", runId: e.run_id ?? "",
          anchor: msgCount.current,
        }));
        return fresh.length ? [...cards, ...fresh] : cards;
      });
    }).catch(() => {});

  const saveToMemory = async (i: number, content: string) => {
    try {
      await api.post("/api/knowledge/save-response",
        { scope: "personal", content, conversation_id: convoId });
      setSaved((s) => new Set(s).add(i));
    } catch (e) { alert(e); }
  };

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, stage]);
  useEffect(() => {
    setConvoId(""); setMessages([]); setSaved(new Set()); setFlowCards([]);
  }, [repo?.id]);

  // While the agent works, stream its real progress (retrieval, tool calls,
  // model turns) from the event bus into the thinking indicator — and pick up
  // any workflows it creates/runs so their cards appear mid-turn.
  useEffect(() => {
    if (!busy || !convoId) return;
    const t = setInterval(() => {
      api.get<ProgressEvent[]>("/api/events?topic=chat.progress&limit=20").then((evs) => {
        const mine = evs.filter((e) => e.conversation_id === convoId);
        if (mine.length) setStage(mine[mine.length - 1].detail || "");
      }).catch(() => {});
      syncFlowCards(convoId);
    }, 500);
    return () => clearInterval(t);
  }, [busy, convoId]);

  const send = async () => {
    if (!text.trim() || !repo) return;
    const userText = text;
    setText("");
    setMessages((m) => [...m, { role: "user", content: userText }]);
    setBusy(true);
    setStage("starting…");
    let cid = convoId;
    try {
      if (!cid) {
        const convo = await api.post<{ id: string }>("/api/conversations",
          { repo_id: repo.id, title: userText.slice(0, 60) });
        cid = convo.id;
        setConvoId(cid);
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
      // catch a flow action that landed after the poll's last tick
      if (cid) syncFlowCards(cid);
    }
  };

  if (!repo) return <div className="muted">Add a repository first.</div>;

  return (
    <div>
      <h1>Agent Chat — {repo.name}</h1>
      <div className="chat-box">
        <div className="chat-messages">
          {messages.length === 0 && (
            <div className="muted">Ask anything about the codebase — the agent retrieves
              relevant code via vector + graph search before answering.</div>
          )}
          {messages.map((m, i) => (
            <div key={i}>
              <div className={`msg ${m.role}`}>
                {m.role === "assistant"
                  ? (
                    <>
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
              {flowCards.filter((c) => c.anchor === i + 1).map((c) => (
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
              ))}
            </div>
          ))}
          {busy && !streaming && (
            <div className="msg assistant thinking">
              <span className="dots"><span /><span /><span /></span>
              <span className="small">{stage || "thinking…"}</span>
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
            setConvoId(""); setMessages([]); setSaved(new Set()); setFlowCards([]);
          }}>New</button>
        </div>
      </div>
    </div>
  );
}
