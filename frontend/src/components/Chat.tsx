import { useEffect, useRef, useState } from "react";
import { api, Repo } from "../api";
import Markdown from "./Markdown";

interface Msg { role: string; content: string }
interface ProgressEvent { id: string; topic: string; conversation_id?: string; detail?: string }

export default function Chat({ repo }: { repo: Repo | null }) {
  const [convoId, setConvoId] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [stage, setStage] = useState("");
  const [saved, setSaved] = useState<Set<number>>(new Set());
  const bottom = useRef<HTMLDivElement>(null);

  const saveToMemory = async (i: number, content: string) => {
    try {
      await api.post("/api/knowledge/save-response",
        { scope: "personal", content, conversation_id: convoId });
      setSaved((s) => new Set(s).add(i));
    } catch (e) { alert(e); }
  };

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, stage]);
  useEffect(() => { setConvoId(""); setMessages([]); setSaved(new Set()); }, [repo?.id]);

  // While the agent works, stream its real progress (retrieval, tool calls,
  // model turns) from the event bus into the thinking indicator.
  useEffect(() => {
    if (!busy || !convoId) return;
    const t = setInterval(() => {
      api.get<ProgressEvent[]>("/api/events?topic=chat.progress&limit=20").then((evs) => {
        const mine = evs.filter((e) => e.conversation_id === convoId);
        if (mine.length) setStage(mine[mine.length - 1].detail || "");
      }).catch(() => {});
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
    try {
      let cid = convoId;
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
    } finally { setBusy(false); setStreaming(false); setStage(""); }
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
            <div key={i} className={`msg ${m.role}`}>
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
          <button onClick={() => { setConvoId(""); setMessages([]); setSaved(new Set()); }}>New</button>
        </div>
      </div>
    </div>
  );
}
