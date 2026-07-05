import { useEffect, useRef, useState } from "react";
import { api, Repo } from "../api";

interface Msg { role: string; content: string }

export default function Chat({ repo }: { repo: Repo | null }) {
  const [convoId, setConvoId] = useState("");
  const [messages, setMessages] = useState<Msg[]>([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);
  useEffect(() => { setConvoId(""); setMessages([]); }, [repo?.id]);

  const send = async () => {
    if (!text.trim() || !repo) return;
    const userText = text;
    setText("");
    setMessages((m) => [...m, { role: "user", content: userText }]);
    setBusy(true);
    try {
      let cid = convoId;
      if (!cid) {
        const convo = await api.post<{ id: string }>("/api/conversations",
          { repo_id: repo.id, title: userText.slice(0, 60) });
        cid = convo.id;
        setConvoId(cid);
      }
      const out = await api.post<{ reply: string }>(
        `/api/conversations/${cid}/messages`, { text: userText });
      setMessages((m) => [...m, { role: "assistant", content: out.reply }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", content: `Error: ${e}` }]);
    } finally { setBusy(false); }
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
            <div key={i} className={`msg ${m.role}`}>{m.content}</div>
          ))}
          {busy && <div className="msg assistant muted">thinking…</div>}
          <div ref={bottom} />
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <input style={{ flex: 1 }} placeholder="How does authentication work?"
            value={text} onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !busy && send()} />
          <button className="primary" disabled={busy} onClick={send}>Send</button>
          <button onClick={() => { setConvoId(""); setMessages([]); }}>New</button>
        </div>
      </div>
    </div>
  );
}
