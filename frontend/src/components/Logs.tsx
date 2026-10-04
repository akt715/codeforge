import { useEffect, useRef, useState } from "react";
import { api, LogEntry, pollWhileVisible } from "../api";

const LEVELS = ["", "INFO", "WARNING", "ERROR"] as const;

export default function Logs() {
  const [lines, setLines] = useState<LogEntry[]>([]);
  const [level, setLevel] = useState<string>("");
  const [follow, setFollow] = useState(true);
  const boxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const load = () =>
      api.get<LogEntry[]>(`/api/logs?limit=300${level ? `&level=${level}` : ""}`)
        .then(setLines).catch(() => {});
    // Paused while the reader has scrolled away (follow off) or the tab is
    // hidden — it used to fetch 300 lines every 2 s regardless.
    if (!follow) { load(); return; }
    return pollWhileVisible(load, 2000);
  }, [level, follow]);

  useEffect(() => {
    if (follow && boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [lines, follow]);

  return (
    <div>
      <h1>Logs</h1>
      <div className="row" style={{ marginBottom: 12 }}>
        <select value={level} onChange={(e) => setLevel(e.target.value)}>
          {LEVELS.map((l) => <option key={l} value={l}>{l || "all levels"}</option>)}
        </select>
        <label className="row small muted" style={{ gap: 6 }}>
          <input type="checkbox" checked={follow}
            onChange={(e) => setFollow(e.target.checked)} />
          follow
        </label>
        <span className="muted small">{lines.length} lines · refreshes every 2s</span>
      </div>
      <div ref={boxRef} className="card"
        style={{ maxHeight: "calc(100vh - 180px)", overflowY: "auto", padding: 0 }}>
        {lines.length === 0 && <div className="muted" style={{ padding: 12 }}>No log entries.</div>}
        {lines.map((l) => (
          <div key={l.id} className="log-line">
            <span className="muted">{new Date(l.ts * 1000).toLocaleTimeString()} </span>
            <span className={l.level}>{l.level.padEnd(7)}</span>
            <span className="muted"> {l.logger} </span>
            {l.message}
          </div>
        ))}
      </div>
    </div>
  );
}
