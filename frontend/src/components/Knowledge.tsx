import { useEffect, useState } from "react";
import { api, Connector, KnowledgeEntry, KnowledgeHit } from "../api";

const SCOPES = ["personal", "team", "org"] as const;

export default function Knowledge() {
  const [scope, setScope] = useState<(typeof SCOPES)[number]>("personal");
  const [entries, setEntries] = useState<KnowledgeEntry[]>([]);
  const [expanded, setExpanded] = useState<string>("");
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<KnowledgeHit[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  // add-note form
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [tags, setTags] = useState("");

  // ingestion
  const [folder, setFolder] = useState("");
  const [docConnectors, setDocConnectors] = useState<Connector[]>([]);

  const refresh = () =>
    api.get<KnowledgeEntry[]>(`/api/knowledge/${scope}`).then(setEntries).catch(() => {});

  useEffect(() => { refresh(); }, [scope]);
  useEffect(() => {
    api.get<Connector[]>("/api/connectors")
      .then((cs) => setDocConnectors(cs.filter((c) => c.kind === "docs" && c.id !== "local_docs")))
      .catch(() => {});
  }, []);

  const flash = (msg: string) => { setStatus(msg); setTimeout(() => setStatus(""), 4000); };

  const add = async () => {
    if (!title.trim() || !content.trim()) return;
    setBusy(true);
    try {
      await api.post("/api/knowledge", {
        scope, title, content,
        tags: tags.split(",").map((t) => t.trim()).filter(Boolean),
      });
      setTitle(""); setContent(""); setTags("");
      refresh();
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  const remove = async (id: string) => {
    try { await api.del(`/api/knowledge/${scope}/${id}`); refresh(); }
    catch (e) { alert(e); }
  };

  const search = async () => {
    if (!query.trim()) { setHits(null); return; }
    setBusy(true);
    try { setHits(await api.post<KnowledgeHit[]>("/api/knowledge/search", { query, k: 10 })); }
    catch (e) { alert(e); } finally { setBusy(false); }
  };

  const ingest = async () => {
    if (!folder.trim()) return;
    setBusy(true);
    try {
      const r = await api.post<{ added: number }>("/api/knowledge/ingest-folder",
        { scope, folder });
      flash(`Ingested ${r.added} document(s) into ${scope}`);
      refresh();
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  const sync = async (id: string) => {
    setBusy(true);
    try {
      const r = await api.post<{ added: number; updated: number; unchanged: number }>(
        `/api/knowledge/sync/${id}`, { scope: "org", options: {} });
      flash(`${id}: ${r.added} added, ${r.updated} updated, ${r.unchanged} unchanged`);
      if (scope === "org") refresh();
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  return (
    <div>
      <h1>Knowledge</h1>

      <div className="row" style={{ marginBottom: 14 }}>
        <input style={{ flex: 1 }} placeholder="Search all scopes semantically…"
          value={query} onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && search()} />
        <button className="primary" disabled={busy} onClick={search}>Search</button>
        {hits !== null && <button onClick={() => { setHits(null); setQuery(""); }}>Clear</button>}
      </div>

      {hits !== null && (
        <div style={{ marginBottom: 18 }}>
          {hits.length === 0 && <div className="muted">No matches.</div>}
          {hits.map((h) => (
            <div key={`${h.scope}-${h.id}`} className="card">
              <div className="row spread">
                <strong>{h.title}</strong>
                <span className="row">
                  <span className="badge purple">{h.scope}</span>
                  <span className="badge">{h.score.toFixed(3)}</span>
                </span>
              </div>
              <div className="small muted" style={{ whiteSpace: "pre-wrap" }}>{h.excerpt}</div>
            </div>
          ))}
        </div>
      )}

      <div className="row" style={{ marginBottom: 14 }}>
        {SCOPES.map((s) => (
          <button key={s} className={scope === s ? "primary" : ""}
            onClick={() => setScope(s)}>{s}</button>
        ))}
        <span style={{ flex: 1 }} />
        {status && <span className="badge green">{status}</span>}
      </div>

      <div className="card">
        <strong>Add a note to {scope}</strong>
        <div className="row" style={{ margin: "8px 0" }}>
          <input style={{ flex: 2 }} placeholder="Title" value={title}
            onChange={(e) => setTitle(e.target.value)} />
          <input style={{ flex: 1 }} placeholder="tags, comma-separated" value={tags}
            onChange={(e) => setTags(e.target.value)} />
        </div>
        <textarea rows={3} style={{ width: "100%" }} placeholder="Content (markdown ok)"
          value={content} onChange={(e) => setContent(e.target.value)} />
        <div className="row" style={{ marginTop: 8 }}>
          <button className="primary" disabled={busy || !title.trim() || !content.trim()}
            onClick={add}>Save</button>
        </div>
      </div>

      <div className="card">
        <strong>Import documents</strong>
        <div className="row" style={{ marginTop: 8 }}>
          <input style={{ flex: 1 }} placeholder="/path/to/docs — Markdown, RST, TXT, PDF"
            value={folder} onChange={(e) => setFolder(e.target.value)} />
          <button disabled={busy || !folder.trim()} onClick={ingest}>
            Ingest into {scope}
          </button>
        </div>
        {docConnectors.length > 0 && (
          <div className="row" style={{ marginTop: 8 }}>
            {docConnectors.map((c) => (
              <button key={c.id} disabled={busy || !c.configured}
                title={c.configured ? `Sync ${c.title} pages into org`
                  : `Configure ${c.title} in Settings first`}
                onClick={() => sync(c.id)}>
                Sync {c.title} → org
              </button>
            ))}
          </div>
        )}
      </div>

      {entries.length === 0 && <div className="muted">No entries in {scope} yet.</div>}
      {entries.map((e) => (
        <div key={e.id} className="card">
          <div className="row spread">
            <strong style={{ cursor: "pointer" }}
              onClick={() => setExpanded(expanded === e.id ? "" : e.id)}>{e.title}</strong>
            <span className="row">
              {e.tags.map((t) => <span key={t} className="badge blue">{t}</span>)}
              {(e.source as { type?: string })?.type &&
                <span className="badge">{String((e.source as { type?: string }).type)}</span>}
              <button className="small" onClick={() => remove(e.id)}>Delete</button>
            </span>
          </div>
          {expanded === e.id && (
            <pre className="small" style={{ whiteSpace: "pre-wrap", overflow: "auto",
              maxHeight: 320 }}>{e.content}</pre>
          )}
        </div>
      ))}
    </div>
  );
}
