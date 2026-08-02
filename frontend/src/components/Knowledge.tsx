import { useEffect, useRef, useState } from "react";
import {
  api, Connector, KnowledgeEntry, KnowledgeHit, KnowledgeUploadResult,
  ResolveResult,
} from "../api";
import KnowledgeSources from "./KnowledgeSources";
import { Icon } from "./ui";

const SCOPES = ["personal", "team", "org"] as const;

/* One dropped/picked file on its way into a scope. `skipped` and `error` are
   terminal states the user must be able to see after the fact — a file the
   server refused is the failure this page exists to make visible. */
type UploadStatus = "pending" | "uploading" | "added" | "skipped" | "error";

interface UploadItem {
  id: number; name: string; size: number;
  status: UploadStatus; percent: number; detail: string;
}

let uploadSeq = 0;

const humanSize = (n: number) =>
  n >= 1_048_576 ? `${(n / 1_048_576).toFixed(1)} MB`
  : n >= 1024 ? `${Math.round(n / 1024)} KB` : `${n} B`;

const STATUS_BADGE: Record<UploadStatus, string> = {
  pending: "", uploading: "blue", added: "green", skipped: "amber", error: "red",
};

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

  // upload
  const [url, setUrl] = useState("");
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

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

  const patchUpload = (id: number, patch: Partial<UploadItem>) =>
    setUploads((cur) => cur.map((u) => (u.id === id ? { ...u, ...patch } : u)));

  /* Ingest a web or Confluence page by URL.
     `/api/resolve` is the smart-paste endpoint the Studio context picker uses;
     it fetches the page, extracts the text and upserts it as `url:<address>`.
     Nothing about it was Studio-specific — it was simply the only screen that
     called it, which made URLs look unsupported from the one page devoted to
     knowledge. The scope comes from this page's selector rather than the
     endpoint's `org` default, so a URL lands where the user is looking. */
  const ingestUrl = async () => {
    const input = url.trim();
    if (!input || busy) return;
    setBusy(true);
    try {
      const r = await api.post<ResolveResult>("/api/resolve",
        { input, ingest: true, scope });
      if (r.kind !== "doc") {
        // resolve() also matches repos, tickets and kb scopes. Those are valid
        // references but they did not put a document in this scope, and saying
        // "ingested" would be a lie.
        flash(`That resolved to a ${r.kind}, not a document — nothing added to ${scope}.`);
      } else {
        flash(`${r.status === "unchanged" ? "Already indexed" : r.status === "updated"
          ? "Updated" : "Added"}: ${r.label || input} → ${scope}`);
        setUrl("");
        refresh();
      }
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  /* Upload one request per file rather than one request for the batch: a
     document the server rejects then fails on its own row instead of taking
     the whole drop with it, and each row gets a real progress bar. */
  const upload = async (files: File[]) => {
    if (files.length === 0 || uploading) return;
    const target = scope;                 // the scope at drop time, not at finish
    const items: UploadItem[] = files.map((f) => ({
      id: ++uploadSeq, name: f.name, size: f.size,
      status: "pending", percent: 0, detail: "",
    }));
    setUploads((cur) => [...cur, ...items]);
    setUploading(true);
    let added = 0, chunks = 0, skipped = 0, failed = 0;
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      const item = items[i];
      patchUpload(item.id, { status: "uploading" });
      const form = new FormData();
      form.append("scope", target);
      form.append("files", file, file.name);
      try {
        const r = await api.postForm<KnowledgeUploadResult>(
          "/api/knowledge/upload", form,
          (p) => patchUpload(item.id, { percent: p.percent }));
        const skips = r.skipped ?? [];
        // Match on name, but if nothing was added the file was skipped no
        // matter what the server called it — never report a silent success.
        const miss = skips.find((s) => s.name === file.name)
          ?? ((r.added ?? 0) > 0 ? undefined : skips[0]);
        if (miss) {
          skipped++;
          patchUpload(item.id, { status: "skipped", percent: 100,
            detail: miss.reason || "skipped by the server without a reason" });
        } else {
          added += r.added ?? 1;
          chunks += r.chunks ?? 0;
          patchUpload(item.id, { status: "added", percent: 100,
            detail: `${r.chunks ?? 0} chunk${r.chunks === 1 ? "" : "s"}` });
        }
      } catch (e) {
        failed++;
        patchUpload(item.id, { status: "error", percent: 100, detail: String(e) });
      }
    }
    setUploading(false);
    flash(`${added} added into ${target} · ${chunks} chunk(s)`
      + (skipped ? ` · ${skipped} skipped` : "")
      + (failed ? ` · ${failed} failed` : ""));
    refresh();
  };

  const pick = (list: FileList | null) => {
    if (list) upload(Array.from(list));
    if (fileInput.current) fileInput.current.value = "";   // allow re-picking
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

        <div
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            pick(e.dataTransfer.files);
          }}
          onClick={() => fileInput.current?.click()}
          style={{
            marginTop: 8, padding: "18px 12px", textAlign: "center",
            border: `1.5px dashed var(--${dragging ? "accent" : "border"}, #888)`,
            borderRadius: 8, cursor: uploading ? "progress" : "pointer",
            opacity: uploading ? 0.6 : 1,
          }}>
          <Icon name="cloud" size={20} />
          <div style={{ marginTop: 6 }}>
            {uploading ? "Uploading…" : <>Drop documents here, or <u>browse</u></>}
          </div>
          <div className="small muted" style={{ marginTop: 4 }}>
            PDF, Word, Excel, PowerPoint, HTML, Markdown, RST, TXT, CSV → {scope}
          </div>
        </div>
        <input ref={fileInput} type="file" multiple style={{ display: "none" }}
          onChange={(e) => pick(e.target.files)} />

        {uploads.length > 0 && (
          <div style={{ marginTop: 10 }}>
            {uploads.map((u) => (
              <div key={u.id} style={{ padding: "5px 0" }}>
                <div className="row spread">
                  <span className="row" style={{ gap: 6, minWidth: 0 }}>
                    <Icon name={u.status === "added" ? "check"
                      : u.status === "pending" || u.status === "uploading" ? "file" : "alert"} />
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis",
                      whiteSpace: "nowrap" }}>{u.name}</span>
                    <span className="small muted">{humanSize(u.size)}</span>
                  </span>
                  <span className={`badge ${STATUS_BADGE[u.status]}`}>{u.status}</span>
                </div>
                {u.status === "uploading" && (
                  <div style={{ height: 3, background: "var(--border, #ccc)",
                    borderRadius: 2, marginTop: 4 }}>
                    <div style={{ height: 3, width: `${u.percent}%`, borderRadius: 2,
                      background: "var(--accent, #4a8)" }} />
                  </div>
                )}
                {/* The reason is the whole point of showing a skipped file: an
                    unexplained skip is what makes a knowledge base quietly
                    incomplete. Never collapse it into an icon. */}
                {u.detail && (
                  <div className={`small ${u.status === "added" ? "muted" : ""}`}
                    style={{ marginTop: 2 }}>{u.detail}</div>
                )}
              </div>
            ))}
            {!uploading && (
              <button className="small" style={{ marginTop: 6 }}
                onClick={() => setUploads([])}>Clear list</button>
            )}
          </div>
        )}

        <div className="row" style={{ marginTop: 10 }}>
          <input style={{ flex: 1 }} type="url"
            placeholder="https://… — a web or Confluence page"
            value={url} onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && ingestUrl()} />
          <button disabled={busy || !url.trim()} onClick={ingestUrl}>
            Fetch into {scope}
          </button>
        </div>
        <div className="small muted" style={{ marginTop: 6 }}>
          Fetches this one page. A docs landing page is mostly a table of
          contents — to index a whole site, add it as a knowledge source below.
        </div>

        <div className="row" style={{ marginTop: 8 }}>
          <input style={{ flex: 1 }} placeholder="/path/to/docs — server-side folder"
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

      {/* Whole-site crawling lives in its own section, not in the import
          card: an import finishes, a source is an ongoing relationship with a
          site that has jobs, progress and its own failure modes. */}
      <KnowledgeSources scope={scope} onIngested={refresh} />

      <h2 style={{ margin: "20px 0 8px" }}>Entries in {scope}</h2>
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
