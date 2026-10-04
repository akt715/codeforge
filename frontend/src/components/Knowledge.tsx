import { useEffect, useRef, useState } from "react";
import {
  api, AnswerSource, Connector, GroundedAnswer, KnowledgeEntry, KnowledgeHit,
  KnowledgeUploadResult, ResolveResult,
} from "../api";
import KnowledgeSources from "./KnowledgeSources";
import { Icon, toast } from "./ui";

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

/* ---------------- grounded answers ----------------------------------------

   The rule this section is built around: nothing is asserted without showing
   where it came from. Every claim carries a marker, every marker resolves to a
   source card, and every source card can be opened at its original page. */

const HOW_MATCHED: Record<string, string> = {
  both: "matched by meaning and by keyword",
  dense: "matched by meaning",
  lexical: "matched by keyword",
};

/* Answer prose with `[n]` markers turned into links to their source card.
   Markers with no source were already stripped server-side; this guards the
   case anyway rather than rendering a link that scrolls nowhere. */
function AnswerText({ text, valid }: { text: string; valid: Set<number> }) {
  return (
    <>
      {text.split(/(\[\d{1,2}\])/g).map((part, i) => {
        const n = Number(/^\[(\d{1,2})\]$/.exec(part)?.[1]);
        if (!n || !valid.has(n)) return <span key={i}>{part}</span>;
        return (
          <a key={i} href={`#kb-source-${n}`} title={`Jump to source ${n}`}
            style={{ margin: "0 1px", padding: "0 5px", borderRadius: 4,
                     fontSize: "0.75em", verticalAlign: "super",
                     textDecoration: "none", background: "var(--accent-soft, #dbeafe)",
                     color: "var(--accent, #1d4ed8)", fontWeight: 600 }}>
            {n}
          </a>
        );
      })}
    </>
  );
}

/* The passage, with the cited sentence marked. Bounds are re-checked here
   because a highlight drawn at a stale offset would misattribute the quote —
   worse than showing no highlight at all. */
function Highlighted({ text, start, end }: { text: string; start: number; end: number }) {
  if (start < 0 || end <= start || end > text.length) return <>{text}</>;
  return (
    <>
      {text.slice(0, start)}
      <mark style={{ background: "#fef08a", color: "inherit", padding: "1px 0" }}>
        {text.slice(start, end)}
      </mark>
      {text.slice(end)}
    </>
  );
}

/* Where a passage came from: the page, the section within it, and how it was
   retrieved. The link is the whole point — a title alone cannot be checked. */
function Provenance({ hit }: { hit: KnowledgeHit | AnswerSource }) {
  const url = (hit as AnswerSource).url || (hit.source?.url as string) || "";
  const section = hit.section || hit.citation || "";
  return (
    <div className="small" style={{ marginTop: 2 }}>
      {url ? (
        <a href={url} target="_blank" rel="noreferrer"
          style={{ wordBreak: "break-all" }}>
          <Icon name="link" /> {url}
        </a>
      ) : (
        <span className="muted">
          Not from a web page — added directly to the “{hit.scope}” knowledge base
        </span>
      )}
      {section && <div className="muted">Section: {section}</div>}
    </div>
  );
}

function ScoreBadges({ hit }: { hit: KnowledgeHit | AnswerSource }) {
  const matched = HOW_MATCHED[hit.matched || ""] || hit.matched || "";
  return (
    <span className="row">
      <span className="badge purple">{hit.scope}</span>
      {matched && <span className="badge" title={matched}>{hit.matched}</span>}
      <span className="badge" title={
        hit.rerank_score != null
          ? `Relevance ${hit.rerank_score}/10 from the reranker`
          : "Fused retrieval score (higher is better)"
      }>
        {hit.rerank_score != null ? `${hit.rerank_score}/10` : hit.score.toFixed(3)}
      </span>
    </span>
  );
}

function SourceCard({ source }: { source: AnswerSource }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="card" id={`kb-source-${source.n}`}
      style={{ borderLeft: source.cited ? "3px solid var(--accent, #2563eb)" : undefined }}>
      <div className="row spread">
        <strong>
          <span className="badge blue" style={{ marginRight: 6 }}>{source.n}</span>
          {source.title}
        </strong>
        <ScoreBadges hit={source} />
      </div>
      <Provenance hit={source} />

      {source.quote && (
        <blockquote style={{
          margin: "8px 0 4px", padding: "6px 10px",
          borderLeft: `3px solid ${source.quote_verified ? "#16a34a" : "#d97706"}`,
          background: "var(--surface-2, rgba(127,127,127,0.07))",
        }}>
          <div style={{ whiteSpace: "pre-wrap" }}>“{source.quote}”</div>
          <div className="small" style={{ marginTop: 4 }}>
            {source.quote_verified ? (
              <span className="badge green">verified word-for-word in the source</span>
            ) : (
              <span className="badge amber">
                not found in the source — treat this claim as unsupported
              </span>
            )}
          </div>
        </blockquote>
      )}

      <button className="small" onClick={() => setOpen(!open)} style={{ marginTop: 4 }}>
        {open ? "Hide" : "Show"} the exact passage used
      </button>
      {open && (
        <pre className="small" style={{
          whiteSpace: "pre-wrap", overflow: "auto", maxHeight: 320,
          marginTop: 6, padding: 8,
        }}>
          <Highlighted text={source.excerpt} start={source.quote_verified ? source.quote_offset : -1}
            end={source.quote_verified ? source.quote_end : -1} />
        </pre>
      )}
    </div>
  );
}

/* A passage from "Search passages" — same provenance, no synthesis. */
function PassageCard({ hit }: { hit: KnowledgeHit }) {
  return (
    <div className="card">
      <div className="row spread">
        <strong>{hit.title}</strong>
        <ScoreBadges hit={hit} />
      </div>
      <Provenance hit={hit} />
      {hit.rerank_reason && (
        <div className="small muted" style={{ marginTop: 2 }}>
          Kept because: {hit.rerank_reason}
        </div>
      )}
      <div className="small muted" style={{ whiteSpace: "pre-wrap", marginTop: 6 }}>
        {hit.excerpt}
      </div>
    </div>
  );
}

function AnswerPanel({ result }: { result: GroundedAnswer }) {
  const cited = new Set(result.cited);
  const used = result.sources.filter((s) => s.cited);
  const others = result.sources.filter((s) => !s.cited);

  return (
    <div style={{ marginBottom: 18 }}>
      <div className="card">
        <div className="row spread">
          <strong>{result.answered ? "Answer" : "No grounded answer"}</strong>
          {!result.answered && <span className="badge amber">not in the knowledge base</span>}
        </div>
        <div style={{ whiteSpace: "pre-wrap", marginTop: 6 }}>
          <AnswerText text={result.answer} valid={cited} />
        </div>
        {/* How the citations got there. Shown plainly rather than hidden: the
            answer is worth exactly as much as the reader's ability to check
            how it was assembled. */}
        {result.citations_repaired && (
          <div className="small muted" style={{ marginTop: 6 }}>
            The model answered without citations; a second pass attached them.
            The wording is unchanged and every quote was verified as usual.
          </div>
        )}
        {result.warnings.map((w, i) => (
          <div key={i} className="small" style={{ marginTop: 6 }}>
            <span className="badge amber">check</span> {w}
          </div>
        ))}
      </div>

      {used.length > 0 && (
        <>
          <div className="small muted" style={{ margin: "10px 0 4px" }}>
            Sources used — click a number in the answer to jump here
          </div>
          {used.map((s) => <SourceCard key={s.n} source={s} />)}
        </>
      )}

      {/* Retrieved but uncited passages are shown deliberately: they are how a
          reader tells "the KB has nothing" apart from "the model ignored it". */}
      {others.length > 0 && (
        <details style={{ marginTop: 8 }}>
          <summary className="small muted">
            {others.length} more passage{others.length > 1 ? "s" : ""} retrieved but
            not used in the answer
          </summary>
          <div style={{ marginTop: 8 }}>
            {others.map((s) => <SourceCard key={s.n} source={s} />)}
          </div>
        </details>
      )}
    </div>
  );
}

export default function Knowledge() {
  const [scope, setScope] = useState<(typeof SCOPES)[number]>("personal");
  const [entries, setEntries] = useState<KnowledgeEntry[]>([]);
  const [expanded, setExpanded] = useState<string>("");
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<KnowledgeHit[] | null>(null);
  const [answer, setAnswer] = useState<GroundedAnswer | null>(null);
  const [asking, setAsking] = useState(false);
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
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const remove = async (id: string) => {
    try { await api.del(`/api/knowledge/${scope}/${id}`); refresh(); }
    catch (e) { toast(e, "error"); }
  };

  /* Chunk-level, not `/api/knowledge/search`: that endpoint collapses to one
     row per document, so a long page contributes a single passage and its other
     relevant sections are silently discarded — the usual cause of "the answer
     is in there but search won't show it". */
  const search = async () => {
    if (!query.trim()) { setHits(null); return; }
    setBusy(true); setAnswer(null);
    try {
      const r = await api.post<{ hits: KnowledgeHit[] }>(
        "/api/knowledge/search-chunks", { query, k: 10 });
      setHits(r.hits);
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const ask = async () => {
    if (!query.trim()) { setAnswer(null); return; }
    setAsking(true); setHits(null);
    try { setAnswer(await api.post<GroundedAnswer>("/api/knowledge/ask", { query, k: 6 })); }
    catch (e) { toast(e, "error"); } finally { setAsking(false); }
  };

  const ingest = async () => {
    if (!folder.trim()) return;
    setBusy(true);
    try {
      const r = await api.post<{ added: number }>("/api/knowledge/ingest-folder",
        { scope, folder });
      flash(`Ingested ${r.added} document(s) into ${scope}`);
      refresh();
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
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
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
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
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  return (
    <div>
      <h1>Knowledge</h1>

      <div className="row" style={{ marginBottom: 14 }}>
        <input style={{ flex: 1 }} placeholder="Ask a question, or search for passages…"
          value={query} onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && ask()} />
        <button className="primary" disabled={asking || busy} onClick={ask}>
          {asking ? "Answering…" : "Ask"}
        </button>
        <button disabled={asking || busy} onClick={search}>Search passages</button>
        {(hits !== null || answer !== null) && (
          <button onClick={() => { setHits(null); setAnswer(null); setQuery(""); }}>
            Clear
          </button>
        )}
      </div>

      {answer !== null && <AnswerPanel result={answer} />}

      {hits !== null && (
        <div style={{ marginBottom: 18 }}>
          {hits.length === 0 && <div className="muted">No matches.</div>}
          {hits.map((h, i) => (
            <PassageCard key={h.chunk_id || `${h.scope}-${h.id}-${i}`} hit={h} />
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
