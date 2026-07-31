import { useEffect, useRef, useState } from "react";
import {
  api, Connector, CrawlSource, KnowledgeEntry, KnowledgeHit, KnowledgeUploadResult,
  ResolveResult,
} from "../api";
import { Icon } from "./ui";

const SCOPES = ["personal", "team", "org"] as const;

/* How often the crawl source list re-polls while anything is running. A crawl
   is a background job with no push channel on this page (the NDJSON stream at
   /api/crawl/jobs/{id}/events is per-job and belongs to a detail view), so the
   list polls — but only while there is something to watch. */
const CRAWL_POLL_MS = 1500;
const ACTIVE_STATES = new Set(["pending", "running", "paused"]);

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

  // crawl
  const [crawlWholeSite, setCrawlWholeSite] = useState(false);
  const [maxDepth, setMaxDepth] = useState(3);
  const [maxPages, setMaxPages] = useState(500);
  const [sources, setSources] = useState<CrawlSource[]>([]);

  const refresh = () =>
    api.get<KnowledgeEntry[]>(`/api/knowledge/${scope}`).then(setEntries).catch(() => {});

  const refreshSources = () =>
    api.get<CrawlSource[]>(`/api/crawl/sources?scope=${scope}`)
      .then(setSources).catch(() => {});

  useEffect(() => { refresh(); refreshSources(); }, [scope]);
  useEffect(() => {
    api.get<Connector[]>("/api/connectors")
      .then((cs) => setDocConnectors(cs.filter((c) => c.kind === "docs" && c.id !== "local_docs")))
      .catch(() => {});
  }, []);

  /* Poll only while a crawl is live, and stop the moment none is. A timer that
     keeps firing against an idle server is the kind of thing nobody notices
     until it is in a profile. The final tick after the last job leaves an
     active state is what refreshes the knowledge list with the new pages. */
  const anyActive = sources.some((s) => s.job && ACTIVE_STATES.has(s.job.state));
  useEffect(() => {
    if (!anyActive) return;
    const t = setInterval(() => {
      api.get<CrawlSource[]>(`/api/crawl/sources?scope=${scope}`)
        .then((next) => {
          setSources(next);
          const stillActive = next.some((s) => s.job && ACTIVE_STATES.has(s.job.state));
          if (!stillActive) refresh();
        })
        .catch(() => {});
    }, CRAWL_POLL_MS);
    return () => clearInterval(t);
  }, [anyActive, scope]);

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
  /* Crawl a whole site: register the source (or reuse it) and start a job.
     Returns as soon as the frontier is seeded, so a bad root URL surfaces as an
     error here rather than as a job that quietly fails in the background. */
  const crawlSite = async () => {
    const input = url.trim();
    if (!input || busy) return;
    setBusy(true);
    try {
      const r = await api.post<{ source: CrawlSource; seeded: number }>(
        "/api/crawl/site",
        { url: input, scope, max_depth: maxDepth, max_pages: maxPages });
      flash(`Crawling ${r.source.name} — ${r.seeded} URL(s) seeded`);
      setUrl("");
      refreshSources();
    } catch (e) { alert(e); } finally { setBusy(false); }
  };

  const jobAction = async (jobId: string, action: "pause" | "resume" | "cancel") => {
    try { await api.post(`/api/crawl/jobs/${jobId}/${action}`, {}); refreshSources(); }
    catch (e) { alert(e); }
  };

  const resync = async (sourceId: string) => {
    /* A sync, not a fresh crawl: pages whose content hash has not moved skip
       the embedder entirely, so re-checking a large docs site is cheap. */
    try { await api.post(`/api/crawl/sources/${sourceId}/start`, { kind: "sync" }); refreshSources(); }
    catch (e) { alert(e); }
  };

  const removeSource = async (sourceId: string, name: string) => {
    if (!confirm(`Delete "${name}" and every page crawled from it?`)) return;
    try { await api.del(`/api/crawl/sources/${sourceId}`); refreshSources(); refresh(); }
    catch (e) { alert(e); }
  };

  const ingestUrl = async () => {
    const input = url.trim();
    if (!input || busy) return;
    if (crawlWholeSite) return crawlSite();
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
            placeholder={crawlWholeSite
              ? "https://… — the site's docs root, links followed from there"
              : "https://… — a web or Confluence page"}
            value={url} onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && ingestUrl()} />
          <button className={crawlWholeSite ? "primary" : ""}
            disabled={busy || !url.trim()} onClick={ingestUrl}>
            {crawlWholeSite ? `Crawl into ${scope}` : `Fetch into ${scope}`}
          </button>
        </div>

        <div className="row" style={{ marginTop: 6, alignItems: "center" }}>
          <label className="small row" style={{ gap: 6, alignItems: "center" }}>
            <input type="checkbox" checked={crawlWholeSite}
              onChange={(e) => setCrawlWholeSite(e.target.checked)} />
            Crawl the whole site
          </label>
          {crawlWholeSite && (
            <>
              <label className="small muted row" style={{ gap: 4, alignItems: "center" }}>
                depth
                <input type="number" min={0} max={10} value={maxDepth} style={{ width: 56 }}
                  onChange={(e) => setMaxDepth(Number(e.target.value))} />
              </label>
              <label className="small muted row" style={{ gap: 4, alignItems: "center" }}>
                max pages
                <input type="number" min={1} max={20000} value={maxPages} style={{ width: 82 }}
                  onChange={(e) => setMaxPages(Number(e.target.value))} />
              </label>
            </>
          )}
          <span className="small muted" style={{ flex: 1 }}>
            {crawlWholeSite
              ? "Follows links and the sitemap, same site only, respecting robots.txt."
              : "Fetches this one page. A docs landing page is mostly a table of contents."}
          </span>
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

      {sources.length > 0 && (
        <div className="card">
          <strong>Crawled sites</strong>
          {sources.map((s) => {
            const job = s.job;
            const active = !!job && ACTIVE_STATES.has(job.state);
            const badge = s.status === "error" ? "red"
              : s.status === "syncing" ? "blue" : s.status === "ready" ? "green" : "";
            return (
              <div key={s.id} style={{ padding: "8px 0", borderTop: "1px solid var(--border, #333)" }}>
                <div className="row spread">
                  <span className="row" style={{ gap: 6, minWidth: 0 }}>
                    <Icon name="cloud" />
                    <strong style={{ overflow: "hidden", textOverflow: "ellipsis",
                      whiteSpace: "nowrap" }}>{s.name}</strong>
                    <a className="small muted" href={s.root_url} target="_blank"
                      rel="noreferrer">{s.root_url}</a>
                  </span>
                  <span className="row" style={{ gap: 6 }}>
                    <span className={`badge ${badge}`}>{s.status}</span>
                    <span className="small muted">
                      {s.page_count} page{s.page_count === 1 ? "" : "s"} · {s.chunk_count} chunks
                    </span>
                    {active ? (
                      <>
                        {job!.state === "paused"
                          ? <button className="small" onClick={() => jobAction(job!.id, "resume")}>Resume</button>
                          : <button className="small" onClick={() => jobAction(job!.id, "pause")}>
                              {job!.pause_requested ? "Pausing…" : "Pause"}
                            </button>}
                        <button className="small" onClick={() => jobAction(job!.id, "cancel")}>Cancel</button>
                      </>
                    ) : (
                      <button className="small" onClick={() => resync(s.id)}>Re-sync</button>
                    )}
                    <button className="small" onClick={() => removeSource(s.id, s.name)}>Delete</button>
                  </span>
                </div>

                {active && (
                  <div style={{ marginTop: 5 }}>
                    <div style={{ height: 3, background: "var(--border, #ccc)", borderRadius: 2 }}>
                      {/* percent is null until the frontier has an estimate; an
                          indeterminate-looking sliver beats a bar pinned at 0. */}
                      <div style={{ height: 3, borderRadius: 2,
                        width: job!.percent === null ? "8%" : `${job!.percent}%`,
                        opacity: job!.percent === null ? 0.5 : 1,
                        background: "var(--accent, #4a8)" }} />
                    </div>
                    <div className="small muted" style={{ marginTop: 3 }}>
                      {job!.state}
                      {" · "}{job!.pages_done}
                      {job!.pages_total_estimate > 0 && ` / ~${job!.pages_total_estimate}`} pages
                      {" · "}{job!.chunks_written} chunks
                      {job!.eta_seconds != null && ` · ~${Math.round(job!.eta_seconds)}s left`}
                    </div>
                  </div>
                )}
                {/* A failure the user cannot see is a knowledge base that is
                    quietly incomplete — the same rule as skipped uploads. */}
                {s.error && <div className="small" style={{ marginTop: 3 }}>{s.error}</div>}
                {job?.state === "failed" && job.error && (
                  <div className="small" style={{ marginTop: 3 }}>{job.error}</div>
                )}
              </div>
            );
          })}
        </div>
      )}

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
