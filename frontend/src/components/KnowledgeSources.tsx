/* Knowledge sources: register a site, crawl it, and watch it fill up.

   A source is not a document. A document lands in a scope once and is done —
   that is what the Import documents card above does. A source is a standing
   relationship with a site: it has a policy (how deep, how many pages, what to
   skip), it has jobs that run over time, and it can fail halfway. Everything
   here follows from that difference.

   Three rules this file holds to:

   - **A crawl in flight is always legible.** A job carries absolute counters,
     so a card shows pages done, chunks written and an ETA rather than a
     spinner. Where the denominator is not yet known the bar says so instead of
     inventing one — `percent` is null until the frontier has an estimate, and a
     bar pinned at 0% reads as "broken", not as "counting".
   - **A failure is never swallowed.** A source that errored shows its error on
     the card with a retry next to it. The same reasoning as skipped uploads:
     the failure a user cannot see is what makes a knowledge base quietly
     incomplete.
   - **A kind is offered only when something is behind it.** `website` crawls,
     `local_folder` and `google_drive` sync (`codeforge/sync/`); the rest exist
     in the schema and the product spec, so the picker names them and says where
     to go instead. Offering a form that is guaranteed to fail would be worse
     than saying "not yet".

   Crawled and synced sources share this whole file — one card, one progress
   bar, one log viewer, one set of pause/cancel buttons — because they share a
   job table and a progress feed on the server. Only the add form differs, and
   only in which options it collects. */

import { useEffect, useRef, useState } from "react";
import {
  CrawlJob, CrawlJobDetail, CrawlJobLog, CrawlProgressFrame, CrawlSource,
  CrawlStarted, KnowledgeSourceStatus,
  api, isCrawlActive, isSyncedKind, knowledgeSourceApi as ksApi, knowledgeSourceBody,
} from "../api";
import { EmptyState, Icon, Modal, toast, confirmDialog } from "./ui";

/* Polling cadence for the fallback feed. Slower than the stream is not a
   compromise — a crawl page takes far longer than this, so 2.5s loses nothing
   a user can perceive while costing one request instead of a held socket. */
const POLL_MS = 2500;

/* How many times a cleanly-ended stream may be reopened before the card gives
   up and polls. The stream terminates itself on a finished job, so a clean end
   normally means "done" — but a stream that ends instantly in a loop (a proxy
   that closes it, a partial deploy) must degrade to polling rather than become
   a hot retry. */
const MAX_RESUBSCRIBES = 5;

const when = (ts: number | null | undefined) =>
  ts ? new Date(ts * 1000).toLocaleString() : "—";

const count = (n: number, one: string, many = `${one}s`) =>
  `${n} ${n === 1 ? one : many}`;

/* ---------------- source kinds ---------------- */

/* `live`   — has a crawler behind it.
   `upload` — the file kinds; the dropzone above already ingests these.
   `soon`   — in the schema and on the roadmap, with nothing behind it yet. */
type Support = "live" | "upload" | "soon";

interface KindInfo {
  kind: string; label: string; icon: string; desc: string; support: Support;
}

const KINDS: KindInfo[] = [
  { kind: "website", label: "Website", icon: "globe", support: "live",
    desc: "Crawl a site from a root URL, following its links." },
  { kind: "google_drive", label: "Google Drive", icon: "cloud", support: "live",
    desc: "Walk a Drive folder tree; re-syncs pick up only what changed." },
  { kind: "local_folder", label: "Local Folder", icon: "folder", support: "live",
    desc: "A directory on the server, kept indexed as its files change." },
  { kind: "sitemap", label: "Sitemap.xml", icon: "layout", support: "soon",
    desc: "Seed from a sitemap rather than by following links." },
  { kind: "api_docs", label: "API Documentation", icon: "code", support: "soon",
    desc: "OpenAPI or Swagger reference, chunked per endpoint." },
  { kind: "git", label: "Git Repository", icon: "git-branch", support: "soon",
    desc: "Docs and markdown from a repository tree." },
  { kind: "pdf", label: "PDF", icon: "file", support: "upload",
    desc: "A PDF document, or a folder of them." },
  { kind: "docx", label: "DOCX", icon: "file", support: "upload",
    desc: "Word documents." },
  { kind: "markdown", label: "Markdown", icon: "file", support: "upload",
    desc: "Markdown or reStructuredText files." },
  { kind: "text", label: "Text", icon: "file", support: "upload",
    desc: "Plain text, CSV, or anything with extractable text." },
];

/* ---------------- crawl defaults ---------------- */

/* Deliberately modest. Submitting this form unchanged should index a docs site,
   not start a week-long crawl of somebody's whole domain — the ceiling is
   raised by a person who has decided to raise it. */
const DEFAULTS = {
  wholeSite: true,
  maxDepth: 3,
  maxPages: 100,
  followSubdomains: false,
  respectRobots: true,
  include: "",
  exclude: "",
};

/* Defaults for the pull-based kinds. `pruneDeleted` is on because the whole
   reason to register a folder as a *source* rather than importing it once is
   that it should track reality — an index that keeps citing a file somebody
   deleted is worse than one that never had it. */
const SYNC_DEFAULTS = {
  includeCode: false,
  maxFileKb: 1024,
  maxItems: 5000,
  pruneDeleted: true,
  maxDepth: 10,
  sharedDriveId: "",
  include: "",
  exclude: "",
};

/* One pattern per line, blanks dropped. A comma-separated field cannot express
   a pattern containing a comma, and URL patterns contain commas often enough
   that the ambiguity is a real bug rather than a theoretical one. */
const splitPatterns = (text: string) =>
  text.split("\n").map((p) => p.trim()).filter(Boolean);

/* ---------------- card state ---------------- */

type CardState = "crawling" | "paused" | "failed" | "ready" | "new";

function cardState(source: CrawlSource, job: CrawlJob | null): CardState {
  if (isCrawlActive(job)) return job!.state === "paused" ? "paused" : "crawling";
  if (source.status === "error" || job?.state === "failed") return "failed";
  if (source.status === "ready" || source.page_count > 0) return "ready";
  return "new";
}

const STATE_BADGE: Record<CardState, string> = {
  crawling: "blue", paused: "amber", failed: "red", ready: "green", new: "",
};

const STATE_LABEL: Record<CardState, string> = {
  crawling: "crawling", paused: "paused", failed: "failed",
  ready: "ready", new: "not crawled yet",
};

/* Absolute counters, so a frame that never arrives costs nothing the next one
   does not restate. `undefined` means "this frame did not mention it" and must
   leave the previous value alone — which is why every field is checked against
   undefined rather than falsiness: 0 pages done is a real value. */
function applyFrame(job: CrawlJob, f: CrawlProgressFrame): CrawlJob {
  const pick = <T,>(next: T | undefined, cur: T): T => (next === undefined ? cur : next);
  return {
    ...job,
    state: pick(f.state, job.state),
    pages_done: pick(f.pages_done, job.pages_done),
    pages_total_estimate: pick(f.pages_total_estimate, job.pages_total_estimate),
    chunks_written: pick(f.chunks_written, job.chunks_written),
    bytes_fetched: pick(f.bytes_fetched, job.bytes_fetched),
    percent: pick(f.percent, job.percent),
    eta_seconds: pick(f.eta_seconds, job.eta_seconds),
    pause_requested: pick(f.pause_requested, job.pause_requested),
    cancel_requested: pick(f.cancel_requested, job.cancel_requested),
    error: pick(f.error, job.error),
    finished_at: pick(f.finished_at, job.finished_at),
  };
}

/**
 * Keep one source's job and counts fresh for as long as it is running.
 *
 * Prefers the NDJSON stream and degrades to polling. The stream is the better
 * feed — it opens with an immediate snapshot and terminates itself with a
 * `done` frame — but the card must never *depend* on it: a progress bar that
 * silently stops updating is indistinguishable from a stalled crawl, and that
 * is the one thing this UI must not do. So any stream failure, at connect time
 * or mid-flight, falls through to polling `/knowledge/status`.
 *
 * Counts come from the status endpoint rather than the source row because the
 * row's `page_count` is only stamped when a sync completes: it reads 0 through
 * the whole of a first crawl, which is exactly when someone is watching.
 */
function useLiveJob(source: CrawlSource, onSettled: () => void) {
  const [job, setJob] = useState<CrawlJob | null>(source.job);
  const [counts, setCounts] = useState<{ pages: number; chunks: number } | null>(null);
  const [feed, setFeed] = useState<"stream" | "poll" | "">("");
  const settledRef = useRef(!isCrawlActive(source.job));

  /* Held in a ref so the feed effect does not restart every time the parent
     re-renders with a fresh closure. */
  const onSettledRef = useRef(onSettled);
  onSettledRef.current = onSettled;

  /* A job handed down by the parent replaces the local overlay. That is how
     "Sync Again" puts a new bar on a card whose last job had finished. */
  const handed = source.job;
  const handedId = handed?.id ?? "";
  useEffect(() => {
    setJob(handed);
    settledRef.current = !isCrawlActive(handed);
  }, [handedId]);

  /* Tell the parent once, when the job stops being active, so it can refetch
     the source row — page and chunk counts only settle at the end. */
  const state = job?.state ?? "";
  useEffect(() => {
    if (!job || isCrawlActive(job) || settledRef.current) return;
    settledRef.current = true;
    onSettledRef.current();
  }, [state]);

  const sourceId = source.id;
  const jobId = job?.id ?? "";
  const active = isCrawlActive(job);

  useEffect(() => {
    if (!jobId || !active) { setFeed(""); return; }

    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const abort = new AbortController();

    /* One snapshot, and the whole of the polling fallback: the status endpoint
       returns the job and the live counts together, so a single GET refreshes
       every moving part of the card. Resolves to whether the job is still
       running. */
    const snapshot = async (): Promise<boolean> => {
      const fresh = await api.get<KnowledgeSourceStatus>(ksApi.status(sourceId));
      if (stopped) return false;
      setJob(fresh.job);
      if (fresh.counts) setCounts({ pages: fresh.counts.pages, chunks: fresh.counts.chunks });
      return isCrawlActive(fresh.job);
    };

    const poll = () => {
      setFeed("poll");
      const tick = async () => {
        if (stopped) return;
        try {
          if (!(await snapshot())) return;
        } catch {
          /* Keep polling through a blip. A transient 502 must not freeze a
             progress bar at whatever number it happened to be showing. */
        }
        if (!stopped) timer = setTimeout(tick, POLL_MS);
      };
      timer = setTimeout(tick, POLL_MS);
    };

    const watch = async (attempt: number) => {
      if (stopped) return;
      let sawTerminal = false;
      let failed = false;
      try {
        setFeed("stream");
        await api.getStream(ksApi.jobStream(jobId), (frame: CrawlProgressFrame) => {
          if (stopped) return;
          /* Both framings on purpose. This endpoint wraps everything as
             {type: "progress"|"done"|"error"}, but the older /api/crawl feed
             publishes the runner's own {event: "started"|"progress"|"finished"}
             frames raw — accepting either costs one line and means the card
             does not silently freeze if it is ever pointed at that one. */
          const type = frame.type ?? frame.event ?? "";
          if (type === "error") {
            toast(frame.error || "the crawl progress stream failed", "error");
            failed = true;
            return;
          }
          if (type === "done" || type === "finished") sawTerminal = true;
          setJob((cur) => (cur ? applyFrame(cur, frame) : cur));
        }, abort.signal);
      } catch {
        if (!stopped) poll();       // not deployed, or the connection dropped
        return;
      }
      if (stopped) return;
      /* An error *frame* is a stream that gave up, not a job that ended. Fall
         through to polling rather than treating it as terminal. */
      if (failed) { poll(); return; }
      let running = false;
      try { running = await snapshot(); }
      catch { if (!stopped) poll(); return; }
      if (!running || sawTerminal) return;
      if (attempt >= MAX_RESUBSCRIBES) { poll(); return; }
      watch(attempt + 1);
    };

    watch(0);
    return () => {
      stopped = true;
      abort.abort();
      if (timer) clearTimeout(timer);
    };
  }, [jobId, active, sourceId]);

  return { job, counts, feed };
}

/* ---------------- add-source flow ---------------- */

function WebsiteOptions({ value, onChange }: {
  value: typeof DEFAULTS; onChange: (v: typeof DEFAULTS) => void;
}) {
  const set = <K extends keyof typeof DEFAULTS>(k: K, v: (typeof DEFAULTS)[K]) =>
    onChange({ ...value, [k]: v });

  return (
    <div className="form-grid" style={{ marginTop: 12 }}>
      <label>crawl</label>
      <div className="row" style={{ gap: 8 }}>
        <button className={`switch ${value.wholeSite ? "on" : ""}`} role="switch"
          aria-checked={value.wholeSite} aria-label="crawl entire site"
          onClick={() => set("wholeSite", !value.wholeSite)}><span /></button>
        <span className="small muted">
          {value.wholeSite
            ? "the entire site — follow links from this URL outwards"
            : "this one page only — no links followed"}
        </span>
      </div>

      {/* Depth and page ceilings describe a crawl. With the toggle off there
          is no crawl to bound, so hide them rather than show two inputs that
          do nothing. */}
      {value.wholeSite && (
        <>
          <label>max depth</label>
          <div className="row" style={{ gap: 8 }}>
            <input type="number" min={0} max={10} style={{ width: 90 }}
              value={value.maxDepth}
              onChange={(e) => set("maxDepth", Number(e.target.value))} />
            <span className="small muted">
              links to follow from the root — 0 is the root page alone
            </span>
          </div>

          <label>max pages</label>
          <div className="row" style={{ gap: 8 }}>
            <input type="number" min={1} max={20000} style={{ width: 90 }}
              value={value.maxPages}
              onChange={(e) => set("maxPages", Number(e.target.value))} />
            <span className="small muted">
              a soft ceiling — a crawl can finish a few pages past it because
              fetches already in flight are allowed to complete
            </span>
          </div>

          <label>subdomains</label>
          <div className="row" style={{ gap: 8 }}>
            <button className={`switch ${value.followSubdomains ? "on" : ""}`}
              role="switch" aria-checked={value.followSubdomains}
              aria-label="follow subdomains"
              onClick={() => set("followSubdomains", !value.followSubdomains)}>
              <span /></button>
            <span className="small muted">
              follow links to <span className="mono">*.example.com</span>, not
              just the exact host
            </span>
          </div>

          <label>robots.txt</label>
          <div className="row" style={{ gap: 8 }}>
            <button className={`switch ${value.respectRobots ? "on" : ""}`}
              role="switch" aria-checked={value.respectRobots}
              aria-label="respect robots.txt"
              onClick={() => set("respectRobots", !value.respectRobots)}>
              <span /></button>
            <span className="small muted">
              {value.respectRobots
                ? "obey the site's crawl rules"
                : "ignore the site's crawl rules — only do this on a site you own"}
            </span>
          </div>

          <label>include only</label>
          <div>
            <textarea rows={2} style={{ width: "100%" }} value={value.include}
              placeholder={"/docs/\n/reference/"}
              onChange={(e) => set("include", e.target.value)} />
            <div className="small muted">
              one pattern per line — a URL must match at least one to be
              crawled. Leave empty to crawl everything on the site.
            </div>
          </div>

          <label>exclude</label>
          <div>
            <textarea rows={2} style={{ width: "100%" }} value={value.exclude}
              placeholder={"/blog/\n/changelog/"}
              onChange={(e) => set("exclude", e.target.value)} />
            <div className="small muted">
              one pattern per line — a URL matching any of these is skipped,
              even if it also matches an include.
            </div>
          </div>
        </>
      )}
    </div>
  );
}

/* Options for a server-side directory. Deliberately short: the interesting
   policy — which directories this server may read at all — is
   `knowledge_local_roots` on the server, not a field here. A path outside it is
   refused by the create call with a message naming the setting, which is the
   right place for a decision an end user must not be able to make. */
function LocalFolderOptions({ value, onChange }: {
  value: typeof SYNC_DEFAULTS; onChange: (v: typeof SYNC_DEFAULTS) => void;
}) {
  const set = <K extends keyof typeof SYNC_DEFAULTS>(
    k: K, v: (typeof SYNC_DEFAULTS)[K]) => onChange({ ...value, [k]: v });

  return (
    <div className="form-grid" style={{ marginTop: 12 }}>
      <label>source files</label>
      <div className="row" style={{ gap: 8 }}>
        <button className={`switch ${value.includeCode ? "on" : ""}`} role="switch"
          aria-checked={value.includeCode} aria-label="index source code"
          onClick={() => set("includeCode", !value.includeCode)}><span /></button>
        <span className="small muted">
          also index code files, chunked by definition rather than by paragraph
        </span>
      </div>

      <label>max file size</label>
      <div className="row" style={{ gap: 8 }}>
        <input type="number" min={1} max={102400} style={{ width: 90 }}
          value={value.maxFileKb}
          onChange={(e) => set("maxFileKb", Number(e.target.value))} />
        <span className="small muted">KB — larger files are skipped</span>
      </div>

      <label>include only</label>
      <div>
        <textarea rows={2} style={{ width: "100%" }} value={value.include}
          placeholder={"docs/*\n*.md"}
          onChange={(e) => set("include", e.target.value)} />
        <div className="small muted">
          one glob per line, matched on the path relative to the folder. Leave
          empty to index everything.
        </div>
      </div>

      <label>exclude</label>
      <div>
        <textarea rows={2} style={{ width: "100%" }} value={value.exclude}
          placeholder={"drafts/*\n*.tmp.md"}
          onChange={(e) => set("exclude", e.target.value)} />
        <div className="small muted">
          matched the same way — an exclude beats an include.
        </div>
      </div>

      <SharedSyncOptions value={value} onChange={onChange} />
    </div>
  );
}

function GoogleDriveOptions({ value, onChange }: {
  value: typeof SYNC_DEFAULTS; onChange: (v: typeof SYNC_DEFAULTS) => void;
}) {
  const set = <K extends keyof typeof SYNC_DEFAULTS>(
    k: K, v: (typeof SYNC_DEFAULTS)[K]) => onChange({ ...value, [k]: v });

  return (
    <div className="form-grid" style={{ marginTop: 12 }}>
      <label>shared drive</label>
      <div>
        <input value={value.sharedDriveId} style={{ width: "100%" }}
          placeholder="optional — a Shared Drive id, if the folder is in one"
          onChange={(e) => set("sharedDriveId", e.target.value)} />
        <div className="small muted">
          files in a Shared Drive live outside “My Drive” and need this to be
          visible at all.
        </div>
      </div>

      <label>max depth</label>
      <div className="row" style={{ gap: 8 }}>
        <input type="number" min={0} max={20} style={{ width: 90 }}
          value={value.maxDepth}
          onChange={(e) => set("maxDepth", Number(e.target.value))} />
        <span className="small muted">
          how many folders deep to walk — 0 is the starting folder alone
        </span>
      </div>

      <SharedSyncOptions value={value} onChange={onChange} />
    </div>
  );
}

/* The two knobs both sync kinds have. Split out rather than duplicated because
   `prune_deleted` in particular is the one setting whose meaning has to read
   identically in both forms — it is the difference between an index that
   forgets deleted files and one that keeps citing them. */
function SharedSyncOptions({ value, onChange }: {
  value: typeof SYNC_DEFAULTS; onChange: (v: typeof SYNC_DEFAULTS) => void;
}) {
  const set = <K extends keyof typeof SYNC_DEFAULTS>(
    k: K, v: (typeof SYNC_DEFAULTS)[K]) => onChange({ ...value, [k]: v });

  return (
    <>
      <label>max files</label>
      <div className="row" style={{ gap: 8 }}>
        <input type="number" min={1} max={100000} style={{ width: 90 }}
          value={value.maxItems}
          onChange={(e) => set("maxItems", Number(e.target.value))} />
        <span className="small muted">
          a hard stop on one pass. Hitting it also suspends the deletion sweep —
          a partial listing is not evidence that anything was deleted.
        </span>
      </div>

      <label>deletions</label>
      <div className="row" style={{ gap: 8 }}>
        <button className={`switch ${value.pruneDeleted ? "on" : ""}`} role="switch"
          aria-checked={value.pruneDeleted} aria-label="remove deleted files"
          onClick={() => set("pruneDeleted", !value.pruneDeleted)}><span /></button>
        <span className="small muted">
          {value.pruneDeleted
            ? "a file removed from the source is dropped from the index too"
            : "keep indexed copies of files that have been deleted — they will "
              + "still be cited in answers"}
        </span>
      </div>
    </>
  );
}

function AddSourceModal({ scope, onClose, onCreated }: {
  scope: string; onClose: () => void;
  onCreated: (source: CrawlSource) => void;
}) {
  const [kind, setKind] = useState("website");
  const [url, setUrl] = useState("");
  const [name, setName] = useState("");
  const [opts, setOpts] = useState(DEFAULTS);
  const [sync, setSync] = useState(SYNC_DEFAULTS);
  const [busy, setBusy] = useState(false);

  const info = KINDS.find((k) => k.kind === kind)!;
  const synced = isSyncedKind(kind);
  /* A Drive source can be registered with no folder id — that means "everything
     the credentials can see", which is occasionally exactly what an admin
     wants. Every other live kind needs its location. */
  const ready = info.support === "live" && !busy
    && (kind === "google_drive" || url.trim() !== "");

  const locationLabel = kind === "local_folder" ? "folder"
    : kind === "google_drive" ? "folder id" : "url";
  const locationHint = kind === "local_folder"
    ? "/srv/handbook — an absolute path inside the server's allowed roots"
    : kind === "google_drive"
      ? "optional — a Drive folder id; empty indexes everything it can see"
      : "https://docs.example.com — the docs root";

  const config = () => {
    if (kind === "local_folder") {
      return {
        path: url.trim(), include_code: sync.includeCode,
        max_file_kb: sync.maxFileKb, max_items: sync.maxItems,
        prune_deleted: sync.pruneDeleted,
        include_patterns: splitPatterns(sync.include),
        exclude_patterns: splitPatterns(sync.exclude),
      };
    }
    if (kind === "google_drive") {
      return {
        folder_id: url.trim(), shared_drive_id: sync.sharedDriveId.trim(),
        max_depth: sync.maxDepth, max_items: sync.maxItems,
        prune_deleted: sync.pruneDeleted,
      };
    }
    return {
      max_depth: opts.wholeSite ? opts.maxDepth : 0,
      max_pages: opts.wholeSite ? opts.maxPages : 1,
      follow_subdomains: opts.wholeSite && opts.followSubdomains,
      respect_robots: opts.respectRobots,
      include_patterns: opts.wholeSite ? splitPatterns(opts.include) : [],
      exclude_patterns: opts.wholeSite ? splitPatterns(opts.exclude) : [],
    };
  };

  /* Create then start, as two calls. The create is what validates — the SSRF
     policy for a website, the path allowlist for a folder, the presence of
     credentials for a Drive — so a source that was never going to work fails
     here, at the button, rather than as a job that dies quietly in a background
     thread. */
  const submit = async () => {
    if (!ready) return;
    setBusy(true);
    try {
      const source = await api.post<CrawlSource>(ksApi.create(), knowledgeSourceBody({
        name: name.trim(),
        root_url: url.trim(),
        kind,
        kb_scope: scope,
        config: config(),
      }));
      let job: CrawlJob | null = null;
      try {
        /* Both endpoints take `{source_id}` and answer with the same
           `{job_id, seeded, job}`; only the engine behind them differs. `seeded`
           is 0 for a sync — its item count is not known until enumeration
           finishes — so the toast reports what it can honestly report. */
        const started = synced
          ? await api.post<CrawlStarted>(ksApi.sync(), { source_id: source.id })
          : await api.post<CrawlStarted>(ksApi.crawl(),
            { source_id: source.id, max_pages: 0 });
        job = started.job;
        toast(synced
          ? `Syncing ${source.name} — indexing starts once its contents are listed`
          : `Crawling ${source.name} — ${count(started.seeded, "URL")} seeded`,
          "success");
      } catch (e) {
        /* The source exists even though the run would not start. Keep it and
           say so: silently deleting it would throw away the configuration the
           user just filled in, and the card carries a retry. */
        toast(`Added ${source.name}, but it did not start: ${e}`, "error");
      }
      onCreated({ ...source, job });
      onClose();
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  return (
    <Modal width={640} onClose={onClose}
      title={<span className="row" style={{ gap: 8 }}>
        <Icon name="plus" size={15} /> Add a knowledge source to {scope}
      </span>}>

      <div className="muted small" style={{ marginBottom: 10 }}>
        A source is something CodeForge keeps indexed, not a one-off import. It
        remembers its settings, and a re-sync costs only what actually changed.
      </div>

      <div className="ks-kinds">
        {KINDS.map((k) => (
          <button key={k.kind} className={`ks-kind ${kind === k.kind ? "active" : ""}`}
            onClick={() => setKind(k.kind)}>
            <span className="row" style={{ gap: 6 }}>
              <Icon name={k.icon} size={14} />
              <strong>{k.label}</strong>
              {k.support !== "live" && <span className="badge">soon</span>}
            </span>
            <span className="small muted">{k.desc}</span>
          </button>
        ))}
      </div>

      {/* Not a disabled form: a form the user can fill in and submit, that then
          fails, is worse than no form. Say what does work instead. */}
      {info.support === "upload" && (
        <div className="callout warn" style={{ marginTop: 14 }}>
          <b>{info.label} sources are not crawlable yet.</b> Use the
          “Import documents” card above — its drag-and-drop uploader already
          ingests {info.label} into <b>{scope}</b>, and a server-side folder can
          be ingested from the same card.
        </div>
      )}
      {info.support === "soon" && (
        <div className="callout warn" style={{ marginTop: 14 }}>
          <b>{info.label} sources are not supported yet — coming soon.</b>{" "}
          {info.kind === "sitemap"
            ? "In the meantime, a Website source already reads a site's sitemap while it crawls."
            : "Nothing is indexed by choosing this today."}
        </div>
      )}

      {info.support === "live" && (
        <>
          <div className="form-grid" style={{ marginTop: 14 }}>
            <label>{locationLabel}</label>
            <input type={kind === "website" ? "url" : "text"} autoFocus value={url}
              placeholder={locationHint}
              onChange={(e) => setUrl(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && submit()} />

            <label>name</label>
            <input value={name}
              placeholder={`optional — defaults to the ${locationLabel}`}
              onChange={(e) => setName(e.target.value)} />
          </div>

          {kind === "website" && <WebsiteOptions value={opts} onChange={setOpts} />}
          {kind === "local_folder"
            && <LocalFolderOptions value={sync} onChange={setSync} />}
          {kind === "google_drive"
            && <GoogleDriveOptions value={sync} onChange={setSync} />}

          {/* Said up front rather than discovered from a 422. Both are server
              configuration an end user cannot fix from this form, so the honest
              thing is to name the setting and where it lives. */}
          {kind === "google_drive" && (
            <div className="callout" style={{ marginTop: 12 }}>
              Drive needs credentials on the server — a client id, client secret
              and a refresh token with the <span className="mono">drive.readonly</span>{" "}
              scope, set in <b>Settings → Connectors</b>. Without them this source
              is refused when you add it rather than failing later.
            </div>
          )}
          {kind === "local_folder" && (
            <div className="callout" style={{ marginTop: 12 }}>
              Only directories inside the server's{" "}
              <span className="mono">knowledge_local_roots</span> can be indexed,
              and that list is empty until an operator sets it. Anything indexed
              here is readable by everyone who can reach the <b>{scope}</b> scope.
            </div>
          )}
        </>
      )}

      <div className="row" style={{ marginTop: 16, justifyContent: "flex-end" }}>
        <button onClick={onClose}>Cancel</button>
        <button className="primary" disabled={!ready} onClick={submit}>
          <Icon name="zap" size={13} /> {busy ? "Starting…" : "Start Ingestion"}
        </button>
      </div>
    </Modal>
  );
}

/* ---------------- job logs ---------------- */

function JobLogs({ jobId }: { jobId: string }) {
  const [logs, setLogs] = useState<CrawlJobLog[] | null>(null);
  const [error, setError] = useState("");

  /* The tail ships inline with the job rather than from a second endpoint —
     they are read together every time. */
  useEffect(() => {
    setLogs(null); setError("");
    api.get<CrawlJobDetail>(ksApi.job(jobId))
      .then((d) => setLogs(d.logs ?? [])).catch((e) => setError(String(e)));
  }, [jobId]);

  if (error) return <div className="callout err small">{error}</div>;
  if (logs === null) return <div className="muted small">Loading the log…</div>;
  if (logs.length === 0) {
    return <div className="muted small">
      This job has not logged anything yet.
    </div>;
  }
  /* The writer's vocabulary is "warn"; "warning" is tolerated so a level
     spelled either way still gets coloured rather than silently reading as
     routine. */
  const severity = (level: string) =>
    level === "error" ? "error" : level === "warn" || level === "warning" ? "warn" : "info";

  return (
    <div className="ks-logs">
      {logs.map((l) => {
        const kind = severity(l.level);
        return (
          <div key={l.id} className={`ks-log ${kind}`}>
            <span className="muted">{new Date(l.ts * 1000).toLocaleTimeString()}</span>
            <span className={`badge ${kind === "error" ? "red"
              : kind === "warn" ? "amber" : ""}`}>{l.level}</span>
            <span className="ks-log-msg">
              {l.message}
              {l.url && <span className="muted"> — {l.url}</span>}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/* ---------------- one source ---------------- */

function SourceCard({ source, onChanged, onRemoved }: {
  source: CrawlSource; onChanged: () => void; onRemoved: () => void;
}) {
  const { job, counts, feed } = useLiveJob(source, onChanged);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState("");

  const state = cardState(source, job);
  const active = isCrawlActive(job);

  /* Live counts win when we have them: the stamped counters on the source row
     are only written when a sync completes, so they read 0 for the whole of a
     first crawl. */
  const pages = counts?.pages ?? source.page_count;
  const chunks = counts?.chunks ?? source.chunk_count;

  /* Errors come from two places and mean different things: the source's error
     is what stopped it being usable, the job's is what went wrong on the last
     run. Show whichever is present rather than picking one. */
  const errorText = source.error || (job?.state === "failed" ? job.error : "");

  const act = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label);
    try { await fn(); onChanged(); }
    catch (e) { toast(e, "error"); }
    finally { setBusy(""); }
  };

  const jobAction = (action: "pause" | "resume" | "cancel") => {
    if (!job) return;
    act(action, async () => {
      const updated = await api.post<CrawlJob>(ksApi.jobAction(job.id, action));
      if (action === "cancel") toast("Crawl cancelled", "info");
      return updated;
    });
  };

  /* A sync, not a fresh crawl: pages whose content hash has not moved skip the
     embedder entirely, so re-checking a large docs site is cheap. A source that
     has never completed has nothing to diff against, so it gets a full crawl. */
  const resync = () => act("sync", () => (pages > 0
    ? api.post<CrawlStarted>(ksApi.sync(), { source_id: source.id })
    : api.post<CrawlStarted>(ksApi.crawl(), { source_id: source.id, max_pages: 0 })));

  const retry = () => act("retry", () =>
    api.post<CrawlStarted>(ksApi.crawl(), { source_id: source.id, max_pages: 0 }));

  const remove = async () => {
    const unit = source.kind === "website" ? "page" : "file";
    if (!await confirmDialog(
      `Delete “${source.name}”?\n\nThis removes the source, every ${unit} indexed `
      + `from it (${count(pages, unit)}), and the `
      + `${count(chunks, "chunk")} they were indexed as. Anything `
      + `grounded on those ${unit}s stops finding them.\n\nThis cannot be undone — `
      + `re-adding it means indexing everything again from scratch.\n\n`
      + `Nothing is deleted from the source itself.`)) return;
    setBusy("delete");
    try {
      await api.del(ksApi.remove(source.id));
      toast(`“${source.name}” deleted`, "success");
      onRemoved();
    } catch (e) { toast(e, "error"); setBusy(""); }
  };

  /* percent is null until the frontier has an estimate. An indeterminate
     sliver is honest about that; a bar pinned at 0 is not. */
  const percent = job?.percent ?? null;

  return (
    <div className="card ks-card">
      <div className="row spread agent-card-head" onClick={() => setOpen(!open)}>
        <div className="row" style={{ gap: 8, minWidth: 0 }}>
          <Icon name="chevron-right" size={13}
            className={`agent-caret ${open ? "open" : ""}`} />
          <div style={{ minWidth: 0 }}>
            <strong>{source.name}</strong>{" "}
            <span className={`badge ${STATE_BADGE[state]}`}>{STATE_LABEL[state]}</span>{" "}
            {source.kind !== "website" && <span className="badge">{source.kind}</span>}
            <div className="muted small ellipsis" style={{ marginTop: 2 }}>
              {/* A folder path and a Drive folder id are not navigable, so they
                  are shown as text. An anchor whose href goes nowhere is worse
                  than no anchor: it looks like a link and behaves like a
                  dead one. */}
              {source.kind === "website"
                ? <a href={source.root_url} target="_blank" rel="noreferrer"
                    onClick={(e) => e.stopPropagation()}>{source.root_url}</a>
                : <span className="mono">
                    {source.root_url || "everything the credentials can see"}
                  </span>}
            </div>
          </div>
        </div>

        <div className="row" style={{ flexShrink: 0 }}
          onClick={(e) => e.stopPropagation()}>
          <span className="small muted">
            {count(pages, "page")} · {count(chunks, "chunk")}
          </span>

          {active ? (
            <>
              {job!.state === "paused"
                ? <button className="small" disabled={!!busy}
                    onClick={() => jobAction("resume")}>
                    <Icon name="play" size={12} /> Resume
                  </button>
                : <button className="small" disabled={!!busy}
                    onClick={() => jobAction("pause")}>
                    <Icon name="pause" size={12} />{" "}
                    {job!.pause_requested ? "Pausing…" : "Pause"}
                  </button>}
              <button className="small" disabled={!!busy}
                onClick={() => jobAction("cancel")}>Cancel</button>
            </>
          ) : state === "failed" ? (
            <button className="small" disabled={!!busy} onClick={retry}>
              <Icon name="redo" size={12} /> {busy === "retry" ? "Retrying…" : "Retry"}
            </button>
          ) : (
            <button className="small" disabled={!!busy} onClick={resync}>
              <Icon name="redo" size={12} />{" "}
              {busy === "sync" ? "Starting…"
                : pages > 0 ? "Sync Again"
                  : source.kind === "website" ? "Crawl now" : "Sync now"}
            </button>
          )}

          <button className="small" onClick={() => setOpen(!open)}>
            <Icon name="terminal" size={12} /> View Logs
          </button>
          <button className="small danger" disabled={!!busy} onClick={remove}>
            <Icon name="trash" size={12} /> {busy === "delete" ? "Deleting…" : "Delete"}
          </button>
        </div>
      </div>

      {active && job && (
        <div style={{ marginTop: 8 }}>
          <div className="ks-bar">
            <div className={["ks-bar-fill",
              percent === null ? "indeterminate" : "",
              job.state === "paused" ? "paused" : ""].filter(Boolean).join(" ")}
              style={{ width: percent === null ? "8%" : `${percent}%` }} />
          </div>
          <div className="small muted" style={{ marginTop: 4 }}>
            {job.state === "paused" ? "paused" : job.kind === "sync" ? "syncing" : "crawling"}
            {" · "}{job.pages_done}
            {job.pages_total_estimate > 0 && ` / ~${job.pages_total_estimate}`}{" "}
            {source.kind === "website" ? "pages" : "files"}
            {" · "}{count(job.chunks_written, "chunk")}
            {job.eta_seconds != null && ` · ~${Math.round(job.eta_seconds)}s left`}
            {/* A crawl discovers its size as it goes; a sync knows it once
                enumeration finishes. Different reasons for the same missing
                denominator, and the honest line differs. */}
            {percent === null && (source.kind === "website"
              ? " · still measuring how big this site is"
              : " · listing the source")}
            {/* Which feed is driving the numbers. Cheap to show, and it is the
                first question when a bar looks stuck. */}
            {feed === "poll" && " · polling"}
          </div>
        </div>
      )}

      {errorText && (
        <div className="callout err small" style={{ marginTop: 8 }}>
          {errorText}
          {!!job?.retry_count && (
            <span className="muted"> · retried {count(job.retry_count, "time")}</span>
          )}
        </div>
      )}

      {open && (
        <div className="share-detail">
          <div className="kv small" style={{ marginBottom: 12 }}>
            <span className="k">Scope</span><span>{source.kb_scope}</span>
            <span className="k">Embedding model</span>
            <span>{source.embedding_model
              || <span className="muted">not recorded — nothing has finished yet</span>}</span>
            <span className="k">Last sync</span><span>{when(source.last_sync_at)}</span>
            <span className="k">Added</span><span>{when(source.created_at)}</span>
            <span className="k">Policy</span>
            <span className="muted">
              {source.kind === "website" ? (
                <>
                  depth {source.config.max_depth} · up to{" "}
                  {count(source.config.max_pages, "page")} ·{" "}
                  {source.config.follow_subdomains
                    ? "subdomains followed" : "exact host only"}
                  {" · "}
                  {source.config.respect_robots
                    ? "respects robots.txt" : "ignores robots.txt"}
                </>
              ) : (
                <>
                  up to {count(source.config.max_items ?? 5000, "file")}
                  {source.kind === "google_drive"
                    && ` · ${source.config.max_depth} folders deep`}
                  {source.config.include_code && " · source code included"}
                  {" · "}
                  {source.config.prune_deleted === false
                    ? "deleted files kept in the index"
                    : "deleted files removed from the index"}
                </>
              )}
            </span>
            {source.config.include_patterns.length > 0 && (
              <>
                <span className="k">Include only</span>
                <span className="mono small">{source.config.include_patterns.join(", ")}</span>
              </>
            )}
            {source.config.exclude_patterns.length > 0 && (
              <>
                <span className="k">Exclude</span>
                <span className="mono small">{source.config.exclude_patterns.join(", ")}</span>
              </>
            )}
          </div>

          <h3 style={{ margin: "0 0 6px" }}>Recent log</h3>
          {job
            ? <JobLogs jobId={job.id} />
            : <div className="muted small">
                This source has never been crawled, so there is nothing to show.
              </div>}
        </div>
      )}
    </div>
  );
}

/* ---------------- section ---------------- */

export default function KnowledgeSources({ scope, onIngested }: {
  scope: string;
  /* Fired when a crawl settles: the page's knowledge list has new pages in it
     and would otherwise keep showing the pre-crawl set until a manual refresh. */
  onIngested: () => void;
}) {
  const [sources, setSources] = useState<CrawlSource[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [adding, setAdding] = useState(false);

  const load = () =>
    api.get<CrawlSource[]>(ksApi.list(scope))
      .then((s) => { setSources(s); setError(""); })
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));

  useEffect(() => { setLoading(true); load(); }, [scope]);

  /* A settled job means the source row moved (pages, chunks, last sync) and the
     scope gained documents — refresh both, not just this section. */
  const settled = () => { load(); onIngested(); };

  const sorted = [...sources].sort((a, b) => b.created_at - a.created_at);
  const activeCount = sorted.filter((s) => isCrawlActive(s.job)).length;

  return (
    <div style={{ marginTop: 18 }}>
      <div className="row spread" style={{ marginBottom: 8 }}>
        <div className="row" style={{ gap: 8 }}>
          <h2 style={{ margin: 0 }}>Knowledge sources</h2>
          {activeCount > 0 && (
            <span className="badge blue">{activeCount} crawling</span>
          )}
        </div>
        <button className="primary" onClick={() => setAdding(true)}>
          <Icon name="plus" size={13} /> Add Knowledge Source
        </button>
      </div>

      <div className="muted small" style={{ marginBottom: 12 }}>
        Sites CodeForge keeps indexed in <b>{scope}</b>. Unlike a one-off
        import, a source remembers how it was crawled and can be re-synced.
      </div>

      {error && <div className="callout err small" style={{ marginBottom: 12 }}>{error}</div>}
      {loading && !error && <div className="muted small">Loading sources…</div>}

      {!loading && !error && sorted.length === 0 && (
        <EmptyState icon="globe" title={`No knowledge sources in ${scope} yet`}
          actions={<button className="primary" onClick={() => setAdding(true)}>
            <Icon name="plus" size={13} /> Add Knowledge Source
          </button>}>
          Point CodeForge at a documentation site and it will crawl the pages,
          index them, and keep them re-syncable — so answers cite the docs
          instead of guessing at them.
        </EmptyState>
      )}

      {sorted.map((s) => (
        <SourceCard key={s.id} source={s} onChanged={settled}
          onRemoved={() => { setSources((cur) => cur.filter((x) => x.id !== s.id)); onIngested(); }} />
      ))}

      {adding && (
        <AddSourceModal scope={scope} onClose={() => setAdding(false)}
          onCreated={(created) => setSources((cur) => [created, ...cur])} />
      )}
    </div>
  );
}
