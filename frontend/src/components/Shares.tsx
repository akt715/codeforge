/* Shared Links: mint, audit and revoke the read-only chat links that put a
   grounded assistant in front of someone who has no CodeForge account.

   Two facts about a share shape this page:

   - **The plaintext token exists for exactly one render.** POST /api/shares is
     the only response that carries it — the server stores a SHA-256 hash — so
     the creation result is a modal with an explicit warning, not a toast. A
     four-second timeout must never be what takes an unrecoverable link away.
   - **A live link is a standing liability.** Every row therefore leads with
     its state (live / expiring / expired / revoked) and with what it exposes,
     and the conversations and leads it produced are one click away, so "what
     has this link actually been answering?" needs no log dig.

   Every list is fetched independently and fails on its own: a share whose
   transcripts are unavailable still shows its state and its revoke button. */

import { useEffect, useState } from "react";
import {
  api, Repo, Share, ShareConversation, ShareCreated, ShareLead, ShareTranscript,
} from "../api";
import Markdown from "./Markdown";
import { EmptyState, Icon, Modal, toast, confirmDialog } from "./ui";

/* Mirrors knowledge.py / shares.py SCOPES. */
const SCOPES = ["personal", "team", "org"] as const;

const DAY = 86_400;

const when = (ts: number | null | undefined) =>
  ts ? new Date(ts * 1000).toLocaleString() : "—";

/* A link is dead in two different ways, and the difference matters when a
   client says "your link stopped working": expired is the clock, revoked is a
   decision someone made. */
type LinkState = "live" | "expiring" | "expired" | "revoked";

function linkState(s: Share): LinkState {
  if (s.revoked) return "revoked";
  if (!s.expires_at) return "live";
  const secondsLeft = s.expires_at - Date.now() / 1000;
  if (secondsLeft <= 0) return "expired";
  return secondsLeft < 3 * DAY ? "expiring" : "live";
}

const STATE_BADGE: Record<LinkState, string> = {
  live: "green", expiring: "amber", expired: "", revoked: "red",
};
const STATE_LABEL: Record<LinkState, string> = {
  live: "live", expiring: "expiring soon", expired: "expired", revoked: "revoked",
};

const isDead = (s: Share) => {
  const state = linkState(s);
  return state === "expired" || state === "revoked";
};

function expiryText(s: Share): string {
  if (!s.expires_at) return "never expires";
  const secondsLeft = s.expires_at - Date.now() / 1000;
  if (secondsLeft <= 0) return `expired ${when(s.expires_at)}`;
  const days = Math.floor(secondsLeft / DAY);
  if (days < 1) return `expires in under a day, ${when(s.expires_at)}`;
  return `expires in ${days} day${days === 1 ? "" : "s"}, ${when(s.expires_at)}`;
}

/* What the link can actually answer from. An empty target is impossible —
   the server rejects a share that grants neither — but say so rather than
   render a blank if one ever slips through. */
function targetText(s: { repo_id: string; kb_scope: string }, repos: Repo[]) {
  const parts: string[] = [];
  if (s.repo_id) parts.push(repos.find((r) => r.id === s.repo_id)?.name ?? s.repo_id);
  if (s.kb_scope) parts.push(`${s.kb_scope} knowledge`);
  return parts.length ? parts.join(" + ") : "nothing (ungrounded)";
}

const count = (n: number, one: string, many = `${one}s`) =>
  `${n} ${n === 1 ? one : many}`;

/* ---------------- copy-to-clipboard ---------------- */

/* The value is always visible and selectable, so a browser that denies
   clipboard access (or a non-secure origin) degrades to manual copy rather
   than to a dead button. */
function CopyBlock({ label, hint, value, what }: {
  label: string; hint?: string; value: string; what: string;
}) {
  const [done, setDone] = useState(false);
  return (
    <div style={{ marginTop: 12 }}>
      <div className="small" style={{ marginBottom: 4 }}>
        <b>{label}</b>{hint && <span className="muted"> — {hint}</span>}
      </div>
      <div className="row" style={{ gap: 6, alignItems: "stretch" }}>
        <code className="share-copy mono small">{value}</code>
        <button className="small" style={{ flexShrink: 0 }} onClick={() => {
          navigator.clipboard?.writeText(value).then(() => {
            setDone(true);
            setTimeout(() => setDone(false), 1600);
            toast(`${what} copied`, "success");
          }).catch(() => toast(
            `Could not reach the clipboard — select the ${what.toLowerCase()} and copy it manually`,
            "error"));
        }}>
          <Icon name={done ? "check" : "copy"} size={12} /> {done ? "Copied" : "Copy"}
        </button>
      </div>
    </div>
  );
}

/* ---------------- creation result (the one and only sighting) ------------- */

function CreatedModal({ created, repos, onClose }: {
  created: ShareCreated; repos: Repo[]; onClose: () => void;
}) {
  // The API returns a site-relative path; a client needs the whole URL.
  const link = `${window.location.origin}${created.url}`;
  return (
    <Modal width={620} onClose={onClose}
      title={<span className="row" style={{ gap: 8 }}>
        <Icon name="link" size={15} /> Link created — copy it now
      </span>}>
      <div className="callout warn">
        <b>This is the only time the link is shown.</b> CodeForge stores a
        hash of the token, not the token, so nobody — including this UI — can
        show it again. If you close without copying, revoke the link and mint a
        replacement.
      </div>

      <CopyBlock label="Share link" hint="send this to the person you are sharing with"
        value={link} what="Link" />
      <CopyBlock label="Embed snippet" hint="paste before &lt;/body&gt; on any page"
        value={created.embed_snippet} what="Embed snippet" />

      <div className="small muted" style={{ marginTop: 14 }}>
        <b>{created.label}</b> · answers from {targetText(created, repos)} ·{" "}
        {created.expires_at ? `expires ${when(created.expires_at)}` : "never expires"}
        {created.capture_leads
          ? " · asks visitors for their email address"
          : " · does not collect visitor contact details"}
      </div>

      <div className="row" style={{ marginTop: 16, justifyContent: "flex-end" }}>
        <button onClick={() => window.open(link, "_blank", "noopener")}>
          <Icon name="external-link" size={12} /> Open the link
        </button>
        <button className="primary" onClick={onClose}>I have copied it</button>
      </div>
    </Modal>
  );
}

/* ---------------- create form ---------------- */

function CreateForm({ repos, onCreated }: {
  repos: Repo[]; onCreated: (created: ShareCreated) => void;
}) {
  const [label, setLabel] = useState("");
  const [repoId, setRepoId] = useState("");
  const [scope, setScope] = useState("");
  const [days, setDays] = useState("30");
  const [captureLeads, setCaptureLeads] = useState(false);
  const [busy, setBusy] = useState(false);

  // A share must point at something: the server refuses one that grants
  // neither a repo nor a scope, because an ungrounded link answers from the
  // model alone. Say that here rather than let the 422 explain it.
  const grounded = Boolean(repoId || scope);
  const ready = label.trim() !== "" && grounded && !busy;

  const create = async () => {
    if (!ready) return;
    setBusy(true);
    try {
      const created = await api.post<ShareCreated>("/api/shares", {
        label: label.trim(),
        repo_id: repoId,
        kb_scope: scope,
        expires_days: Number(days) || 0,
        capture_leads: captureLeads,
      });
      setLabel("");
      setCaptureLeads(false);
      onCreated(created);
    } catch (e) { toast(e, "error"); }
    finally { setBusy(false); }
  };

  return (
    <div className="card">
      <strong>New shared link</strong>
      <div className="muted small" style={{ margin: "4px 0 12px" }}>
        A read-only chat over what you pick below. No tools, no writes, no
        access to anything else in CodeForge.
      </div>

      <div className="form-grid">
        <label>label</label>
        <input placeholder="who is this link for? e.g. Acme onboarding"
          value={label} onChange={(e) => setLabel(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && create()} />

        <label>repository</label>
        <select value={repoId} onChange={(e) => setRepoId(e.target.value)}>
          <option value="">— none —</option>
          {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </select>

        <label>knowledge</label>
        <select value={scope} onChange={(e) => setScope(e.target.value)}>
          <option value="">— none —</option>
          {SCOPES.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>

        <label>expires in</label>
        <div className="row" style={{ gap: 8 }}>
          <input type="number" min={0} step={1} style={{ width: 90 }} value={days}
            onChange={(e) => setDays(e.target.value)} />
          <span className="small muted">
            days — 0 means the link never expires
          </span>
        </div>

        <label>capture leads</label>
        <div className="row" style={{ gap: 8 }}>
          <button className={`switch ${captureLeads ? "on" : ""}`} role="switch"
            aria-checked={captureLeads} aria-label="capture leads"
            onClick={() => setCaptureLeads(!captureLeads)}><span /></button>
          <span className="small muted">
            ask visitors for an email address they can be followed up on
          </span>
        </div>
      </div>

      <div className="row" style={{ marginTop: 12 }}>
        <button className="primary" disabled={!ready} onClick={create}>
          <Icon name="plus" size={13} /> {busy ? "Creating…" : "Create link"}
        </button>
        {!grounded && (
          <span className="small muted">
            Pick a repository, a knowledge scope, or both — a link with neither
            has nothing to answer from.
          </span>
        )}
      </div>
    </div>
  );
}

/* ---------------- transcript ---------------- */

function Transcript({ transcript }: { transcript: ShareTranscript | null }) {
  if (!transcript) {
    return <div className="muted small" style={{ padding: "10px 2px" }}>
      Loading the transcript…</div>;
  }
  if (transcript.messages.length === 0) {
    return <div className="muted small" style={{ padding: "10px 2px" }}>
      This conversation has no messages.</div>;
  }
  return (
    <div className="share-transcript">
      {transcript.messages.map((m, i) => (
        <div key={i} className={`msg ${m.role}`}>
          {m.role === "assistant" ? <Markdown>{m.content}</Markdown> : m.content}
          <div className="share-msg-ts">{when(m.ts)}</div>
        </div>
      ))}
    </div>
  );
}

/* ---------------- one share ---------------- */

function ShareRow({ share, repos, onRevoked }: {
  share: Share; repos: Repo[]; onRevoked: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [convs, setConvs] = useState<ShareConversation[] | null>(null);
  const [convError, setConvError] = useState("");
  const [leads, setLeads] = useState<ShareLead[] | null>(null);
  const [leadError, setLeadError] = useState("");
  const [openConv, setOpenConv] = useState("");
  const [transcript, setTranscript] = useState<ShareTranscript | null>(null);
  const [revoking, setRevoking] = useState(false);

  const state = linkState(share);

  // Fetch on first expand only — a page of shares should not pull every
  // transcript index up front. The two lists load independently so one
  // failing endpoint does not hide the other.
  useEffect(() => {
    if (!open || convs !== null || convError) return;
    api.get<ShareConversation[]>(`/api/shares/${share.share_id}/conversations`)
      .then(setConvs).catch((e) => setConvError(String(e)));
    api.get<ShareLead[]>(`/api/shares/${share.share_id}/leads`)
      .then(setLeads).catch((e) => setLeadError(String(e)));
  }, [open]);

  const showTranscript = (conversationId: string) => {
    if (openConv === conversationId) { setOpenConv(""); return; }
    setOpenConv(conversationId);
    setTranscript(null);
    api.get<ShareTranscript>(
      `/api/shares/${share.share_id}/conversations/${conversationId}`)
      .then(setTranscript)
      .catch((e) => { toast(e, "error"); setOpenConv(""); });
  };

  const revoke = async () => {
    if (!await confirmDialog(
      `Revoke “${share.label}”?\n\nEveryone holding this link loses access `
      + `immediately. Revoking cannot be undone — the token is stored as a hash, `
      + `so it cannot be brought back. You would have to create a new link and `
      + `send it out again.`)) return;
    setRevoking(true);
    try {
      await api.del(`/api/shares/${share.share_id}`);
      toast(`“${share.label}” revoked`, "success");
      onRevoked();
    } catch (e) { toast(e, "error"); }
    finally { setRevoking(false); }
  };

  const leadRows = leads ?? [];

  return (
    <div className={`card share-card ${isDead(share) ? "dead" : ""}`}>
      <div className="row spread agent-card-head" onClick={() => setOpen(!open)}>
        <div className="row" style={{ gap: 8, minWidth: 0 }}>
          <Icon name="chevron-right" size={13}
            className={`agent-caret ${open ? "open" : ""}`} />
          <div style={{ minWidth: 0 }}>
            <strong>{share.label}</strong>{" "}
            <span className={`badge ${STATE_BADGE[state]}`}>{STATE_LABEL[state]}</span>{" "}
            {share.capture_leads && <span className="badge blue">collects emails</span>}
            <div className="muted small" style={{ marginTop: 2 }}>
              <span className="mono">{share.prefix}…</span> · answers from{" "}
              {targetText(share, repos)} · {expiryText(share)}
            </div>
          </div>
        </div>
        <div className="row" style={{ flexShrink: 0 }}
          onClick={(e) => e.stopPropagation()}>
          <span className="small muted">
            {count(share.conversations ?? 0, "conversation")} ·{" "}
            {count(share.leads ?? 0, "lead")}
          </span>
          {share.revoked
            ? <span className="badge">revoked</span>
            : <button className="small danger" disabled={revoking} onClick={revoke}>
                <Icon name="trash" size={12} /> {revoking ? "Revoking…" : "Revoke"}
              </button>}
        </div>
      </div>

      {open && (
        <div className="share-detail">
          <div className="kv small" style={{ marginBottom: 12 }}>
            <span className="k">Created</span><span>{when(share.created_at)}</span>
            <span className="k">Last used</span>
            <span>{when(share.last_used_at)}
              {share.uses ? ` · ${count(share.uses, "visit")}` : ""}</span>
            <span className="k">Link</span>
            <span className="muted">
              /s/{share.prefix}… — the full link was shown once, at creation
            </span>
          </div>

          <h3 style={{ margin: "0 0 4px" }}>Conversations</h3>
          {convError && <div className="callout err small">{convError}</div>}
          {!convError && convs === null &&
            <div className="muted small">Loading conversations…</div>}
          {!convError && convs?.length === 0 &&
            <div className="muted small">Nobody has used this link yet.</div>}
          {convs?.map((c) => (
            <div key={c.conversation_id}>
              <div className={`share-conv ${openConv === c.conversation_id ? "active" : ""}`}
                onClick={() => showTranscript(c.conversation_id)}>
                <Icon name="chevron-right" size={12}
                  className={`agent-caret ${openConv === c.conversation_id ? "open" : ""}`} />
                <span className="ellipsis" style={{ flex: 1, minWidth: 0 }}>
                  {c.first_question || <span className="muted">(no question recorded)</span>}
                </span>
                <span className="small muted" style={{ flexShrink: 0 }}>
                  {count(c.turns, "turn")} · {when(c.started_at)}
                  {c.last_at !== c.started_at && ` → ${when(c.last_at)}`}
                </span>
              </div>
              {openConv === c.conversation_id && <Transcript transcript={transcript} />}
            </div>
          ))}

          <h3 style={{ margin: "16px 0 4px" }}>Leads</h3>
          {leadError && <div className="callout err small">{leadError}</div>}
          {!leadError && !share.capture_leads && leadRows.length === 0 && (
            <div className="muted small">
              This link does not ask visitors for contact details.
            </div>
          )}
          {!leadError && share.capture_leads && leads === null &&
            <div className="muted small">Loading leads…</div>}
          {!leadError && share.capture_leads && leadRows.length === 0 && leads !== null &&
            <div className="muted small">No visitor has left an email address yet.</div>}
          {leadRows.length > 0 && (
            <table>
              <thead><tr><th>Email</th><th>Note</th><th>Asked about</th>
                <th>When</th></tr></thead>
              <tbody>
                {leadRows.map((l) => (
                  <tr key={l.id}>
                    <td><a href={`mailto:${l.email}`}>{l.email}</a></td>
                    <td className="small">{l.note || "—"}</td>
                    <td className="small muted">
                      <span className="ellipsis" style={{ display: "block", maxWidth: 320 }}>
                        {l.question || "—"}
                      </span>
                    </td>
                    <td className="small muted">{when(l.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  );
}

/* ---------------- page ---------------- */

export default function Shares() {
  const [shares, setShares] = useState<Share[]>([]);
  const [repos, setRepos] = useState<Repo[]>([]);
  const [created, setCreated] = useState<ShareCreated | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showDead, setShowDead] = useState(false);

  const load = () =>
    api.get<Share[]>("/api/shares")
      .then((s) => { setShares(s); setError(""); })
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));

  useEffect(() => {
    load();
    api.get<Repo[]>("/api/repos").then(setRepos).catch(() => {});
  }, []);

  const sorted = [...shares].sort((a, b) => b.created_at - a.created_at);
  const dead = sorted.filter(isDead);
  const visible = showDead ? sorted : sorted.filter((s) => !isDead(s));
  const liveCount = sorted.length - dead.length;

  return (
    <div>
      <div className="row spread" style={{ marginBottom: 4 }}>
        <h1>Shared Links</h1>
        <span className="muted small">
          {count(liveCount, "live link")}
          {dead.length > 0 && ` · ${dead.length} revoked or expired`}
        </span>
      </div>
      <div className="muted small" style={{ marginBottom: 14 }}>
        A shared link is the only part of CodeForge reachable without an API
        key. Whoever holds one can ask questions of the repository or knowledge
        scope you grant it — and nothing else: the shared chat runs no tools and
        cannot change anything.
      </div>

      <CreateForm repos={repos} onCreated={(c) => { setCreated(c); load(); }} />

      {error && <div className="callout err small" style={{ marginBottom: 12 }}>{error}</div>}
      {loading && !error && <div className="muted small">Loading links…</div>}

      {!loading && !error && sorted.length === 0 && (
        <EmptyState icon="link" title="No shared links yet">
          Create one above to hand a client, a candidate, or a stakeholder a
          grounded assistant over exactly the material you choose — revocable
          at any time from this page.
        </EmptyState>
      )}

      {visible.map((s) => (
        <ShareRow key={s.share_id} share={s} repos={repos} onRevoked={load} />
      ))}

      {dead.length > 0 && (
        <button className="small" style={{ marginTop: 4 }}
          onClick={() => setShowDead(!showDead)}>
          <Icon name={showDead ? "chevron-down" : "chevron-right"} size={12} />
          {showDead ? "Hide" : "Show"} {dead.length} revoked or expired link
          {dead.length === 1 ? "" : "s"}
        </button>
      )}

      {created && <CreatedModal created={created} repos={repos}
        onClose={() => setCreated(null)} />}
    </div>
  );
}
