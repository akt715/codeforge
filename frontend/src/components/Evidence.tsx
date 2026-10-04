import { useRef, useState } from "react";
import { api, downloadJson, EvidenceVerification, LedgerStatus, openHtml } from "../api";
import { useLiveRefresh } from "../live";
import type { StudioView } from "./Flows";
import { EmptyState, Icon, Skeleton, toast } from "./ui";

/* Evidence: the signed ledger of every AI-authored change, and a verifier
   for any pack someone hands you. */

const short = (h: string, n = 10) => (h ? `${h.slice(0, n)}…` : "");

export default function Evidence({ onOpenStudio }: { onOpenStudio: (v: StudioView) => void }) {
  const [ledger, setLedger] = useState<LedgerStatus | null>(null);
  const [text, setText] = useState("");
  const [result, setResult] = useState<EvidenceVerification | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  useLiveRefresh(() => {
    api.get<LedgerStatus>("/api/evidence/ledger?limit=100").then(setLedger)
      .catch((e) => toast(e, "error"));
  }, { topics: ["workflow.transition"], fallbackMs: 30000, safetyMs: 120000,
       debounceMs: 1500, filter: (e) => ["COMPLETED", "REJECTED", "CANCELLED", "FAILED"]
         .includes(e.to_state ?? "") }, []);

  const parse = () => {
    try { return JSON.parse(text); }
    catch { toast("That is not valid JSON — paste the pack exactly as downloaded", "error"); }
    return null;
  };
  const verify = async () => {
    const pack = parse();
    if (!pack) return;
    setBusy(true);
    try { setResult(await api.post<EvidenceVerification>("/api/evidence/verify", pack)); }
    catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };
  const onFile = async (f: File | undefined) => {
    if (!f) return;
    setText(await f.text());
    setResult(null);
  };

  if (!ledger) return <Skeleton h={220} />;
  const chain = ledger.chain;
  const cli = `python -m codeforge.trust.evidence verify pack.json --key ${ledger.key.public_key}`;
  return (
    <>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(360px, 100%), 1fr))",
        alignItems: "start" }}>
        <div className="card">
          <div className="row spread">
            <h3 style={{ margin: 0 }}><Icon name="lock" size={14} /> Ledger</h3>
            <span className={`badge ${chain.intact ? "green" : "red"}`}>
              {chain.intact ? "chain intact" : "chain broken"}</span>
          </div>
          <p className="small" style={{ margin: "8px 0" }}>
            {chain.intact
              ? <>{chain.entries} pack{chain.entries === 1 ? "" : "s"} on the ledger; every link
                re-verified just now. Each entry's hash covers the one before it, so deleting or
                editing any past record breaks every link after it.</>
              : <>Broken at entry #{chain.broken_at?.seq}: {chain.broken_at?.problem}. Packs
                issued before that point still verify on their own signatures.</>}
          </p>
          {chain.head && <div className="small mono muted">head {short(chain.head, 24)}</div>}
          <h3 style={{ margin: "14px 0 6px" }}>Signing key</h3>
          <div className="kv small">
            <span className="k">Algorithm</span><span>{ledger.key.alg}</span>
            <span className="k">Key id</span><span className="mono">{ledger.key.key_id}</span>
            <span className="k">Fingerprint</span>
            <span className="mono" style={{ wordBreak: "break-all" }}>{ledger.key.fingerprint}</span>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Anyone can verify a pack offline — no account, no server:</div>
          <div className="row" style={{ gap: 6, flexWrap: "nowrap", marginTop: 4 }}>
            <code className="inline-code ellipsis" style={{ flex: 1 }}>{cli}</code>
            <button className="ghost" title="copy" onClick={() =>
              navigator.clipboard?.writeText(cli).then(() => toast("Copied", "success"))
                .catch(() => {})}><Icon name="copy" size={13} /></button>
          </div>
        </div>

        <div className="card">
          <h3 style={{ marginTop: 0 }}><Icon name="shield-check" size={14} /> Verify a pack</h3>
          <p className="small muted" style={{ marginTop: 0 }}>
            Paste or upload an evidence pack (JSON). Checked: content hash, Ed25519 signature,
            that this server's key signed it, that it is on the ledger, that the ledger is
            intact — and whether the change has moved on since.</p>
          <textarea rows={5} className="mono small" value={text} placeholder='{"payload": …, "signature": …}'
            onChange={(e) => { setText(e.target.value); setResult(null); }} />
          <div className="row" style={{ marginTop: 8 }}>
            <input ref={fileRef} type="file" accept="application/json,.json" hidden
              onChange={(e) => onFile(e.target.files?.[0])} />
            <button onClick={() => fileRef.current?.click()}><Icon name="file" size={13} /> Upload</button>
            <button className="primary" disabled={!text.trim() || busy} onClick={verify}>
              <Icon name="shield-check" size={13} /> Verify</button>
            {result && <button onClick={() => {
              const pack = parse();
              if (pack) openHtml("POST", "/api/evidence/render", pack).catch((e) => toast(e, "error"));
            }}><Icon name="external-link" size={13} /> View rendered</button>}
          </div>
          {result && (
            <div className={`verify-result ${result.valid ? "ok" : "bad"}`}>
              <div className="verify-head">
                <Icon name={result.valid ? "shield-check" : "alert"} size={16} />
                {result.valid ? "Valid — intact, signed by this server, on the ledger"
                  : "Not valid"}
              </div>
              <ul className="check-list">
                {result.checks.map((c) => (
                  <li key={c.name} className={c.ok ? "ok" : c.critical ? "bad" : "info"}>
                    <Icon name={c.ok ? "check" : c.critical ? "x" : "alert"} size={13} />
                    <strong>{c.name}</strong> <span className="muted">— {c.detail}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Issued packs</h3>
        {ledger.entries.length === 0 ? (
          <EmptyState icon="shield-check" title="Nothing signed yet">
            A pack is issued automatically when a code change completes, is rejected, cancelled
            or fails — or on demand from the change's timeline.</EmptyState>
        ) : (
          <table>
            <thead><tr><th>#</th><th>Change</th><th>Why issued</th><th>When</th><th>Entry hash</th><th /></tr></thead>
            <tbody>
              {ledger.entries.map((e) => (
                <tr key={e.seq}>
                  <td className="mono small">{e.seq}</td>
                  <td className="ellipsis clickable" style={{ maxWidth: 340 }}
                    onClick={() => onOpenStudio({ kind: "workflow", workflowId: e.workflow_id })}>
                    {e.goal ?? e.workflow_id}
                    {e.state && <span className="small muted"> · {e.state.toLowerCase()}</span>}</td>
                  <td className="small">{e.reason}</td>
                  <td className="small">{new Date(e.issued_at * 1000).toLocaleString()}</td>
                  <td className="mono small" title={e.entry_hash}>{short(e.entry_hash, 12)}</td>
                  <td className="row" style={{ gap: 2, flexWrap: "nowrap" }}>
                    <button className="ghost small" title="view (latest pack for this change)"
                      onClick={() => openHtml("GET", `/api/workflows/${e.workflow_id}/evidence?format=html`)
                        .catch((err) => toast(err, "error"))}><Icon name="external-link" size={12} /></button>
                    <button className="ghost small" title="download JSON"
                      onClick={() => api.get(`/api/workflows/${e.workflow_id}/evidence`)
                        .then((p) => downloadJson(`evidence-${e.workflow_id}.json`, p))
                        .catch((err) => toast(err, "error"))}><Icon name="download" size={12} /></button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </>
  );
}
