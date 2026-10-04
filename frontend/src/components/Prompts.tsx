import { useEffect, useMemo, useState } from "react";
import { api, Prompt } from "../api";
import Markdown from "./Markdown";
import { confirmDialog, toast } from "./ui";

const VAR_RE = /\{\{\s*(\w+)\s*\}\}/g;
const detectVars = (tpl: string) => [...new Set([...tpl.matchAll(VAR_RE)].map((m) => m[1]))];

export default function Prompts() {
  const [prompts, setPrompts] = useState<Prompt[]>([]);
  const [selected, setSelected] = useState<string>("");   // "" = new prompt
  const [busy, setBusy] = useState(false);

  // editor state
  const [name, setName] = useState("");
  const [category, setCategory] = useState("general");
  const [description, setDescription] = useState("");
  const [tags, setTags] = useState("");
  const [template, setTemplate] = useState("");
  const [changeNote, setChangeNote] = useState("");

  // versions + test state
  const [versions, setVersions] = useState<Prompt[]>([]);
  const [showVersions, setShowVersions] = useState(false);
  const [vars, setVars] = useState<Record<string, string>>({});
  const [testResult, setTestResult] = useState<{ rendered: string; reply: string;
    latency_ms: number } | null>(null);

  const variables = useMemo(() => detectVars(template), [template]);
  const current = prompts.find((p) => p.id === selected) ?? null;

  const refresh = () => api.get<Prompt[]>("/api/prompts").then(setPrompts).catch(() => {});
  useEffect(() => { refresh(); }, []);

  const load = (p: Prompt | null) => {
    setSelected(p?.id ?? "");
    setName(p?.name ?? "");
    setCategory(p?.category ?? "general");
    setDescription(p?.description ?? "");
    setTags((p?.tags ?? []).join(", "));
    setTemplate(p?.template ?? "");
    setChangeNote("");
    setTestResult(null);
    setShowVersions(false);
    if (p) api.get<Prompt[]>(`/api/prompts/${p.id}/versions`).then(setVersions).catch(() => {});
    else setVersions([]);
  };

  const save = async () => {
    if (!name.trim() || !template.trim()) return;
    setBusy(true);
    const body = {
      name, template, category, description,
      tags: tags.split(",").map((t) => t.trim()).filter(Boolean),
    };
    try {
      const saved = selected
        ? await api.put<Prompt>(`/api/prompts/${selected}`, { ...body, change_note: changeNote })
        : await api.post<Prompt>("/api/prompts", body);
      await refresh();
      load(saved);
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const remove = async () => {
    if (!selected || !await confirmDialog(`Delete prompt "${name}" and its history?`)) return;
    setBusy(true);
    try { await api.del(`/api/prompts/${selected}`); await refresh(); load(null); }
    catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const rollback = async (version: number) => {
    setBusy(true);
    try {
      const restored = await api.post<Prompt>(`/api/prompts/${selected}/rollback`, { version });
      await refresh();
      load(restored);
      setShowVersions(true);
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  const runTest = async () => {
    if (!selected) return;
    setBusy(true);
    setTestResult(null);
    try {
      setTestResult(await api.post(`/api/prompts/${selected}/test`,
        { variables: vars, max_tokens: 1000 }));
    } catch (e) { toast(e, "error"); } finally { setBusy(false); }
  };

  return (
    <div>
      <h1>Prompt Library</h1>
      <div className="grid" style={{ gridTemplateColumns: "260px 1fr", gap: 16,
        alignItems: "start" }}>

        <div>
          <button className="primary" style={{ width: "100%", marginBottom: 10 }}
            onClick={() => load(null)}>+ New prompt</button>
          {prompts.map((p) => (
            <div key={p.id} className={`nav-item ${p.id === selected ? "active" : ""}`}
              onClick={() => load(p)}>
              <div>{p.name}</div>
              <div className="small muted">{p.category} · v{p.version}</div>
            </div>
          ))}
          {prompts.length === 0 && <div className="muted small">No prompts yet.</div>}
        </div>

        <div>
          <div className="card">
            <div className="row" style={{ marginBottom: 8 }}>
              <input style={{ flex: 2 }} placeholder="Name" value={name}
                onChange={(e) => setName(e.target.value)} />
              <input style={{ flex: 1 }} placeholder="category" value={category}
                onChange={(e) => setCategory(e.target.value)} />
              <input style={{ flex: 1 }} placeholder="tags, comma-separated" value={tags}
                onChange={(e) => setTags(e.target.value)} />
            </div>
            <input style={{ width: "100%", marginBottom: 8 }} placeholder="Description"
              value={description} onChange={(e) => setDescription(e.target.value)} />
            <textarea rows={8} style={{ width: "100%", fontFamily: "monospace" }}
              placeholder="Template — use {{variable}} placeholders"
              value={template} onChange={(e) => setTemplate(e.target.value)} />
            <div className="row" style={{ marginTop: 8 }}>
              <span className="small muted">Variables:</span>
              {variables.length === 0 && <span className="small muted">none</span>}
              {variables.map((v) => <span key={v} className="badge purple">{v}</span>)}
            </div>
            <div className="row" style={{ marginTop: 10 }}>
              {selected && (
                <input style={{ flex: 1 }} placeholder="Change note (what & why)"
                  value={changeNote} onChange={(e) => setChangeNote(e.target.value)} />
              )}
              <button className="primary" disabled={busy || !name.trim() || !template.trim()}
                onClick={save}>{selected ? `Save as v${(current?.version ?? 0) + 1}` : "Create"}</button>
              {selected && <button disabled={busy} onClick={remove}>Delete</button>}
              {selected && versions.length > 0 && (
                <button onClick={() => setShowVersions(!showVersions)}>
                  History ({versions.length})
                </button>
              )}
            </div>
          </div>

          {showVersions && (
            <div className="card">
              <strong>Version history</strong>
              {versions.map((v) => (
                <div key={v.version} className="row spread" style={{ marginTop: 6 }}>
                  <span>
                    <span className="badge blue">v{v.version}</span>{" "}
                    <span className="small">{v.change_note}</span>
                  </span>
                  <span className="row">
                    <button className="small" onClick={() => setTemplate(v.template)}>
                      View in editor
                    </button>
                    {v.version !== current?.version && (
                      <button className="small" onClick={() => rollback(v.version)}>
                        Rollback
                      </button>
                    )}
                  </span>
                </div>
              ))}
            </div>
          )}

          {selected && (
            <div className="card">
              <strong>Test run</strong>
              {variables.map((v) => (
                <div className="row" key={v} style={{ marginTop: 6 }}>
                  <span className="badge purple">{v}</span>
                  <input style={{ flex: 1 }} value={vars[v] ?? ""}
                    onChange={(e) => setVars({ ...vars, [v]: e.target.value })} />
                </div>
              ))}
              <div className="row" style={{ marginTop: 8 }}>
                <button className="primary" disabled={busy} onClick={runTest}>
                  Render + run against LLM
                </button>
                {testResult && <span className="badge">{testResult.latency_ms} ms</span>}
              </div>
              {testResult && (
                <>
                  <div className="small muted" style={{ marginTop: 10 }}>Rendered prompt</div>
                  <pre className="small" style={{ whiteSpace: "pre-wrap" }}>{testResult.rendered}</pre>
                  <div className="small muted">Reply</div>
                  <Markdown>{testResult.reply}</Markdown>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
