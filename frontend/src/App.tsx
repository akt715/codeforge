import { useEffect, useState } from "react";
import { api, Repo } from "./api";
import Dashboard from "./components/Dashboard";
import Pipeline from "./components/Pipeline";
import GraphView from "./components/GraphView";
import Files from "./components/Files";
import Chat from "./components/Chat";
import Flows from "./components/Flows";
import Search from "./components/Search";
import Knowledge from "./components/Knowledge";
import Prompts from "./components/Prompts";
import Agents from "./components/Agents";
import Connectors from "./components/Connectors";
import Admin from "./components/Admin";
import Logs from "./components/Logs";
import Guide from "./components/Guide";
import Settings from "./components/Settings";
import { Toaster } from "./components/ui";

const PAGES = [
  ["dashboard", "Dashboard"],
  ["pipeline", "Pipeline"],
  ["graph", "Knowledge Graph"],
  ["files", "File Explorer"],
  ["search", "Search"],
  ["chat", "Agent Chat"],
  ["flows", "Workflow Studio"],
  ["agents", "Agents"],
  ["connectors", "Connectors"],
  ["knowledge", "Knowledge"],
  ["prompts", "Prompt Library"],
  ["guide", "Guide"],
  ["logs", "Logs"],
  ["admin", "Admin"],
  ["settings", "Settings"],
] as const;

export type PageId = (typeof PAGES)[number][0];

export default function App() {
  const [page, setPage] = useState<PageId>("dashboard");
  const [repos, setRepos] = useState<Repo[]>([]);
  const [repoId, setRepoId] = useState<string>("");

  const refreshRepos = () =>
    api.get<Repo[]>("/api/repos").then((r) => {
      setRepos(r);
      // Functional update: the polling interval closes over a stale repoId,
      // so deciding on `current` is what keeps the user's selection sticky.
      setRepoId((current) =>
        r.length && !r.find((x) => x.id === current) ? r[0].id : current);
    }).catch(() => {});

  useEffect(() => {
    refreshRepos();
    const t = setInterval(refreshRepos, 5000);
    return () => clearInterval(t);
  }, []);

  const repo = repos.find((r) => r.id === repoId) ?? null;

  return (
    <div className="layout">
      <div className="sidebar">
        <div className="logo">Code<span>Forge</span></div>
        {repos.length > 0 && (
          <div style={{ padding: "0 12px 12px" }}>
            <select style={{ width: "100%" }} value={repoId}
              onChange={(e) => setRepoId(e.target.value)}>
              {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          </div>
        )}
        {PAGES.map(([id, label]) => (
          <div key={id} className={`nav-item ${page === id ? "active" : ""}`}
            onClick={() => setPage(id)}>{label}</div>
        ))}
        <div style={{ flex: 1 }} />
        <div className="nav-item small muted">v0.1.0</div>
      </div>
      <div className="main">
        {page === "dashboard" && <Dashboard repos={repos} onChanged={refreshRepos}
          onOpen={(id) => { setRepoId(id); setPage("pipeline"); }}
          onNavigate={(p) => setPage(p as PageId)} />}
        {page === "pipeline" && <Pipeline repo={repo} />}
        {page === "graph" && <GraphView repo={repo} />}
        {page === "files" && <Files repo={repo} />}
        {page === "search" && <Search repo={repo} />}
        {page === "chat" && <Chat repo={repo} />}
        {page === "flows" && <Flows onNavigate={(p) => setPage(p as PageId)} />}
        {page === "agents" && <Agents />}
        {page === "connectors" && <Connectors />}
        {page === "knowledge" && <Knowledge />}
        {page === "prompts" && <Prompts />}
        {page === "guide" && <Guide />}
        {page === "logs" && <Logs />}
        {page === "admin" && <Admin />}
        {page === "settings" && <Settings />}
      </div>
      <Toaster />
    </div>
  );
}
