import { useEffect, useState } from "react";
import { api, Attention, pollWhileVisible, Repo } from "./api";
import Dashboard from "./components/Dashboard";
import Pipeline from "./components/Pipeline";
import GraphView from "./components/GraphView";
import Files from "./components/Files";
import Chat from "./components/Chat";
import Flows, { StudioView } from "./components/Flows";
import Inbox from "./components/Inbox";
import Search from "./components/Search";
import Knowledge from "./components/Knowledge";
import Evals from "./components/Evals";
import Prompts from "./components/Prompts";
import Agents from "./components/Agents";
import Connectors from "./components/Connectors";
import Shares from "./components/Shares";
import Admin from "./components/Admin";
import Logs from "./components/Logs";
import Guide from "./components/Guide";
import Settings from "./components/Settings";
import { Icon, Toaster } from "./components/ui";

const PAGES = [
  ["dashboard", "Dashboard"],
  ["inbox", "Inbox"],
  ["pipeline", "Pipeline"],
  ["graph", "Knowledge Graph"],
  ["files", "File Explorer"],
  ["search", "Search"],
  ["chat", "Agent Chat"],
  ["flows", "Workflow Studio"],
  ["agents", "Agents"],
  ["connectors", "Connectors"],
  ["shares", "Shared Links"],
  ["knowledge", "Knowledge"],
  ["evals", "Evaluations"],
  ["prompts", "Prompt Library"],
  ["guide", "Guide"],
  ["logs", "Logs"],
  ["admin", "Admin"],
  ["settings", "Settings"],
] as const;

export type PageId = (typeof PAGES)[number][0];

// Grouped + icon-led sidebar: same 17 destinations, chunked into zones so
// the eye can jump to a section instead of scanning one flat 17-row list.
const NAV_GROUPS: { label: string; items: { id: PageId; icon: string }[] }[] = [
  { label: "Workspace", items: [
    { id: "dashboard", icon: "layout" },
    { id: "inbox", icon: "inbox" },
    { id: "pipeline", icon: "box" },
  ] },
  { label: "Build", items: [
    { id: "chat", icon: "message" },
    { id: "flows", icon: "zap" },
    { id: "agents", icon: "users" },
    { id: "graph", icon: "graph" },
    { id: "files", icon: "file" },
    { id: "search", icon: "search" },
  ] },
  { label: "Library", items: [
    { id: "knowledge", icon: "book" },
    { id: "evals", icon: "check" },
    { id: "prompts", icon: "bookmark" },
  ] },
  { label: "System", items: [
    { id: "connectors", icon: "link" },
    { id: "shares", icon: "external-link" },
    { id: "admin", icon: "sliders" },
    { id: "logs", icon: "terminal" },
    { id: "settings", icon: "cpu" },
    { id: "guide", icon: "globe" },
  ] },
];
const PAGE_LABEL = Object.fromEntries(PAGES) as Record<PageId, string>;

type ThemeMode = "system" | "light" | "dark";
const THEME_CYCLE: Record<ThemeMode, ThemeMode> = {
  system: "light", light: "dark", dark: "system",
};
const THEME_ICON: Record<ThemeMode, string> = {
  system: "monitor", light: "sun", dark: "moon",
};

function ThemeToggle() {
  const [mode, setMode] = useState<ThemeMode>(
    () => (localStorage.getItem("cf-theme") as ThemeMode) || "system");

  useEffect(() => {
    const root = document.documentElement;
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
    localStorage.setItem("cf-theme", mode);
  }, [mode]);

  return (
    <button className="ghost theme-toggle" title={`Theme: ${mode} (click to change)`}
      onClick={() => setMode(THEME_CYCLE[mode])}>
      <Icon name={THEME_ICON[mode]} size={14} />
      <span className="small muted" style={{ textTransform: "capitalize" }}>{mode}</span>
    </button>
  );
}

export default function App() {
  const [page, setPage] = useState<PageId>("dashboard");
  const [repos, setRepos] = useState<Repo[]>([]);
  const [repoId, setRepoId] = useState<string>("");
  // Deep-link into the Workflow Studio (from Chat cards / Inbox rows).
  // A fresh object per click so Flows' identity-keyed effect always fires.
  const [studioTarget, setStudioTarget] = useState<StudioView | null>(null);
  const [needsReview, setNeedsReview] = useState(0);
  const [brand, setBrand] = useState("CodeForge");

  // White-label: product name + accent color come from the server so a
  // client deployment looks like the client's tool, not ours.
  useEffect(() => {
    api.get<{ name: string; accent: string }>("/api/branding").then((b) => {
      setBrand(b.name || "CodeForge");
      document.title = b.name || "CodeForge";
      if (b.accent) {
        const root = document.documentElement.style;
        root.setProperty("--primary", b.accent);
        root.setProperty("--primary-hover", b.accent);
        root.setProperty("--accent", b.accent);
      }
    }).catch(() => {});
  }, []);

  const openStudio = (view: StudioView) => {
    setStudioTarget({ ...view });
    setPage("flows");
  };

  // Needs-review badge is the one thing that should feel live — poll it while
  // the tab is visible. (8s: a gate showing up a few seconds late is fine.)
  useEffect(() => {
    const poll = () =>
      api.get<Attention>("/api/attention")
        .then((a) => setNeedsReview(a.counts.needs_review)).catch(() => {});
    return pollWhileVisible(poll, 8000);
  }, []);

  const refreshRepos = () =>
    api.get<Repo[]>("/api/repos").then((r) => {
      setRepos(r);
      // Functional update: the polling interval closes over a stale repoId,
      // so deciding on `current` is what keeps the user's selection sticky.
      setRepoId((current) =>
        r.length && !r.find((x) => x.id === current) ? r[0].id : current);
    }).catch(() => {});

  // The repo list rarely changes mid-session, and every mutation (add / sync /
  // delete) calls refreshRepos() directly — so a slow background poll is enough
  // to catch out-of-band changes without hammering /api/repos every 5s.
  useEffect(() => pollWhileVisible(refreshRepos, 30000), []);

  const repo = repos.find((r) => r.id === repoId) ?? null;

  return (
    <div className="layout">
      <div className="sidebar">
        <div className="logo">{brand === "CodeForge"
          ? <>Code<span>Forge</span></> : brand}</div>
        {repos.length > 0 && (
          <div style={{ padding: "0 12px 12px" }}>
            <select style={{ width: "100%" }} value={repoId}
              onChange={(e) => setRepoId(e.target.value)}>
              {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          </div>
        )}
        <div className="nav-scroll">
          {NAV_GROUPS.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-group-label">{group.label}</div>
              {group.items.map(({ id, icon }) => (
                <div key={id} className={`nav-item ${page === id ? "active" : ""}`}
                  onClick={() => { setStudioTarget(null); setPage(id); }}>
                  <Icon name={icon} size={15} />
                  <span className="nav-label">{PAGE_LABEL[id]}</span>
                  {id === "inbox" && needsReview > 0 &&
                    <span className="nav-badge">{needsReview}</span>}
                </div>
              ))}
            </div>
          ))}
        </div>
        <div className="sidebar-foot">
          <ThemeToggle />
          <div className="nav-item small muted version-row">v0.1.0</div>
        </div>
      </div>
      <div className="main">
        {page === "dashboard" && <Dashboard repos={repos} onChanged={refreshRepos}
          onOpen={(id) => { setRepoId(id); setPage("pipeline"); }}
          onNavigate={(p) => setPage(p as PageId)} />}
        {page === "pipeline" && <Pipeline repo={repo} />}
        {page === "graph" && <GraphView repo={repo} />}
        {page === "files" && <Files repo={repo} />}
        {page === "search" && <Search repo={repo} />}
        {page === "inbox" && <Inbox onOpenStudio={openStudio} />}
        {page === "chat" && <Chat repo={repo} onOpenStudio={openStudio} />}
        {page === "flows" && <Flows onNavigate={(p) => setPage(p as PageId)}
          initial={studioTarget} />}
        {page === "agents" && <Agents />}
        {page === "connectors" && <Connectors />}
        {page === "shares" && <Shares />}
        {page === "knowledge" && <Knowledge />}
        {page === "evals" && <Evals />}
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
