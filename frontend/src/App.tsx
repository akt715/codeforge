import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, Attention, FlowDef, pollWhileVisible, Repo } from "./api";
import type { StudioView } from "./components/Flows";
import { CommandPalette, cmdKClaimed, DialogHost, Icon, PaletteAction, Skeleton,
  Toaster } from "./components/ui";
import { useLiveRefresh, useLiveStatus } from "./live";
import { PageId, useHashRoute } from "./router";

/* Pages are code-split: each one is its own chunk, fetched the first time it
   is opened. The shell (sidebar, router, palette) is all that loads up front —
   Workflow Studio, Evaluations and the markdown/highlighting stack behind
   Agent Chat used to ship in one 790 KB entry chunk whether or not the
   session ever opened them. */
const Dashboard = lazy(() => import("./components/Dashboard"));
const Pipeline = lazy(() => import("./components/Pipeline"));
const GraphView = lazy(() => import("./components/GraphView"));
const Files = lazy(() => import("./components/Files"));
const Chat = lazy(() => import("./components/Chat"));
const Flows = lazy(() => import("./components/Flows"));
const Inbox = lazy(() => import("./components/Inbox"));
const Search = lazy(() => import("./components/Search"));
const Knowledge = lazy(() => import("./components/Knowledge"));
const Evals = lazy(() => import("./components/Evals"));
const Prompts = lazy(() => import("./components/Prompts"));
const Agents = lazy(() => import("./components/Agents"));
const Connectors = lazy(() => import("./components/Connectors"));
const Shares = lazy(() => import("./components/Shares"));
const Admin = lazy(() => import("./components/Admin"));
const Logs = lazy(() => import("./components/Logs"));
const Guide = lazy(() => import("./components/Guide"));
const Settings = lazy(() => import("./components/Settings"));
const Trust = lazy(() => import("./components/Trust"));

export type { PageId };

const PAGE_LABEL: Record<PageId, string> = {
  dashboard: "Dashboard", inbox: "Inbox", pipeline: "Pipeline",
  graph: "Knowledge Graph", files: "File Explorer", search: "Search",
  chat: "Agent Chat", flows: "Workflow Studio", trust: "Trust Center",
  agents: "Agents", connectors: "Connectors", shares: "Shared Links",
  knowledge: "Knowledge", evals: "Evaluations", prompts: "Prompt Library",
  guide: "Guide", logs: "Logs", admin: "Admin", settings: "Settings",
};

// Grouped + icon-led sidebar: destinations chunked into zones so the eye can
// jump to a section instead of scanning one flat list.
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
  { label: "Trust", items: [
    { id: "trust", icon: "shield" },
    { id: "evals", icon: "check" },
  ] },
  { label: "Library", items: [
    { id: "knowledge", icon: "book" },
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

type ThemeMode = "system" | "light" | "dark";
const THEME_CYCLE: Record<ThemeMode, ThemeMode> = {
  system: "light", light: "dark", dark: "system",
};
const THEME_ICON: Record<ThemeMode, string> = {
  system: "monitor", light: "sun", dark: "moon",
};

const readTheme = (): ThemeMode => {
  try { return (localStorage.getItem("cf-theme") as ThemeMode) || "system"; }
  catch { return "system"; }
};

function useTheme(): [ThemeMode, () => void, (m: ThemeMode) => void] {
  const [mode, setMode] = useState<ThemeMode>(readTheme);
  useEffect(() => {
    const root = document.documentElement;
    if (mode === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", mode);
    try { localStorage.setItem("cf-theme", mode); } catch { /* private mode */ }
  }, [mode]);
  return [mode, () => setMode((m) => THEME_CYCLE[m]), setMode];
}

// Desktop sidebar can fold to an icon rail; the choice sticks across reloads.
function useCollapsed(): [boolean, () => void] {
  const [collapsed, setCollapsed] = useState(() => {
    try { return localStorage.getItem("cf-nav-collapsed") === "1"; } catch { return false; }
  });
  const toggle = useCallback(() => setCollapsed((c) => {
    try { localStorage.setItem("cf-nav-collapsed", c ? "0" : "1"); } catch { /* ignore */ }
    return !c;
  }), []);
  return [collapsed, toggle];
}

function BrandMark({ size = 15 }: { size?: number }) {
  return <span className="brand-mark" aria-hidden><Icon name="code" size={size} /></span>;
}

function PageFallback() {
  return (
    <div aria-busy="true">
      <Skeleton h={26} w={260} />
      <div style={{ marginTop: 16 }}><Skeleton h={120} /></div>
      <div style={{ marginTop: 12 }}><Skeleton h={220} /></div>
    </div>
  );
}

function LiveDot() {
  const live = useLiveStatus();
  const label = live === "live" ? "Live updates" : live === "connecting"
    ? "Connecting…" : "Polling (live stream unavailable)";
  return (
    <span className="live-status" title={label}>
      <span className={`live-dot ${live}`} />
      <span className="live-label">
        {live === "live" ? "Live" : live === "connecting" ? "Connecting" : "Polling"}</span>
    </span>
  );
}

interface PaletteData {
  attention: Attention | null;
  workflows: { id: string; goal: string; state: string }[];
  flows: FlowDef[];
}

export default function App() {
  const [route, navigate] = useHashRoute();
  const page = route.page;
  const [repos, setRepos] = useState<Repo[]>([]);
  const [repoId, setRepoIdState] = useState<string>(() => {
    try { return localStorage.getItem("cf-repo") ?? ""; } catch { return ""; }
  });
  const [needsReview, setNeedsReview] = useState(0);
  const [brand, setBrand] = useState("CodeForge");
  const [version, setVersion] = useState("");
  const [theme, cycleTheme, setTheme] = useTheme();
  const [collapsed, toggleCollapsed] = useCollapsed();
  const [navOpen, setNavOpen] = useState(false);     // mobile drawer
  const mainRef = useRef<HTMLElement>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [paletteData, setPaletteData] = useState<PaletteData>(
    { attention: null, workflows: [], flows: [] });

  const setRepoId = useCallback((id: string) => {
    setRepoIdState(id);
    try { localStorage.setItem("cf-repo", id); } catch { /* ignore */ }
  }, []);

  const go = useCallback((p: PageId) => navigate({ page: p, studio: p === "flows"
    ? { kind: "list" } : null }), [navigate]);
  const openStudio = useCallback((view: StudioView) =>
    navigate({ page: "flows", studio: { ...view } }), [navigate]);

  // White-label: product name + accent color come from the server so a
  // client deployment looks like the client's tool, not ours.
  useEffect(() => {
    api.get<{ name: string; accent: string }>("/api/branding").then((b) => {
      setBrand(b.name || "CodeForge");
      if (b.accent) {
        const root = document.documentElement.style;
        root.setProperty("--primary", b.accent);
        root.setProperty("--primary-hover", b.accent);
        root.setProperty("--accent", b.accent);
      }
    }).catch(() => {});
    api.get<{ version: string }>("/api/health")
      .then((h) => setVersion(h.version)).catch(() => {});
  }, []);

  // Page title follows the route, so browser history and tabs are legible.
  useEffect(() => {
    document.title = `${PAGE_LABEL[page]} · ${brand}`;
  }, [page, brand]);

  // A new page starts at the top (the panel is one shared scroller), and
  // navigating from the mobile drawer closes it.
  useEffect(() => {
    mainRef.current?.scrollTo({ top: 0 });
    setNavOpen(false);
  }, [page]);

  useEffect(() => {
    if (!navOpen) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setNavOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [navOpen]);

  // The needs-review badge: pushed by gate/transition events, with a slow
  // safety poll (fast only if the live stream is unavailable).
  useLiveRefresh(() => {
    api.get<Attention>("/api/attention")
      .then((a) => setNeedsReview(a.counts.needs_review)).catch(() => {});
  }, { topics: ["workflow.", "flow."], fallbackMs: 8000, safetyMs: 60000,
       filter: (e) => e.topic !== "workflow.progress" });

  const refreshRepos = useCallback(() =>
    api.get<Repo[]>("/api/repos").then((r) => {
      setRepos(r);
      // Functional update: the polling interval closes over a stale repoId,
      // so deciding on `current` is what keeps the user's selection sticky.
      setRepoIdState((current) => {
        const next = r.length && !r.find((x) => x.id === current) ? r[0].id : current;
        if (next !== current) {
          try { localStorage.setItem("cf-repo", next); } catch { /* ignore */ }
        }
        return next;
      });
    }).catch(() => {}), []);

  // The repo list rarely changes mid-session, and every mutation (add / sync /
  // delete) calls refreshRepos() directly — so a slow background poll is enough
  // to catch out-of-band changes without hammering /api/repos every 5s.
  useEffect(() => pollWhileVisible(refreshRepos, 30000), [refreshRepos]);

  // Global command palette: ⌘K / Ctrl+K anywhere, except where a page owns
  // the shortcut for itself (the flow designer's node palette).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && !cmdKClaimed()) {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      } else if ((e.metaKey || e.ctrlKey) && e.key === "\\") {
        e.preventDefault();
        toggleCollapsed();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleCollapsed]);

  useEffect(() => {
    if (!paletteOpen) return;
    Promise.all([
      api.get<Attention>("/api/attention").catch(() => null),
      api.get<PaletteData["workflows"]>("/api/workflows?view=summary&limit=15")
        .catch(() => []),
      api.get<FlowDef[]>("/api/flows").catch(() => []),
    ]).then(([attention, workflows, flows]) =>
      setPaletteData({ attention, workflows, flows }));
  }, [paletteOpen]);

  const repo = repos.find((r) => r.id === repoId) ?? null;

  const actions = useMemo<PaletteAction[]>(() => {
    const out: PaletteAction[] = [];
    for (const g of paletteData.attention?.gates ?? []) {
      out.push({
        id: `gate:${g.kind}:${g.id}`, section: "Needs your review", icon: "user-check",
        title: `${g.title} — ${g.gate}`,
        run: () => openStudio(g.kind === "flow_gate"
          ? { kind: "run", runId: g.id } : { kind: "workflow", workflowId: g.id }),
      });
    }
    for (const grp of NAV_GROUPS) {
      for (const item of grp.items) {
        out.push({ id: `nav:${item.id}`, section: "Go to", icon: item.icon,
                   title: PAGE_LABEL[item.id], run: () => go(item.id) });
      }
    }
    const trustTab = (sub: string) => () => navigate({ page: "trust", studio: null, sub });
    out.push(
      { id: "act:change", section: "Actions", icon: "code",
        title: "Start a code change…", run: () => go("flows") },
      { id: "act:whatif", section: "Actions", icon: "radar",
        title: "What would this change break? (blast radius)", run: trustTab("impact") },
      { id: "act:canary", section: "Actions", icon: "bug",
        title: "Run the reviewer canary", run: trustTab("canary") },
      { id: "act:verify", section: "Actions", icon: "shield-check",
        title: "Verify an evidence pack", run: trustTab("evidence") },
      { id: "act:jury", section: "Actions", icon: "scale",
        title: "Configure the review jury & gate policy", run: trustTab("settings") },
      { id: "act:ask", section: "Actions", icon: "message",
        title: "Ask the codebase / knowledge base…", run: () => go("chat") },
      { id: "act:theme", section: "Actions", icon: THEME_ICON[theme],
        title: `Theme: ${theme} → ${THEME_CYCLE[theme]}`, run: cycleTheme },
      { id: "act:sidebar", section: "Actions", icon: "sidebar",
        title: collapsed ? "Expand sidebar" : "Collapse sidebar", hint: "⌘\\",
        run: toggleCollapsed },
    );
    for (const r of repos) {
      out.push({ id: `repo:${r.id}`, section: "Switch repository", icon: "git-branch",
                 title: r.name, hint: r.id === repoId ? "current" : undefined,
                 run: () => setRepoId(r.id) });
    }
    for (const w of paletteData.workflows) {
      out.push({ id: `wf:${w.id}`, section: "Recent code changes", icon: "code",
                 title: `${w.goal.slice(0, 80)}`, hint: w.state.toLowerCase(),
                 run: () => openStudio({ kind: "workflow", workflowId: w.id }) });
    }
    for (const f of paletteData.flows.slice(0, 30)) {
      out.push({ id: `flow:${f.id}`, section: "Workflows", icon: "zap", title: f.name,
                 run: () => openStudio({ kind: "edit", flowId: f.id }) });
    }
    return out;
  }, [paletteData, repos, repoId, theme, collapsed, go, openStudio, cycleTheme,
      toggleCollapsed, setRepoId, navigate]);

  return (
    <div className={`layout${collapsed ? " collapsed" : ""}${navOpen ? " nav-open" : ""}`}>
      <aside className="sidebar" aria-label="Sidebar">
        <div className="sidebar-head">
          <a className="brand" href="#/dashboard" title={brand}>
            <BrandMark />
            <span className="brand-name">{brand === "CodeForge"
              ? <>Code<span>Forge</span></> : brand}</span>
          </a>
          <button className="ghost icon-btn collapse-btn" onClick={toggleCollapsed}
            title={collapsed ? "Expand sidebar (⌘\\)" : "Collapse sidebar (⌘\\)"}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}>
            <Icon name="sidebar" size={16} />
          </button>
          <button className="ghost icon-btn drawer-close" onClick={() => setNavOpen(false)}
            aria-label="Close menu">
            <Icon name="x" size={17} />
          </button>
        </div>
        <button className="palette-trigger" onClick={() => setPaletteOpen(true)}
          title="Command palette (⌘K)">
          <Icon name="search" size={14} />
          <span className="nav-label">Jump to…</span>
          <span className="kbd">⌘K</span>
        </button>
        {repos.length > 0 && (
          <label className="repo-switch" title="Repository">
            <Icon name="git-branch" size={14} />
            <select value={repoId} aria-label="Repository"
              onChange={(e) => setRepoId(e.target.value)}>
              {repos.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          </label>
        )}
        <nav className="nav-scroll" aria-label="Main">
          {NAV_GROUPS.map((group) => (
            <div className="nav-group" key={group.label}>
              <div className="nav-group-label">{group.label}</div>
              {group.items.map(({ id, icon }) => (
                <a key={id} href={id === "flows" ? "#/flows" : `#/${id}`}
                  className={`nav-item ${page === id ? "active" : ""}`}
                  title={collapsed ? PAGE_LABEL[id] : undefined}
                  onClick={() => setNavOpen(false)}
                  aria-current={page === id ? "page" : undefined}>
                  <Icon name={icon} size={16} />
                  <span className="nav-label">{PAGE_LABEL[id]}</span>
                  {id === "inbox" && needsReview > 0 &&
                    <span className="nav-badge">{needsReview}</span>}
                </a>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="theme-seg" role="radiogroup" aria-label="Theme">
            {(["system", "light", "dark"] as ThemeMode[]).map((m) => (
              <button key={m} role="radio" aria-checked={theme === m}
                className={theme === m ? "on" : ""} title={`${m[0].toUpperCase()}${m.slice(1)} theme`}
                onClick={() => setTheme(m)}>
                <Icon name={THEME_ICON[m]} size={14} />
              </button>
            ))}
          </div>
          <button className="ghost icon-btn theme-cycle" onClick={cycleTheme}
            title={`Theme: ${theme} (click to change)`} aria-label="Change theme">
            <Icon name={THEME_ICON[theme]} size={15} />
          </button>
          <div className="foot-meta">
            <LiveDot />
            {version && <span className="version">v{version}</span>}
          </div>
        </div>
      </aside>
      <div className="scrim" onClick={() => setNavOpen(false)} aria-hidden />
      <main className="main" ref={mainRef}>
        <header className="topbar">
          <button className="ghost icon-btn" onClick={() => setNavOpen(true)}
            aria-label="Open menu" aria-expanded={navOpen}>
            <Icon name="menu" size={19} />
          </button>
          <div className="topbar-title">
            <BrandMark size={13} />
            <span>{PAGE_LABEL[page]}</span>
          </div>
          <a className="icon-btn" href="#/inbox" aria-label="Inbox">
            <Icon name="inbox" size={18} />
            {needsReview > 0 && <span className="nav-badge">{needsReview}</span>}
          </a>
          <button className="ghost icon-btn" onClick={() => setPaletteOpen(true)}
            aria-label="Search and jump">
            <Icon name="search" size={18} />
          </button>
        </header>
        <div className="main-inner">
        <div className={`page page-${page}`} key={page}>
        <Suspense fallback={<PageFallback />}>
          {page === "dashboard" && <Dashboard repos={repos} onChanged={refreshRepos}
            onOpen={(id) => { setRepoId(id); go("pipeline"); }}
            onNavigate={(p) => go(p as PageId)} />}
          {page === "pipeline" && <Pipeline repo={repo} />}
          {page === "graph" && <GraphView repo={repo} />}
          {page === "files" && <Files repo={repo} />}
          {page === "search" && <Search repo={repo} />}
          {page === "inbox" && <Inbox onOpenStudio={openStudio} />}
          {page === "chat" && <Chat repo={repo} onOpenStudio={openStudio} />}
          {page === "flows" && <Flows onNavigate={(p) => go(p as PageId)}
            initial={route.studio}
            onViewChange={(v) => navigate({ page: "flows", studio: v })} />}
          {page === "trust" && <Trust repo={repo} repos={repos}
            onOpenStudio={openStudio} tab={route.sub}
            onTab={(t) => navigate({ page: "trust", studio: null, sub: t }, true)} />}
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
        </Suspense>
        </div>
        </div>
      </main>
      {paletteOpen && <CommandPalette actions={actions}
        placeholder="Jump to a page, gate, code change, workflow or repository…"
        onClose={() => setPaletteOpen(false)} />}
      <Toaster />
      <DialogHost />
    </div>
  );
}
