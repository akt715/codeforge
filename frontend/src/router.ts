import { useCallback, useEffect, useState } from "react";
import type { StudioView } from "./components/Flows";

/* Hash routing. Every page (and every Workflow Studio view) has a URL, so a
   refresh keeps you where you were, the back button works, and a gate can be
   linked from Slack straight to the thing that needs approving:

     #/inbox
     #/flows                      studio list
     #/flows/edit/<flowId>        designer
     #/flows/run/<runId>          run monitor
     #/flows/workflow/<wfId>      code-change console (plan/diff/PR gates)
     #/trust/<tab>                Trust Center tab (overview, impact, canary, …)

   Hash-based rather than history-based on purpose: the API server's SPA
   catch-all already serves index.html for unknown paths, but the Vite dev
   proxy and any reverse proxy in front of a deployment would each need to
   agree on that. A hash never leaves the browser. */

export const PAGE_IDS = [
  "dashboard", "inbox", "pipeline", "graph", "files", "search", "chat", "flows",
  "trust", "agents", "connectors", "shares", "knowledge", "evals", "prompts",
  "guide", "logs", "admin", "settings",
] as const;

export type PageId = (typeof PAGE_IDS)[number];

export interface Route { page: PageId; studio: StudioView | null; sub?: string }

const DEFAULT: Route = { page: "dashboard", studio: null };

export function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("?")[0].split("/")
    .filter(Boolean).map(decodeURIComponent);
  const page = (parts[0] ?? "") as PageId;
  if (!PAGE_IDS.includes(page)) return DEFAULT;
  if (page !== "flows") return { page, studio: null, sub: parts[1] || undefined };
  if (parts.length < 3) {
    return { page, studio: page === "flows" && parts.length < 2 ? { kind: "list" } : null };
  }
  const [, kind, id] = parts;
  if (kind === "edit") return { page, studio: { kind: "edit", flowId: id } };
  if (kind === "run") return { page, studio: { kind: "run", runId: id } };
  if (kind === "workflow") return { page, studio: { kind: "workflow", workflowId: id } };
  return { page, studio: { kind: "list" } };
}

export function routeToHash(route: Route): string {
  if (route.page !== "flows") {
    return `#/${route.page}${route.sub ? `/${encodeURIComponent(route.sub)}` : ""}`;
  }
  if (!route.studio || route.studio.kind === "list") return "#/flows";
  const s = route.studio;
  const id = s.kind === "edit" ? s.flowId : s.kind === "run" ? s.runId : s.workflowId;
  return `#/flows/${s.kind}/${encodeURIComponent(id)}`;
}

/** The current route, plus a navigate function that pushes history. */
export function useHashRoute(): [Route, (r: Route, replace?: boolean) => void] {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));

  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  const navigate = useCallback((next: Route, replace = false) => {
    const hash = routeToHash(next);
    if (hash === window.location.hash) { setRoute(next); return; }
    if (replace) {
      history.replaceState(null, "", hash);
      setRoute(next);
    } else {
      window.location.hash = hash;        // fires hashchange → setRoute
    }
  }, []);

  return [route, navigate];
}
