import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { FlowEdge, FlowNode } from "../api";
import { Icon } from "./ui";

/* Infinite workflow canvas: zoom (pinch / ctrl+wheel) and pan (wheel, space
   or middle-drag), grid snapping with smart alignment guides, marquee
   multi-select, drag-and-drop node placement from the palette, connection
   preview, hoverable edges, minimap, and zoom controls. Pure DOM/SVG. */

export const NODE_W = 180;
export const NODE_H = 54;
const GRID = 10;
const ALIGN = 6;
const MINI_W = 156, MINI_H = 104;

export interface CanvasHandle {
  fit: () => void;
  zoomBy: (factor: number) => void;
  centerWorld: () => { x: number; y: number };
}

export interface NodeMeta { icon: string; title: string }

interface Props {
  nodes: FlowNode[];
  edges: FlowEdge[];
  selected: string[];
  states?: Record<string, { status: string }>;
  connecting?: string;
  readOnly?: boolean;
  hint?: string;
  nodeMeta?: (type: string) => NodeMeta;
  onSelect: (ids: string[]) => void;
  onMove?: (positions: Record<string, { x: number; y: number }>) => void;
  onMoveEnd?: () => void;
  onPortClick?: (id: string) => void;
  onConnect?: (source: string, target: string) => void;
  onCancelConnect?: () => void;
  onEdgeClick?: (index: number, at: { x: number; y: number }) => void;
  onNodeMenu?: (id: string, at: { x: number; y: number }) => void;
  onCanvasMenu?: (at: { x: number; y: number }, world: { x: number; y: number }) => void;
  onDropNode?: (type: string, world: { x: number; y: number }) => void;
}

type Mode =
  | { kind: "pan"; sx: number; sy: number; ox: number; oy: number }
  | { kind: "drag"; sx: number; sy: number; orig: Record<string, { x: number; y: number }>;
      primary: string; moved: boolean }
  | { kind: "marquee"; wx: number; wy: number }
  | null;

function edgePath(a: FlowNode, b: FlowNode): string {
  const x1 = a.x + NODE_W, y1 = a.y + NODE_H / 2, x2 = b.x, y2 = b.y + NODE_H / 2;
  const dx = Math.max(40, Math.abs(x2 - x1) / 2);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

/* One node, memoized. During a drag the parent's setNodes preserves object
   identity for every node that didn't move, and all other props here are
   primitives or stable callbacks — so React skips re-rendering the (often
   dozens of) unmoved nodes and only reconciles the one being dragged. */
interface FcNodeProps {
  node: FlowNode;
  selected: boolean;
  status: string;
  icon: string;
  title: string;
  isTarget: boolean;      // a connectable target while a connection is in progress
  isConnecting: boolean;  // this node is the connection source
  showPort: boolean;
  onDown: (n: FlowNode, e: React.PointerEvent) => void;
  onMenu: (n: FlowNode, e: React.MouseEvent) => void;
  onPort: (n: FlowNode, e: React.MouseEvent) => void;
}

const FcNode = memo(function FcNode({
  node, selected, status, icon, title, isTarget, isConnecting, showPort,
  onDown, onMenu, onPort,
}: FcNodeProps) {
  return (
    <div
      className={`fc-node ${selected ? "selected" : ""} ${status ? `st-${status}` : ""} ${isTarget ? "target" : ""}`}
      style={{ left: node.x, top: node.y, width: NODE_W, height: NODE_H }}
      onPointerDown={(e) => onDown(node, e)}
      onContextMenu={(e) => onMenu(node, e)}>
      <span className="fc-node-icon"><Icon name={icon} size={14} /></span>
      <span className="fc-node-text">
        <span className="nt">{title}{status && <em> · {status}</em>}</span>
        <span className="nl">{node.label || node.id}</span>
      </span>
      {showPort && (
        <span className={`fc-port ${isConnecting ? "connecting" : ""}`}
          title="drag to connect"
          onPointerDown={(e) => e.stopPropagation()}
          onClick={(e) => onPort(node, e)}>
          <Icon name="plus" size={10} />
        </span>
      )}
    </div>
  );
});

const FlowCanvas = forwardRef<CanvasHandle, Props>(function FlowCanvas(props, ref) {
  const { nodes, edges, selected, states, connecting, readOnly, hint, nodeMeta,
    onSelect, onMove, onMoveEnd, onPortClick, onConnect, onCancelConnect,
    onEdgeClick, onNodeMenu, onCanvasMenu, onDropNode } = props;

  const wrapRef = useRef<HTMLDivElement>(null);
  const [vp, setVp] = useState({ x: 60, y: 60, z: 1 });
  const vpRef = useRef(vp); vpRef.current = vp;
  const nodesRef = useRef(nodes); nodesRef.current = nodes;
  // Latest props/callbacks, read by the always-on global pointer listeners so
  // their effect can mount once instead of tearing down and re-subscribing on
  // every parent render — which, during a drag, happens on every frame because
  // onMove triggers the parent's setNodes and it passes fresh inline closures.
  const cb = useRef(props); cb.current = props;
  const mode = useRef<Mode>(null);
  const space = useRef(false);
  const [marquee, setMarquee] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const marqueeRef = useRef(marquee); marqueeRef.current = marquee;
  const [guides, setGuides] = useState<{ v?: number; h?: number }>({});
  const [hoverEdge, setHoverEdge] = useState(-1);
  const [connectPos, setConnectPos] = useState<{ x: number; y: number } | null>(null);
  const fitted = useRef(false);

  // Stable (reads only refs) so the [] pointer-listener effect and the per-node
  // callbacks below can close over one instance for the component's lifetime.
  const toWorld = useCallback((cx: number, cy: number) => {
    const r = wrapRef.current!.getBoundingClientRect();
    const { x, y, z } = vpRef.current;
    return { x: (cx - r.left - x) / z, y: (cy - r.top - y) / z };
  }, []);

  const fit = () => {
    const el = wrapRef.current;
    const ns = nodesRef.current;
    if (!el) return;
    if (!ns.length) { setVp({ x: 60, y: 60, z: 1 }); return; }
    const minX = Math.min(...ns.map((n) => n.x)), maxX = Math.max(...ns.map((n) => n.x + NODE_W));
    const minY = Math.min(...ns.map((n) => n.y)), maxY = Math.max(...ns.map((n) => n.y + NODE_H));
    const w = maxX - minX + 120, h = maxY - minY + 120;
    const z = Math.min(1.25, Math.max(0.25, Math.min(el.clientWidth / w, el.clientHeight / h)));
    setVp({ z, x: (el.clientWidth - (maxX - minX) * z) / 2 - minX * z,
            y: (el.clientHeight - (maxY - minY) * z) / 2 - minY * z });
  };

  const zoomAt = (cx: number, cy: number, factor: number) =>
    setVp((v) => {
      const z = Math.min(2.5, Math.max(0.25, v.z * factor));
      const r = wrapRef.current!.getBoundingClientRect();
      const wx = (cx - r.left - v.x) / v.z, wy = (cy - r.top - v.y) / v.z;
      return { z, x: cx - r.left - wx * z, y: cy - r.top - wy * z };
    });

  useImperativeHandle(ref, () => ({
    fit,
    zoomBy: (f) => {
      const el = wrapRef.current!;
      const r = el.getBoundingClientRect();
      zoomAt(r.left + el.clientWidth / 2, r.top + el.clientHeight / 2, f);
    },
    centerWorld: () => {
      const el = wrapRef.current!;
      return toWorld(el.getBoundingClientRect().left + el.clientWidth / 2,
                     el.getBoundingClientRect().top + el.clientHeight / 2);
    },
  }));

  // auto-fit once content arrives
  useEffect(() => {
    if (!fitted.current && nodes.length) { fitted.current = true; setTimeout(fit, 0); }
  }, [nodes.length]);

  // wheel: pan; ctrl/cmd+wheel or pinch: zoom (native listener → preventDefault allowed)
  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * 0.01));
      else setVp((v) => ({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY }));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // space-to-pan
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) {
        space.current = true;
        if (wrapRef.current) wrapRef.current.style.cursor = "grab";
        e.preventDefault();
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        space.current = false;
        if (wrapRef.current) wrapRef.current.style.cursor = "";
      }
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, []);

  // global move/up so drags survive leaving the canvas. Deps are [] — the
  // handlers read live props/callbacks through `cb.current`, so the window
  // listeners are attached once for the component's lifetime.
  useEffect(() => {
    const move = (e: PointerEvent) => {
      const m = mode.current;
      const { connecting, onMove } = cb.current;
      if (connecting) setConnectPos(toWorld(e.clientX, e.clientY));
      if (!m) return;
      if (m.kind === "pan") {
        setVp((v) => ({ ...v, x: m.ox + (e.clientX - m.sx), y: m.oy + (e.clientY - m.sy) }));
      } else if (m.kind === "marquee") {
        const p = toWorld(e.clientX, e.clientY);
        setMarquee({ x: Math.min(m.wx, p.x), y: Math.min(m.wy, p.y),
                     w: Math.abs(p.x - m.wx), h: Math.abs(p.y - m.wy) });
      } else if (m.kind === "drag" && onMove) {
        const { z } = vpRef.current;
        const dx = (e.clientX - m.sx) / z, dy = (e.clientY - m.sy) / z;
        if (!m.moved && Math.abs(dx) < 3 && Math.abs(dy) < 3) return;
        m.moved = true;
        const po = m.orig[m.primary];
        let px = Math.round((po.x + dx) / GRID) * GRID;
        let py = Math.round((po.y + dy) / GRID) * GRID;
        // smart alignment against unselected nodes
        const others = nodesRef.current.filter((n) => !(n.id in m.orig));
        const g: { v?: number; h?: number } = {};
        for (const o of others) {
          if (g.v === undefined && Math.abs(o.x - px) <= ALIGN) { px = o.x; g.v = o.x; }
          if (g.h === undefined && Math.abs(o.y - py) <= ALIGN) { py = o.y; g.h = o.y; }
        }
        setGuides(g);
        const adx = px - po.x, ady = py - po.y;
        const out: Record<string, { x: number; y: number }> = {};
        for (const [id, o] of Object.entries(m.orig)) out[id] = { x: o.x + adx, y: o.y + ady };
        onMove(out);
      }
    };
    const up = () => {
      const m = mode.current;
      mode.current = null;
      setGuides({});
      const { connecting, onCancelConnect, onSelect, onMoveEnd } = cb.current;
      if (m?.kind === "marquee") {
        const mq = marqueeRef.current;
        if (mq && (mq.w > 4 || mq.h > 4)) {
          onSelect(nodesRef.current.filter((n) =>
            n.x < mq.x + mq.w && n.x + NODE_W > mq.x &&
            n.y < mq.y + mq.h && n.y + NODE_H > mq.y).map((n) => n.id));
        } else if (connecting && onCancelConnect) {
          onCancelConnect();
        } else {
          onSelect([]);
        }
        setMarquee(null);
      }
      if (m?.kind === "drag" && m.moved && onMoveEnd) onMoveEnd();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
  }, []);

  // All interaction handlers are stable ([] deps, reading live props via
  // cb.current and nodes via nodesRef) so they can be passed to memoized FcNodes
  // without defeating the memo.
  const wrapDown = useCallback((e: React.PointerEvent) => {
    if (e.button === 1 || (e.button === 0 && space.current)) {
      const v = vpRef.current;
      mode.current = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: v.x, oy: v.y };
      e.preventDefault();
      return;
    }
    if (e.button === 0) {
      const p = toWorld(e.clientX, e.clientY);
      mode.current = { kind: "marquee", wx: p.x, wy: p.y };
    }
  }, [toWorld]);

  const handleNodeDown = useCallback((n: FlowNode, e: React.PointerEvent) => {
    e.stopPropagation();
    if (e.button !== 0 || space.current) { wrapDown(e); return; }
    const { connecting, onConnect, selected, readOnly, onMove, onSelect } = cb.current;
    if (connecting && onConnect) {
      if (connecting !== n.id) onConnect(connecting, n.id);
      return;
    }
    let ids: string[];
    if (e.shiftKey) {
      ids = selected.includes(n.id) ? selected.filter((s) => s !== n.id) : [...selected, n.id];
    } else {
      ids = selected.includes(n.id) ? selected : [n.id];
    }
    onSelect(ids);
    if (readOnly || !onMove || !ids.includes(n.id)) return;
    const orig: Record<string, { x: number; y: number }> = {};
    nodesRef.current.forEach((x) => { if (ids.includes(x.id)) orig[x.id] = { x: x.x, y: x.y }; });
    mode.current = { kind: "drag", sx: e.clientX, sy: e.clientY, orig, primary: n.id, moved: false };
  }, [wrapDown]);

  const handleNodeMenu = useCallback((n: FlowNode, e: React.MouseEvent) => {
    const { onNodeMenu, selected, onSelect } = cb.current;
    if (!onNodeMenu) return;
    e.preventDefault(); e.stopPropagation();
    if (!selected.includes(n.id)) onSelect([n.id]);
    onNodeMenu(n.id, { x: e.clientX, y: e.clientY });
  }, []);

  const handlePort = useCallback((n: FlowNode, e: React.MouseEvent) => {
    e.stopPropagation();
    cb.current.onPortClick?.(n.id);
  }, []);

  // One id→node map per node-set instead of nodes.find() inside every edge and
  // the connect-source lookup: the edge pass drops from O(edges × nodes) to
  // O(edges), and pan/zoom/hover re-renders (nodes unchanged) reuse the map.
  const byId = useMemo(() => {
    const m = new Map<string, FlowNode>();
    for (const n of nodes) m.set(n.id, n);
    return m;
  }, [nodes]);

  const src = connecting ? byId.get(connecting) ?? null : null;
  const pct = Math.round(vp.z * 100);

  // minimap geometry — one pass over nodes rather than four spread scans
  const bounds = useMemo(() => {
    if (!nodes.length) return { x: 0, y: 0, w: 1000, h: 700 };
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of nodes) {
      if (n.x < minX) minX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.x + NODE_W > maxX) maxX = n.x + NODE_W;
      if (n.y + NODE_H > maxY) maxY = n.y + NODE_H;
    }
    return { x: minX - 60, y: minY - 60, w: maxX - minX + 120, h: maxY - minY + 120 };
  }, [nodes]);
  const mScale = Math.min(MINI_W / bounds.w, MINI_H / bounds.h);
  const el = wrapRef.current;
  const view = el ? { x: -vp.x / vp.z, y: -vp.y / vp.z,
                      w: el.clientWidth / vp.z, h: el.clientHeight / vp.z } : null;
  const miniJump = (e: React.PointerEvent) => {
    e.stopPropagation();
    const r = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const wx = bounds.x + (e.clientX - r.left) / mScale;
    const wy = bounds.y + (e.clientY - r.top) / mScale;
    const w = wrapRef.current!;
    setVp((v) => ({ ...v, x: w.clientWidth / 2 - wx * v.z, y: w.clientHeight / 2 - wy * v.z }));
  };

  return (
    <div className="fc-wrap" ref={wrapRef}
      onPointerDown={wrapDown}
      onContextMenu={(e) => {
        if (!onCanvasMenu) return;
        e.preventDefault();
        onCanvasMenu({ x: e.clientX, y: e.clientY }, toWorld(e.clientX, e.clientY));
      }}
      onDragOver={(e) => { if (onDropNode) e.preventDefault(); }}
      onDrop={(e) => {
        const type = e.dataTransfer.getData("application/x-flow-node");
        if (type && onDropNode) {
          e.preventDefault();
          const p = toWorld(e.clientX, e.clientY);
          onDropNode(type, { x: p.x - NODE_W / 2, y: p.y - NODE_H / 2 });
        }
      }}>
      <div className="fc-grid" style={{
        backgroundSize: `${22 * vp.z}px ${22 * vp.z}px`,
        backgroundPosition: `${vp.x}px ${vp.y}px`,
      }} />
      <div className="fc-world" style={{ transform: `translate(${vp.x}px, ${vp.y}px) scale(${vp.z})` }}>
        <svg className="fc-svg" width="1" height="1">
          <defs>
            <marker id="fc-arrow" viewBox="0 0 10 10" refX="9" refY="5"
              markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 9 5 L 0 9" fill="none" stroke="context-stroke" strokeWidth="1.6" />
            </marker>
          </defs>
          {edges.map((e, i) => {
            const a = byId.get(e.source);
            const b = byId.get(e.target);
            if (!a || !b) return null;
            const d = edgePath(a, b);
            const color = e.when === "true" ? "var(--green)"
              : e.when === "false" ? "var(--red)"
              : hoverEdge === i ? "var(--primary)" : "var(--divider)";
            const mx = (a.x + NODE_W + b.x) / 2, my = (a.y + b.y + NODE_H) / 2;
            return (
              <g key={i}>
                <path d={d} fill="none" stroke="transparent" strokeWidth={12}
                  style={{ pointerEvents: onEdgeClick ? "stroke" : "none", cursor: "pointer" }}
                  onMouseEnter={() => setHoverEdge(i)} onMouseLeave={() => setHoverEdge(-1)}
                  onClick={(ev) => { ev.stopPropagation();
                    onEdgeClick && onEdgeClick(i, { x: ev.clientX, y: ev.clientY }); }}
                  onPointerDown={(ev) => ev.stopPropagation()} />
                <path d={d} fill="none" stroke={color} className="fc-edge"
                  strokeWidth={hoverEdge === i ? 2.2 : 1.5} markerEnd="url(#fc-arrow)" />
                {e.when && (
                  <g transform={`translate(${mx}, ${my})`} style={{ pointerEvents: "none" }}>
                    <rect x={-(e.when.length * 3.4 + 8)} y={-9}
                      width={e.when.length * 6.8 + 16} height={18} rx={9}
                      className="fc-edge-pill" />
                    <text textAnchor="middle" dominantBaseline="central" className="fc-edge-text">
                      {e.when}</text>
                  </g>
                )}
              </g>
            );
          })}
          {guides.v !== undefined && (
            <line x1={guides.v} y1={-100000} x2={guides.v} y2={100000} className="fc-guide" />)}
          {guides.h !== undefined && (
            <line x1={-100000} y1={guides.h} x2={100000} y2={guides.h} className="fc-guide" />)}
          {src && connectPos && (
            <path className="fc-connect-preview" fill="none"
              d={`M ${src.x + NODE_W} ${src.y + NODE_H / 2} L ${connectPos.x} ${connectPos.y}`} />
          )}
        </svg>
        {nodes.map((n) => {
          const meta = nodeMeta?.(n.type);
          return (
            <FcNode key={n.id} node={n}
              selected={selected.includes(n.id)}
              status={states?.[n.id]?.status ?? ""}
              icon={meta?.icon ?? "box"}
              title={meta?.title ?? n.type}
              isTarget={Boolean(connecting) && connecting !== n.id}
              isConnecting={connecting === n.id}
              showPort={Boolean(onPortClick) && n.type !== "end"}
              onDown={handleNodeDown} onMenu={handleNodeMenu} onPort={handlePort} />
          );
        })}
        {marquee && (
          <div className="fc-marquee" style={{ left: marquee.x, top: marquee.y,
            width: marquee.w, height: marquee.h }} />
        )}
      </div>

      {hint && nodes.length <= 2 && <div className="fc-hint">{hint}</div>}

      <div className="fc-minimap" onPointerDown={miniJump}
        onPointerMove={(e) => { if (e.buttons === 1) miniJump(e); }}>
        <svg width={MINI_W} height={MINI_H}>
          {nodes.map((n) => (
            <rect key={n.id} className={`mm-node ${selected.includes(n.id) ? "sel" : ""}`}
              x={(n.x - bounds.x) * mScale} y={(n.y - bounds.y) * mScale}
              width={Math.max(3, NODE_W * mScale)} height={Math.max(2, NODE_H * mScale)} rx={1.5} />
          ))}
          {view && (
            <rect className="mm-view"
              x={(view.x - bounds.x) * mScale} y={(view.y - bounds.y) * mScale}
              width={view.w * mScale} height={view.h * mScale} rx={2} />
          )}
        </svg>
      </div>

      <div className="fc-zoom" onPointerDown={(e) => e.stopPropagation()}>
        <button className="ghost" title="zoom in" onClick={() => {
          const w = wrapRef.current!.getBoundingClientRect();
          zoomAt(w.left + w.width / 2, w.top + w.height / 2, 1.2); }}>
          <Icon name="plus" size={13} /></button>
        <button className="ghost fc-pct" title="reset to 100%"
          onClick={() => setVp((v) => ({ ...v, z: 1 }))}>{pct}%</button>
        <button className="ghost" title="zoom out" onClick={() => {
          const w = wrapRef.current!.getBoundingClientRect();
          zoomAt(w.left + w.width / 2, w.top + w.height / 2, 1 / 1.2); }}>
          <Icon name="minus" size={13} /></button>
        <button className="ghost" title="fit view (0)" onClick={fit}>
          <Icon name="fit" size={13} /></button>
      </div>
    </div>
  );
});

export default FlowCanvas;
