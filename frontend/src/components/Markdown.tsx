// Rich rendering for agent responses: GitHub-flavoured markdown plus live
// Mermaid diagrams. Mermaid is heavy, so it is lazy-loaded only when a message
// actually contains a ```mermaid block — the main bundle stays lean.

import React, { memo, useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import type { Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
// A curated language set (not the full highlight.js registry) keeps the
// bundle lean while covering what agents actually emit when explaining code.
import hljsBash from "highlight.js/lib/languages/bash";
import hljsC from "highlight.js/lib/languages/c";
import hljsCpp from "highlight.js/lib/languages/cpp";
import hljsCss from "highlight.js/lib/languages/css";
import hljsDiff from "highlight.js/lib/languages/diff";
import hljsGo from "highlight.js/lib/languages/go";
import hljsJava from "highlight.js/lib/languages/java";
import hljsJson from "highlight.js/lib/languages/json";
import hljsMd from "highlight.js/lib/languages/markdown";
import hljsPython from "highlight.js/lib/languages/python";
import hljsRust from "highlight.js/lib/languages/rust";
import hljsSql from "highlight.js/lib/languages/sql";
import hljsTs from "highlight.js/lib/languages/typescript";
import hljsXml from "highlight.js/lib/languages/xml";
import hljsYaml from "highlight.js/lib/languages/yaml";

// Signaling + chunking (Mayer / code eye-tracking research): syntax colors
// act as "beacons" so a reader's eye lands on structure, not a grey wall.
const HLJS_LANGS = {
  bash: hljsBash, sh: hljsBash, c: hljsC, cpp: hljsCpp, css: hljsCss,
  diff: hljsDiff, go: hljsGo, java: hljsJava, json: hljsJson,
  markdown: hljsMd, python: hljsPython, py: hljsPython, rust: hljsRust,
  sql: hljsSql, typescript: hljsTs, ts: hljsTs, tsx: hljsTs,
  javascript: hljsTs, js: hljsTs, jsx: hljsTs, xml: hljsXml, html: hljsXml,
  yaml: hljsYaml, yml: hljsYaml,
};

// Split a `language-python:app/main.py` fence class into a clean
// `language-python` (so rehype-highlight recognizes the language) plus a
// `data-filename` the code renderer reads. Runs BEFORE rehype-highlight.
function rehypeFilenameFence() {
  return (tree: unknown) => {
    const visit = (node: {
      tagName?: string; properties?: Record<string, unknown>;
      children?: unknown[];
    }) => {
      if (node.tagName === "code" && node.properties) {
        const cls = node.properties.className;
        const list = Array.isArray(cls) ? cls as string[] : [];
        const langClass = list.find((c) => c.startsWith("language-"));
        if (langClass && langClass.includes(":")) {
          const [lang, ...rest] = langClass.slice("language-".length).split(":");
          node.properties.className = [`language-${lang}`];
          node.properties["data-filename"] = rest.join(":");
        }
      }
      (node.children as { tagName?: string }[] | undefined)?.forEach(
        (c) => visit(c as Parameters<typeof visit>[0]));
    };
    visit(tree as Parameters<typeof visit>[0]);
  };
}

let mermaidPromise: Promise<typeof import("mermaid").default> | null = null;

function loadMermaid() {
  if (!mermaidPromise) mermaidPromise = import("mermaid").then((m) => m.default);
  return mermaidPromise;
}

/* Diagrams take their palette from the live theme tokens, re-read on every
   render, so a diagram drawn in light mode isn't a block of dark-theme boxes.
   Only literal hex tokens are passed: mermaid's color math can't parse
   color-mix(). */
function mermaidConfig() {
  const s = getComputedStyle(document.documentElement);
  const v = (name: string, fallback: string) => s.getPropertyValue(name).trim() || fallback;
  return {
    startOnLoad: false,
    securityLevel: "strict" as const,
    theme: "base" as const,
    darkMode: s.colorScheme === "dark",
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
    themeVariables: {
      background: v("--bg2", "#FFFFFF"),
      primaryColor: v("--bg3", "#F0F0F3"),
      primaryTextColor: v("--fg", "#16181D"),
      primaryBorderColor: v("--divider", "#D2D4DA"),
      secondaryColor: v("--bg2", "#FFFFFF"),
      tertiaryColor: v("--bg", "#FAFAFB"),
      lineColor: v("--muted", "#878C96"),
      textColor: v("--fg2", "#555A64"),
      fontSize: "13px",
    },
  };
}

let diagramSeq = 0;

function Mermaid({ code }: { code: string }) {
  const [svg, setSvg] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    setSvg(""); setFailed(false);
    const id = `mmd-${++diagramSeq}`;
    loadMermaid()
      .then((mermaid) => { mermaid.initialize(mermaidConfig()); return mermaid.render(id, code); })
      .then((res) => { if (alive) setSvg(res.svg); })
      .catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; };
  }, [code]);

  // If the model emitted invalid Mermaid, don't blow up — show the source.
  if (failed) {
    return (
      <div className="code-block diagram">
        <div className="code-lang">diagram · mermaid (unrenderable)</div>
        <pre><code>{code}</code></pre>
      </div>
    );
  }
  if (!svg) return <div className="diagram-loading muted small">rendering diagram…</div>;
  return (
    <div className="mermaid-diagram" role="img" aria-label="diagram"
      dangerouslySetInnerHTML={{ __html: svg }} />
  );
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState(false);
  return (
    <button className="code-copy" onClick={() => {
      navigator.clipboard?.writeText(text).then(() => {
        setDone(true); setTimeout(() => setDone(false), 1200);
      });
    }}>{done ? "copied" : "copy"}</button>
  );
}

const CALLOUT_META: Record<string, { label: string; type: string }> = {
  NOTE: { label: "Note", type: "note" },
  TIP: { label: "Tip", type: "tip" },
  IMPORTANT: { label: "Important", type: "important" },
  WARNING: { label: "Warning", type: "warning" },
  CAUTION: { label: "Caution", type: "warning" },
};

// Detect a GitHub-style callout marker (`[!NOTE]`) at the start of a
// blockquote, strip the marker text, and return the label + cleaned body.
// Returns null for a plain blockquote so it renders normally. Only the first
// text node is rewritten (immutably) — everything else passes through, so
// inline code/links inside the callout still render.
function calloutKind(children: React.ReactNode):
  { label: string; type: string; body: React.ReactNode } | null {
  const nodes = React.Children.toArray(children);
  const firstEl = nodes.find(
    (n): n is React.ReactElement<{ children?: React.ReactNode }> =>
      React.isValidElement(n));
  if (!firstEl) return null;
  const inner = React.Children.toArray(firstEl.props.children);
  const lead = inner[0];
  if (typeof lead !== "string") return null;
  const m = /^\s*\[!(\w+)\]\s*/.exec(lead);
  if (!m || !CALLOUT_META[m[1].toUpperCase()]) return null;
  const stripped = lead.slice(m[0].length);
  const newParagraph = React.cloneElement(firstEl, {
    children: [stripped, ...inner.slice(1)],
  });
  const body = nodes.map((n) => (n === firstEl ? newParagraph : n));
  return { ...CALLOUT_META[m[1].toUpperCase()], body };
}

const components: Components = {
  // react-markdown wraps block code in <pre>; we render our own container in
  // `code`, so make <pre> a transparent pass-through to avoid double nesting.
  pre: ({ children }) => <>{children}</>,
  code({ className, children, ...props }) {
    const text = String(children).replace(/\n$/, "");
    // The filename hint (```python:app/main.py) was split off into
    // data-filename by rehypeFilenameFence so the highlighter sees a clean
    // language; read it back here for the header (coherence: WHERE this lives).
    const lang = /language-([\w-]+)/.exec(className || "")?.[1];
    const filename = (props as Record<string, string>)["data-filename"];
    const isBlock = Boolean(lang) || text.includes("\n");
    if (!isBlock) return <code className="inline-code">{children}</code>;
    if (lang === "mermaid") return <Mermaid code={text} />;
    // rehype-highlight has already tokenized `children` into colored spans;
    // pass them straight through rather than re-flattening to plain text.
    return (
      <div className="code-block">
        <div className="code-head">
          <span className="code-lang">
            {filename ? <span className="code-file">{filename}</span> : (lang || "code")}
          </span>
          <CopyButton text={text} />
        </div>
        <pre><code className={`hljs ${className || ""}`}>{children}</code></pre>
      </div>
    );
  },
  // Callout blocks (signaling principle): GitHub-style `> [!NOTE] ...` /
  // [!TIP] / [!WARNING] / [!IMPORTANT] render as a visually distinct box so
  // the key takeaway is separated from surrounding prose instead of blending
  // into it. Falls back to a normal blockquote when there's no marker.
  blockquote: ({ children }) => {
    const kind = calloutKind(children);
    if (!kind) return <blockquote>{children}</blockquote>;
    return (
      <div className={`callout-md ${kind.type}`}>
        <div className="callout-md-label">{kind.label}</div>
        <div className="callout-md-body">{kind.body}</div>
      </div>
    );
  },
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noreferrer">{children}</a>
  ),
  table: ({ children }) => (
    <div className="table-wrap"><table>{children}</table></div>
  ),
};

// Parsing markdown + running rehype-highlight is expensive. In a streaming
// chat the whole message list re-renders on every token, so without memoizing
// every *completed* message would re-parse on each tick of the active reply.
// memo keys on the `children` string, so only messages whose text actually
// changed (the one being streamed) do the work.
function Markdown({ children }: { children: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[
          rehypeFilenameFence,
          [rehypeHighlight, {
            languages: HLJS_LANGS, detect: true, ignoreMissing: true,
          }],
        ]}
        components={components}
      >
        {children}
      </ReactMarkdown>
    </div>
  );
}

export default memo(Markdown);
