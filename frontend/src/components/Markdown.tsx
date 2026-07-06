// Rich rendering for agent responses: GitHub-flavoured markdown plus live
// Mermaid diagrams. Mermaid is heavy, so it is lazy-loaded only when a message
// actually contains a ```mermaid block — the main bundle stays lean.

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import type { Components } from "react-markdown";
import remarkGfm from "remark-gfm";

let mermaidPromise: Promise<typeof import("mermaid").default> | null = null;

function loadMermaid() {
  if (!mermaidPromise) {
    mermaidPromise = import("mermaid").then((m) => {
      m.default.initialize({
        startOnLoad: false,
        theme: "dark",
        securityLevel: "strict",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
      });
      return m.default;
    });
  }
  return mermaidPromise;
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
      .then((mermaid) => mermaid.render(id, code))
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

const components: Components = {
  // react-markdown wraps block code in <pre>; we render our own container in
  // `code`, so make <pre> a transparent pass-through to avoid double nesting.
  pre: ({ children }) => <>{children}</>,
  code({ className, children }) {
    const text = String(children).replace(/\n$/, "");
    const lang = /language-([\w-]+)/.exec(className || "")?.[1];
    const isBlock = Boolean(lang) || text.includes("\n");
    if (!isBlock) return <code className="inline-code">{children}</code>;
    if (lang === "mermaid") return <Mermaid code={text} />;
    return (
      <div className="code-block">
        <div className="code-head">
          <span className="code-lang">{lang || "code"}</span>
          <CopyButton text={text} />
        </div>
        <pre><code>{text}</code></pre>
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

export default function Markdown({ children }: { children: string }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {children}
      </ReactMarkdown>
    </div>
  );
}
