"""Standalone HTML page for a shared read-only chat link.

Deliberately not part of the React bundle. A visitor holding a share link is
not a CodeForge user: they should not download the whole admin SPA, and the page
must keep working when the bundle is absent (a wheel installed without built
assets still serves shares).

Two details are load-bearing rather than cosmetic:

- **The AI disclosure is static markup**, rendered above the composer by the
  server. EU AI Act Article 50(1) requires a person be informed they are
  interacting with an AI system, and a disclosure injected by JavaScript
  disappears exactly when scripts fail. It is in the HTML, so it cannot.
- **No token is written into a form action or link.** The share token appears
  once, in the fetch URLs, and is never placed anywhere a browser would put it
  in a Referer header to a third party.
"""

from __future__ import annotations

import html

DISCLOSURE = ("You are chatting with an AI assistant. Answers are generated "
              "from indexed material and can be wrong — verify anything that "
              "matters.")

_PAGE = """<div id="app">
  <header>
    <div class="brand">__BRAND__</div>
    <div class="label">__LABEL__</div>
  </header>

  <main id="log" aria-live="polite">
    <div class="msg bot"><div class="bubble">__GREETING__</div></div>
  </main>

  <div class="composer">
    <p class="disclosure" role="note">__DISCLOSURE__</p>
    <form id="f" autocomplete="off">
      <input id="q" type="text" placeholder="Ask a question…"
             aria-label="Your question" required>
      <button id="send" type="submit">Send</button>
    </form>
  </div>
</div>

<style>
  :root { --accent: __ACCENT__; --bg: #ffffff; --fg: #111827; --muted: #6b7280;
          --line: #e5e7eb; --bot: #f3f4f6; }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #0b0f19; --fg: #e5e7eb; --muted: #9ca3af;
            --line: #1f2937; --bot: #161d2d; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, sans-serif; }
  #app { display: flex; flex-direction: column; height: 100vh;
         max-width: 780px; margin: 0 auto; }
  header { padding: 14px 18px; border-bottom: 1px solid var(--line); }
  .brand { font-weight: 650; color: var(--accent); }
  .label { font-size: 13px; color: var(--muted); margin-top: 2px; }
  main { flex: 1; overflow-y: auto; padding: 18px; }
  .msg { display: flex; margin-bottom: 14px; }
  .msg.me { justify-content: flex-end; }
  .bubble { max-width: 82%; padding: 10px 13px; border-radius: 14px;
            background: var(--bot); white-space: pre-wrap;
            overflow-wrap: anywhere; }
  .msg.me .bubble { background: var(--accent); color: #fff; }
  .msg.err .bubble { background: #fef2f2; color: #b91c1c; }
  .composer { border-top: 1px solid var(--line); padding: 10px 18px 16px; }
  .disclosure { margin: 0 0 8px; font-size: 12px; color: var(--muted); }
  form { display: flex; gap: 8px; }
  input { flex: 1; padding: 11px 13px; border: 1px solid var(--line);
          border-radius: 10px; background: var(--bg); color: var(--fg);
          font: inherit; }
  input:focus-visible, button:focus-visible { outline: 2px solid var(--accent);
          outline-offset: 1px; }
  button { padding: 11px 18px; border: 0; border-radius: 10px;
           background: var(--accent); color: #fff; font: inherit;
           font-weight: 550; cursor: pointer; }
  button[disabled] { opacity: .55; cursor: default; }
</style>

<script>
(function () {
  var TOKEN = "__TOKEN__";
  var log = document.getElementById("log");
  var form = document.getElementById("f");
  var input = document.getElementById("q");
  var send = document.getElementById("send");
  var conversationId = "";

  function bubble(text, cls) {
    var wrap = document.createElement("div");
    wrap.className = "msg " + cls;
    var b = document.createElement("div");
    b.className = "bubble";
    b.textContent = text;
    wrap.appendChild(b);
    log.appendChild(wrap);
    log.scrollTop = log.scrollHeight;
    return b;
  }

  form.addEventListener("submit", async function (e) {
    e.preventDefault();
    var text = input.value.trim();
    if (!text) return;
    input.value = "";
    send.disabled = true;
    bubble(text, "me");
    var out = bubble("…", "bot");
    var first = true;

    try {
      var res = await fetch("/api/public/share/" + TOKEN + "/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text, conversation_id: conversationId })
      });
      if (!res.ok) throw new Error(
        res.status === 404 ? "This link is no longer valid." :
        "Request failed (" + res.status + ")");

      // NDJSON: one JSON object per line, same framing as the authenticated
      // chat stream. Buffer partial lines across chunk boundaries.
      var reader = res.body.getReader();
      var dec = new TextDecoder();
      var buf = "";
      while (true) {
        var r = await reader.read();
        if (r.done) break;
        buf += dec.decode(r.value, { stream: true });
        var lines = buf.split("\\n");
        buf = lines.pop();
        for (var i = 0; i < lines.length; i++) {
          if (!lines[i].trim()) continue;
          var ev = JSON.parse(lines[i]);
          if (ev.type === "meta" && ev.conversation_id) {
            conversationId = ev.conversation_id;
          } else if (ev.type === "delta") {
            if (first) { out.textContent = ""; first = false; }
            out.textContent += ev.text;
            log.scrollTop = log.scrollHeight;
          } else if (ev.type === "error") {
            throw new Error(ev.error || "Something went wrong.");
          }
        }
      }
      if (first) out.textContent = "(no answer returned)";
    } catch (err) {
      out.parentElement.className = "msg err";
      out.textContent = err.message || String(err);
    } finally {
      send.disabled = false;
      input.focus();
    }
  });

  input.focus();
})();
</script>
"""


_DOC = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>__TITLE__</title>
</head>
<body>
__BODY__
</body>
</html>
"""


def render(brand: str, label: str, token: str, accent: str = "",
           greeting: str = "") -> str:
    """The complete HTML document for a live share link.

    Every interpolated value is HTML-escaped: `label` is admin-supplied free
    text and `brand` is a white-label setting, so neither is trusted markup.

    `noindex` matters — a share URL is a bearer credential in a path, and a
    crawler that finds one should not put it in an index.
    """
    greeting = greeting or ("Ask me anything about the material this link "
                            "gives you access to.")
    brand = brand or "CodeForge"
    body = (_PAGE
            .replace("__BRAND__", html.escape(brand))
            .replace("__LABEL__", html.escape(label))
            .replace("__GREETING__", html.escape(greeting))
            .replace("__DISCLOSURE__", html.escape(DISCLOSURE))
            .replace("__ACCENT__", html.escape(accent or "#4f46e5"))
            .replace("__TOKEN__", html.escape(token)))
    title = f"{label} · {brand}" if label else brand
    return _DOC.replace("__TITLE__", html.escape(title)).replace("__BODY__", body)
