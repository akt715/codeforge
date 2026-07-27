"""Standalone HTML page for a shared read-only chat link.

Deliberately not part of the React bundle. A visitor holding a share link is
not a CodeForge user: they should not download the whole admin SPA, and the page
must keep working when the bundle is absent (a wheel installed without built
assets still serves shares).

Two details are load-bearing rather than cosmetic:

- **The AI disclosure is static markup**, rendered above the composer by the
  server. EU AI Act Article 50(1) requires a person be informed they are
  interacting with an AI system, and a disclosure injected by JavaScript
  disappears exactly when scripts fail. It is in the HTML, so it cannot. This
  holds in embed mode too — the chrome a client hides is the header, never the
  disclosure, because a widget dropped into someone's marketing site is exactly
  the case Article 50 is written for.
- **No token is written into a form action or link.** The share token appears
  once, in the fetch URLs, and is never placed anywhere a browser would put it
  in a Referer header to a third party.

The module also emits the loader script served at `/embed/{token}.js`, which
puts the page in a launcher + iframe on a client's own site. Three constraints
shaped it:

- **It runs in someone else's page**, so it declares no globals, adds no CSS
  rules, touches nothing it did not create, and is idempotent if included twice.
- **It fetches nothing.** The only network request it causes is the iframe
  itself, on first open; an unopened widget costs a visitor nothing and cannot
  leak that they were on the page.
- **Its origin comes from its own `src`**, not from the server's idea of where
  it lives. A deployment behind a proxy, a custom domain or a tunnel would
  otherwise hard-code the wrong host into every client's site.
"""

from __future__ import annotations

import html
import json

DISCLOSURE = ("You are chatting with an AI assistant. Answers are generated "
              "from indexed material and can be wrong — verify anything that "
              "matters.")

# Shown above the hand-off form. Deliberately says what happened ("not in the
# material") rather than implying the visitor asked badly, and promises only a
# reply from a person — the operator decides what follow-up actually means.
LEAD_INTRO = ("That isn't in the material I can see. Leave your email and a "
              "person will follow up.")

_HEADER = """  <header>
    <div class="brand">__BRAND__</div>
    <div class="label">__LABEL__</div>
  </header>
"""

# Shown only after a turn the material could not answer, and only on a share
# with lead capture enabled. Static markup rather than JavaScript-built, for the
# same reason the disclosure is: the form is the commercial point of the
# feature, and a form that exists only if a script ran is a form that sometimes
# does not exist. `hidden` is removed by the stream handler.
_LEAD = """    <div id="lead" class="lead" hidden>
      <p class="lead-intro">__LEAD_INTRO__</p>
      <form id="leadf">
        <input id="lead-email" type="email" required
               placeholder="you@company.com" aria-label="Your email address">
        <button type="submit">Send</button>
        <input id="lead-note" type="text" class="lead-note"
               placeholder="Anything else we should know? (optional)"
               aria-label="Note (optional)" maxlength="2000">
      </form>
      <p id="lead-status" class="lead-status" role="status"></p>
    </div>
"""

_PAGE = """<div id="app">
__HEADER__
  <main id="log" aria-live="polite">
    <div class="msg bot"><div class="bubble">__GREETING__</div></div>
  </main>

  <div class="composer">
__LEAD__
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
  /* `hidden` has to beat the layout rules below, or the lead form ships
     visible on every page load. */
  [hidden] { display: none !important; }
  .lead { border: 1px solid var(--line); border-radius: 12px;
          padding: 12px; margin-bottom: 10px; }
  .lead-intro { margin: 0 0 8px; font-size: 13px; }
  /* The note wraps onto its own row under the address and the button, rather
     than squeezing three controls into one line at iframe width. */
  #leadf { flex-wrap: wrap; }
  .lead-note { flex: 1 1 100%; margin-top: 8px; }
  .lead-status { margin: 8px 0 0; font-size: 12px; color: var(--muted); }
__EMBED_CSS__</style>

<script>
(function () {
  var TOKEN = "__TOKEN__";
  var log = document.getElementById("log");
  var form = document.getElementById("f");
  var input = document.getElementById("q");
  var send = document.getElementById("send");
  // Null on a share with lead capture switched off — the markup is simply not
  // rendered, so every use below is guarded rather than the feature being
  // hidden with CSS a visitor could re-enable.
  var lead = document.getElementById("lead");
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
          } else if (ev.type === "done") {
            // The one turn where a human hand-off is worth offering: the
            // material did not contain the answer.
            if (ev.no_answer && lead && conversationId) {
              lead.hidden = false;
              log.scrollTop = log.scrollHeight;
            }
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

  if (lead) {
    var leadForm = document.getElementById("leadf");
    var leadEmail = document.getElementById("lead-email");
    var leadNote = document.getElementById("lead-note");
    var leadStatus = document.getElementById("lead-status");

    leadForm.addEventListener("submit", async function (e) {
      e.preventDefault();
      if (!conversationId) return;
      leadStatus.textContent = "Sending…";
      try {
        var res = await fetch("/api/public/share/" + TOKEN + "/lead", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            conversation_id: conversationId,
            email: leadEmail.value.trim(),
            note: leadNote.value.trim()
          })
        });
        if (!res.ok) throw new Error(
          res.status === 422 ? "That address doesn't look right."
                             : "Couldn't send that just now.");
        // Replaced rather than merely hidden: the request is recorded, and
        // re-showing an empty form invites a second identical submission.
        lead.textContent = "Thanks — someone will get back to you.";
      } catch (err) {
        leadStatus.textContent = err.message || String(err);
      }
    });
  }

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

# Embed mode. The standalone page centres a reading-width column on a big
# screen; inside a ~380px iframe that same rule wastes the frame, so the column
# cap is lifted and the app is told to fill its host rather than assume a
# viewport it no longer owns.
_EMBED_CSS = """  html, body { height: 100%; }
  #app { max-width: none; height: 100%; }
  main { padding: 14px; }
  .composer { padding: 10px 14px 14px; }
"""

# Served at /embed/{token}.js. Plain ES5-era JavaScript on purpose: it runs in
# whatever browsers a client's own visitors bring, and a build step for eleven
# elements would be absurd.
_EMBED_JS = """(function () {
  var TOKEN = __TOKEN__;
  var LAUNCHER = __LAUNCHER__;
  var ACCENT = __ACCENT__;
  var MOUNT_ID = "codeforge-share-widget";

  // Included twice (a tag-manager duplicate, a partial rendered on two
  // templates) must not mean two launchers.
  if (document.getElementById(MOUNT_ID)) return;

  // The host, taken from this script's own URL rather than baked in at render
  // time: the server does not reliably know its public origin behind a proxy,
  // custom domain or tunnel, but the tag the client pasted always does.
  var me = document.currentScript;
  if (!me) {
    var tags = document.getElementsByTagName("script");
    for (var i = tags.length - 1; i >= 0; i--) {
      if (tags[i].src && tags[i].src.indexOf("/embed/" + TOKEN + ".js") > -1) {
        me = tags[i];
        break;
      }
    }
  }
  if (!me || !me.src || me.src.indexOf("/embed/") < 0) return;
  var base = me.src.slice(0, me.src.lastIndexOf("/embed/"));

  function start() {
    var mount = document.createElement("div");
    mount.id = MOUNT_ID;
    // Inline styles, not a stylesheet: this page belongs to someone else and a
    // rule of ours must never reach an element of theirs.
    mount.style.cssText = "position:fixed;right:20px;bottom:20px;z-index:2147483000;";

    var panel = document.createElement("div");
    panel.style.cssText = "display:none;width:380px;max-width:calc(100vw - 40px);" +
      "height:560px;max-height:calc(100vh - 120px);margin-bottom:12px;" +
      "border-radius:14px;overflow:hidden;background:#fff;" +
      "box-shadow:0 12px 40px rgba(0,0,0,.28);";

    var button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-expanded", "false");
    button.setAttribute("aria-label", LAUNCHER);
    button.textContent = LAUNCHER;
    button.style.cssText = "display:block;margin-left:auto;padding:12px 18px;" +
      "border:0;border-radius:999px;background:" + ACCENT + ";color:#fff;" +
      "font:550 15px/1.2 ui-sans-serif,system-ui,-apple-system,sans-serif;" +
      "cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,.22);";

    var frame = null;
    function open() {
      if (!frame) {
        // Created on first open, so an unopened widget makes no request at
        // all: a visitor who never clicks costs nothing and starts no
        // conversation the operator would see in the transcripts.
        frame = document.createElement("iframe");
        frame.src = base + "/s/" + TOKEN + "?embed=1";
        frame.title = LAUNCHER;
        frame.style.cssText = "width:100%;height:100%;border:0;display:block;";
        panel.appendChild(frame);
      }
      panel.style.display = "block";
      button.setAttribute("aria-expanded", "true");
      button.textContent = "Close";
    }
    function close() {
      panel.style.display = "none";
      button.setAttribute("aria-expanded", "false");
      button.textContent = LAUNCHER;
    }
    button.addEventListener("click", function () {
      if (panel.style.display === "block") { close(); } else { open(); }
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && panel.style.display === "block") close();
    });

    mount.appendChild(panel);
    mount.appendChild(button);
    document.body.appendChild(mount);
  }

  // `async` means this can run before <body> exists.
  if (document.body) {
    start();
  } else {
    document.addEventListener("DOMContentLoaded", start);
  }
})();
"""


def render(brand: str, label: str, token: str, accent: str = "",
           greeting: str = "", embed: bool = False,
           capture_leads: bool = True) -> str:
    """The complete HTML document for a live share link.

    Every interpolated value is HTML-escaped: `label` is admin-supplied free
    text and `brand` is a white-label setting, so neither is trusted markup.

    `noindex` matters — a share URL is a bearer credential in a path, and a
    crawler that finds one should not put it in an index.

    `embed=True` is the same page inside a client's own site: the header goes
    (their page already says whose assistant this is, and a second brand bar
    inside a 380px iframe is just lost height) and the layout fills the frame
    instead of centring a column in it. What does NOT go is the disclosure —
    see the module docstring; the embedded case is the one Article 50 cares
    most about, since the visitor never left the client's website.

    `capture_leads=False` omits the hand-off form's markup entirely rather than
    hiding it. A share can be pointed at an internal audience where collecting
    an address is the wrong thing to do, and "not in the DOM" is the only
    version of off that a visitor cannot undo from the console.
    """
    greeting = greeting or ("Ask me anything about the material this link "
                            "gives you access to.")
    brand = brand or "CodeForge"
    body = (_PAGE
            .replace("__HEADER__", "" if embed else _HEADER)
            .replace("__LEAD__", _LEAD if capture_leads else "")
            .replace("__EMBED_CSS__", _EMBED_CSS if embed else "")
            .replace("__BRAND__", html.escape(brand))
            .replace("__LABEL__", html.escape(label))
            .replace("__GREETING__", html.escape(greeting))
            .replace("__LEAD_INTRO__", html.escape(LEAD_INTRO))
            .replace("__DISCLOSURE__", html.escape(DISCLOSURE))
            .replace("__ACCENT__", html.escape(accent or "#4f46e5"))
            .replace("__TOKEN__", html.escape(token)))
    title = f"{label} · {brand}" if label else brand
    return _DOC.replace("__TITLE__", html.escape(title)).replace("__BODY__", body)


def embed_snippet(base_url: str, token: str) -> str:
    """The one line a client pastes into their site.

    `async` because nothing on their page depends on it and a share widget has
    no business blocking someone else's render.
    """
    return f'<script src="{base_url.rstrip("/")}/embed/{token}.js" async></script>'


def embed_script(token: str, brand: str = "", accent: str = "") -> str:
    """Loader script for `/embed/{token}.js`.

    Values are interpolated with `json.dumps`, not HTML escaping: this is a
    JavaScript document, so the only injection that matters is breaking out of
    a string literal, and that is exactly what JSON quoting prevents. There is
    no `</script>` hazard because the script is never inlined into markup.
    """
    return (_EMBED_JS
            .replace("__TOKEN__", json.dumps(token))
            .replace("__LAUNCHER__", json.dumps(brand or "Ask a question"))
            .replace("__ACCENT__", json.dumps(accent or "#4f46e5")))


def embed_script_inert() -> str:
    """What `/embed/{token}.js` serves for a token that is unknown, revoked or
    expired.

    A valid JavaScript program that does nothing. The alternatives are all
    worse in someone else's page: a 404 puts a console error on a client's site
    every load, and an error message in the DOM tells their visitors that their
    vendor's link expired. A revoked link should simply stop appearing.
    """
    return "/* This link is not active. */\n"
