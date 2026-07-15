"""Client-facing run reports: one self-contained, branded HTML document per
flow run — what actually ran, what the agents found, who approved it, and
what it cost. No external assets, print-to-PDF friendly, safe to forward.

`build_trace()` is the single source of the per-node execution/cost rollup
(the /api/flow-runs/{id}/trace endpoint uses it too); `render_report()` turns
a run + trace into the HTML page served at /api/flow-runs/{id}/report and the
signed public /api/reports/{token} link that notifiers send out.
"""

from __future__ import annotations

import html
import json
import time
from collections import Counter
from datetime import datetime

# claim marker used in signed report tokens (ApprovalTokens.sign node_id slot)
REPORT_CLAIM = "__report__"

_STATUS_COLORS = {"completed": "#16a34a", "done": "#16a34a",
                  "failed": "#dc2626", "rejected": "#dc2626",
                  "cancelled": "#6b7280", "skipped": "#9ca3af",
                  "running": "#2563eb", "waiting": "#d97706",
                  "waiting_approval": "#d97706", "paused": "#d97706",
                  "pending": "#9ca3af"}

_SEVERITY_COLORS = {"high": "#dc2626", "medium": "#d97706", "low": "#6b7280"}


def build_trace(run: dict, usage) -> dict:
    """Execution trace: every node in run order with status, duration, and
    the LLM usage it incurred (calls/tokens/cost)."""
    run_id = run["id"]
    llm_by_node = usage.for_context_prefix(f"flow:{run_id}:")
    types = {n["id"]: n["type"] for n in run["nodes"]}
    labels = {n["id"]: n.get("label", "") for n in run["nodes"]}
    steps, totals = [], {"calls": 0, "prompt_tokens": 0,
                         "completion_tokens": 0, "cost": 0.0}
    for node_id in run["order"]:
        state = run["node_states"].get(node_id, {})
        llm = llm_by_node.get(f"flow:{run_id}:{node_id}")
        if llm:
            for k in totals:
                totals[k] = round(totals[k] + llm[k], 6)
        steps.append({"node_id": node_id, "type": types.get(node_id, ""),
                      "label": labels.get(node_id, ""),
                      "status": state.get("status", "pending"),
                      "duration_ms": state.get("duration_ms", 0),
                      "error": state.get("error", ""), "llm": llm})
    return {"run_id": run_id, "flow_name": run["flow_name"],
            "status": run["status"], "started_at": run["started_at"],
            "finished_at": run["finished_at"], "steps": steps,
            "llm_totals": totals,
            "note": "tokens estimated; llm usage is since last restart"}


def _e(value) -> str:
    return html.escape(str(value), quote=True)


def _ts(epoch) -> str:
    if not epoch:
        return "—"
    return datetime.fromtimestamp(epoch).strftime("%Y-%m-%d %H:%M:%S")


def _duration(run: dict) -> str:
    start, end = run.get("started_at"), run.get("finished_at")
    if not start:
        return "—"
    seconds = (end or time.time()) - start
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60)}s"


def _pill(status: str) -> str:
    color = _STATUS_COLORS.get(status, "#6b7280")
    return (f'<span style="background:{color}1a;color:{color};'
            f'border:1px solid {color}55;border-radius:999px;'
            f'padding:2px 12px;font-size:13px;font-weight:600">'
            f'{_e(status.replace("_", " "))}</span>')


def _findings_table(findings: list) -> str:
    rows = []
    has_location = any(isinstance(f, dict) and f.get("location")
                       for f in findings)
    for f in findings:
        if not isinstance(f, dict):
            continue
        sev = str(f.get("severity", "")).lower()
        color = _SEVERITY_COLORS.get(sev, "#6b7280")
        confidence = str(f.get("confidence", "")).lower()
        conf = (f'<div style="color:#9ca3af;font-size:11.5px">'
                f'{_e(confidence)} confidence</div>'
                if confidence and confidence != "high" else "")
        location = (f'<td><code style="font-size:12px">'
                    f'{_e(f.get("location", "") or "—")}</code></td>'
                    if has_location else "")
        issue = _e(f.get("issue", ""))
        if f.get("excerpt"):
            # pre-wrap so one long source line can't stretch the column, but
            # keep a readable code width — below it the whole table scrolls
            # in its wrapper rather than wrapping code every few characters
            issue += (f'<pre style="margin:8px 0 0;font-size:12px;'
                      f'white-space:pre-wrap;overflow-wrap:anywhere;'
                      f'min-width:30ch">'
                      f'{_e(f["excerpt"])}</pre>')
        rows.append(
            f'<tr><td style="color:{color};font-weight:600;white-space:nowrap">'
            f'{_e(sev or "info")}{conf}</td>'
            f'<td>{issue}</td>{location}'
            f'<td>{_e(f.get("recommendation", ""))}</td></tr>')
    if not rows:
        return ""
    loc_head = "<th>Location</th>" if has_location else ""
    return (f'<div style="overflow-x:auto">'
            f'<table><thead><tr><th>Severity</th><th>Finding</th>{loc_head}'
            '<th>Recommendation</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def _node_body(node_type: str, output: dict, status: str = "done") -> str:
    """The part of a node's output a client actually wants to read.

    `status` is the node's execution status so the report never presents a
    step that errored / was skipped / never ran as a clean result — an empty
    findings table must not read as "reviewed, all clear" when the review did
    not actually complete.
    """
    if not isinstance(output, dict):
        return f"<p>{_e(output)}</p>" if output else ""
    parts = []
    if node_type.startswith("agent.") or "verdict" in output:
        verdict = output.get("verdict")
        findings = output.get("findings") or []
        if verdict:
            parts.append(f'<p><strong>Verdict:</strong> {_e(verdict)}</p>')
        if output.get("summary"):
            parts.append(f"<p>{_e(output['summary'])}</p>")
        parts.append(_findings_table(findings))
        risks = [r for r in (output.get("risks") or []) if r]
        if risks:
            parts.append("<p><strong>Risks:</strong></p><ul>"
                         + "".join(f"<li>{_e(r)}</li>" for r in risks) + "</ul>")
        # Be explicit when there is nothing to show, and only claim a clean
        # review when the node actually completed. Otherwise say why there is
        # no result, so the reader doesn't misread silence as approval.
        if not verdict and not findings and not risks and not output.get("summary"):
            if status == "done":
                parts.append('<p class="muted">Reviewed — no issues found.</p>')
            elif status == "skipped":
                parts.append('<p class="muted">This step was skipped; it produced '
                             'no findings.</p>')
            else:
                parts.append('<p style="color:#dc2626">This review did not complete, '
                             'so no findings are available — do not read this as a pass.</p>')
        # methodology footer: what the agent actually examined. "Approve" from
        # an agent that read 4 files carries more weight than one that only saw
        # the prompt — say which it was.
        tools = [str(t) for t in (output.get("tools_used") or []) if t]
        model = str(output.get("model_used") or "")
        if status == "done" and (tools or model):
            if tools:
                counts = Counter(tools)
                examined = "Examined via " + ", ".join(
                    f"{n}× {t}" for t, n in counts.items())
            else:
                examined = "Assessed from the provided material only"
            if model:
                examined += f" · model {model}"
            parts.append(f'<p class="muted" style="font-size:12px">'
                         f'{_e(examined)}</p>')
    elif node_type == "approval":
        note = output.get("note", "")
        parts.append("<p>Approved by a human reviewer"
                     + (f" — “{_e(note)}”" if note else "") + ".</p>")
    elif node_type == "notify":
        parts.append(f'<p>Sent via {_e(", ".join(output.get("notifiers") or []) or "no notifier configured")}.</p>')
    elif node_type == "end":
        if output.get("output"):
            parts.append(f"<p>{_e(output['output'])}</p>")
    else:
        slim = {k: v for k, v in output.items()
                if isinstance(v, (str, int, float, bool)) and str(v)}
        if slim:
            pretty = _e(json.dumps(slim, indent=2)[:1500])
            parts.append(f"<pre>{pretty}</pre>")
    return "".join(p for p in parts if p)


def _rollup_banner(trace: dict, outputs: dict) -> str:
    """Headline summary across all agent nodes: blocking verdicts and a
    severity tally. Leads the report so a reader learns the bottom line without
    scanning every card — and only counts findings from steps that completed,
    so the tally can't overstate or understate what was actually reviewed."""
    sev = {"high": 0, "medium": 0, "low": 0}
    blockers = []
    for step in trace["steps"]:
        if not step["type"].startswith("agent.") or step["status"] != "done":
            continue
        out = outputs.get(step["node_id"], {})
        if not isinstance(out, dict):
            continue
        if str(out.get("verdict", "")).lower() in ("block", "blocked", "reject"):
            blockers.append(step["label"] or step["node_id"])
        for f in (out.get("findings") or []):
            if isinstance(f, dict):
                s = str(f.get("severity", "")).lower()
                if s in sev:
                    sev[s] += 1
    total = sum(sev.values())
    if not blockers and total == 0:
        return ""
    chips = []
    for name, color in (("high", "#dc2626"), ("medium", "#d97706"), ("low", "#6b7280")):
        if sev[name]:
            chips.append(f'<span style="color:{color};font-weight:600">{sev[name]} {name}</span>')
    sev_line = " · ".join(chips) if chips else "no severity-tagged findings"
    if blockers:
        headline = (f'⛔ {len(blockers)} blocking verdict'
                    f'{"s" if len(blockers) > 1 else ""} — '
                    + ", ".join(_e(b) for b in blockers))
        border = "#dc2626"
    else:
        headline = f"{total} finding{'s' if total != 1 else ''} to review"
        border = "#d97706" if sev["high"] or sev["medium"] else "#6b7280"
    return (f'<div style="border-left:4px solid {border};background:#fff;'
            f'padding:12px 16px;margin:20px 0;border-radius:6px">'
            f'<div style="font-weight:600;margin-bottom:2px">{headline}</div>'
            f'<div style="font-size:13px;color:#6b7280">{sev_line}</div></div>')


def render_report(run: dict, trace: dict, brand: str = "CodeForge",
                  accent: str = "#4F46E5") -> str:
    """Self-contained HTML report for a flow run."""
    totals = trace.get("llm_totals", {})
    outputs = run.get("context", {})
    done = sum(1 for s in trace["steps"] if s["status"] == "done")

    cards = []
    for step in trace["steps"]:
        node_id = step["node_id"]
        if step["type"] in ("start",):
            continue
        llm = step.get("llm") or {}
        meta_bits = []
        if step.get("duration_ms"):
            meta_bits.append(f"{step['duration_ms'] / 1000:.1f}s")
        if llm.get("calls"):
            meta_bits.append(f"{llm['calls']} LLM call(s) · ~${llm.get('cost', 0):.4f}")
        error = (f'<p style="color:#dc2626"><strong>Error:</strong> '
                 f'{_e(step["error"])}</p>' if step.get("error") else "")
        cards.append(f"""
      <section class="card">
        <div class="card-head">
          <h3>{_e(step['label'] or node_id)}</h3>
          <span class="meta">{_e(' · '.join(meta_bits))}</span>
          {_pill(step['status'])}
        </div>
        {error}
        {_node_body(step['type'], outputs.get(node_id, {}), step['status'])}
      </section>""")

    inputs = run.get("inputs") or {}
    inputs_html = ""
    if inputs:
        # inputs can carry a whole pasted goal/ticket — show the gist, the
        # cards below hold the real content
        vals = {k: (s[:200] + "…" if len(s := str(v)) > 200 else s)
                for k, v in inputs.items()}
        inputs_html = ("<p class='muted'>"
                       + " · ".join(f"<strong>{_e(k)}:</strong> {_e(v)}"
                                    for k, v in vals.items()) + "</p>")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(run['flow_name'])} — {_e(brand)} report</title>
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
         color: #111827; background: #f7f7fb; }}
  .wrap {{ max-width: 860px; margin: 0 auto; padding: 0 20px 48px; }}
  header {{ background: {accent}; color: #fff; padding: 26px 0 22px; }}
  header .wrap {{ padding-bottom: 0; }}
  .brand {{ font-size: 13px; letter-spacing: .08em; text-transform: uppercase;
           opacity: .8; margin-bottom: 6px; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  .sub {{ opacity: .85; font-size: 14px; }}
  .stats {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 20px 0; }}
  .stat {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          padding: 12px 18px; min-width: 130px; }}
  .stat b {{ display: block; font-size: 20px; }}
  .stat span {{ font-size: 12.5px; color: #6b7280; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px;
          padding: 16px 20px; margin: 12px 0; }}
  .card-head {{ display: flex; align-items: center; gap: 6px 12px;
               flex-wrap: wrap; }}
  .card-head h3 {{ margin: 0; font-size: 16px; flex: 1; min-width: 60%; }}
  .card-head .meta {{ color: #6b7280; font-size: 12.5px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #f0f0f4;
           vertical-align: top; }}
  td {{ overflow-wrap: anywhere; }}
  th {{ color: #6b7280; font-size: 12px; text-transform: uppercase;
       letter-spacing: .04em; white-space: nowrap; }}
  h1, h3, p {{ overflow-wrap: anywhere; }}
  code {{ word-break: break-all; }}
  pre {{ background: #f6f6f9; border-radius: 8px; padding: 12px; font-size: 12.5px;
        overflow-x: auto; }}
  .muted {{ color: #6b7280; font-size: 13.5px; }}
  footer {{ margin-top: 28px; color: #9ca3af; font-size: 12.5px; }}
  @media print {{ body {{ background: #fff; }} header {{ -webkit-print-color-adjust: exact; }}
                 .card {{ break-inside: avoid; }} }}
</style></head><body>
<header><div class="wrap">
  <div class="brand">{_e(brand)}</div>
  <h1>{_e(run['flow_name'])}</h1>
  <div class="sub">Run {_e(run['id'])} · v{_e(run.get('flow_version', 1))}
    · started {_e(_ts(run.get('started_at')))}</div>
</div></header>
<div class="wrap">
  <div class="stats">
    <div class="stat"><b>{_pill(run['status'])}</b><span>outcome</span></div>
    <div class="stat"><b>{done}/{len(trace['steps'])}</b><span>steps completed</span></div>
    <div class="stat"><b>{_e(_duration(run))}</b><span>duration</span></div>
    <div class="stat"><b>{totals.get('calls', 0)}</b><span>LLM calls</span></div>
    <div class="stat"><b>~${totals.get('cost', 0):.4f}</b><span>est. LLM cost</span></div>
  </div>
  {_rollup_banner(trace, outputs)}
  {inputs_html}
  {"".join(cards)}
  <footer>Generated by {_e(brand)} · {_e(_ts(time.time()))} · run {_e(run['id'])}
    · {_e(trace.get('note', ''))}</footer>
</div></body></html>"""
