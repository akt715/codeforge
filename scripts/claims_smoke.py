#!/usr/bin/env python3
"""End-to-end smoke test for the claims pipeline, without the UI or a server.

Builds a synthetic submission (a covering email plus a one-page PDF), runs the
pipeline synchronously, and prints the extraction, the validation issues, the
classification and the full audit trail — then demonstrates the module's
central invariant by attempting a commit before and after an approval.

    python scripts/claims_smoke.py
    python scripts/claims_smoke.py --policy POL-000789   # an expired policy

Runs entirely offline: mock LLM, local document reader, in-memory systems of
record seeded from data/claims_seed.json, and a throwaway SQLite file.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codeforge.claims.pipeline import ApprovalRequired          # noqa: E402
from codeforge.claims.schemas import GateKind                   # noqa: E402
from codeforge.config import Settings                           # noqa: E402
from codeforge.container import Container                       # noqa: E402

EMAIL = """\
From: Jordan Reyes <jordan@example.com>
Subject: Auto claim - collision on the 101

Hello,

I need to report a collision claim. Insured: Jordan Reyes
Policy: {policy}
Date of loss: {incident_date}
My vehicle was rear-ended on the 101 near Palo Alto. The body shop quoted
${amount} for the repair. You can reach me on (415) 555-0142 or at
jordan@example.com.

Thanks,
Jordan
"""

ESTIMATE = """\
COLLISION REPAIR ESTIMATE

Body shop: Bayside Collision Center
Claimant: Jordan Reyes
Policy: {policy}
Date of loss: {incident_date}
Vehicle VIN: 1HGCM82633A004352

Parts and labor .......... ${amount}
Estimate total ........... ${amount}
"""


def minimal_pdf(text: str) -> bytes:
    """A genuine single-page PDF with a text layer, built by hand.

    Written out rather than pulled from a fixture so the script has no data
    dependency, and as a real PDF rather than a renamed .txt so the document
    layer takes its actual PDF path (pypdf, or the clearly-worded
    PDF_PARSER_UNAVAILABLE warning when pypdf is not installed) instead of the
    plain-text shortcut.
    """
    lines = "\n".join(f"({line[:88]}) Tj 0 -16 Td" for line in text.splitlines() if line.strip())
    stream = f"BT /F1 11 Tf 40 760 Td\n{lines}\nET".encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n"
            f"{xref_at}\n%%EOF\n").encode()
    return bytes(out)


def show(title: str, payload) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    if isinstance(payload, (dict, list)):
        print(json.dumps(payload, indent=2, default=str)[:6000])
    else:
        print(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="POL-000123")
    parser.add_argument("--incident-date", default="2026-05-14")
    parser.add_argument("--amount", default="8,400.00")
    args = parser.parse_args()

    filled = {"policy": args.policy, "incident_date": args.incident_date,
              "amount": args.amount}
    with tempfile.TemporaryDirectory(prefix="claims-smoke-") as tmp:
        container = Container(Settings(_env_file=None, data_dir=Path(tmp) / "data",
                                       llm_provider="mock", claims_retry_base_s=0.01,
                                       sync_interval_minutes=0))
        claims = container.claims

        detail = claims.create({
            "channel": "email",
            "subject": "Auto claim - collision on the 101",
            "sender": "jordan@example.com",
            "body": EMAIL.format(**filled),
            "documents": [
                {"filename": "repair-estimate.pdf", "media_type": "application/pdf",
                 "content": minimal_pdf(ESTIMATE.format(**filled))},
                {"filename": "message.eml", "media_type": "message/rfc822",
                 "content": EMAIL.format(**filled).encode()},
            ],
        }, sync=True)

        claim_id = detail["claim"]["id"]
        show("CLAIM", detail["claim"])
        show("DOCUMENTS", [{k: d[k] for k in ("filename", "doc_type", "page_count",
                                              "confidence", "engine", "warnings")}
                           for d in detail["documents"]])
        extraction = detail["extraction"] or {}
        show("EXTRACTION (version %s, %s via %s)" % (
            extraction.get("version"), extraction.get("prompt_version"),
            extraction.get("model")),
            {path: {"value": f.get("value"), "confidence": f.get("confidence"),
                    "method": f.get("method")}
             for path, f in _flat(extraction.get("payload") or {}).items()})
        show("ISSUES", [{k: i[k] for k in ("code", "severity", "field", "source", "message")}
                        for i in detail["issues"]])
        show("CLASSIFICATION", detail["classification"])

        show("COMMIT WITHOUT APPROVAL", "")
        try:
            claims.commit(claim_id, actor="smoke")
            print("!! commit succeeded without an approval — THE INVARIANT IS BROKEN")
            return 1
        except ApprovalRequired as exc:
            print(f"refused, as it must be: {exc}")

        claims.approve(claim_id, gate=GateKind.RECORD_CREATION.value, actor="smoke-adjuster",
                       note="reviewed in the smoke script")
        committed = claims.commit(claim_id, actor="smoke-adjuster")
        show("COMMITTED", {"status": committed["status"],
                           "claim_number": committed.get("claim_number"),
                           "record": committed.get("record", {}).get("claim_number"),
                           "documents": committed.get("documents")})

        show("AUDIT TRAIL (oldest first)", [
            {"stage": r["stage"], "action": r["action"], "actor": r["actor"],
             "model": r["model"], "prompt_version": r["prompt_version"],
             "confidence": round(r["confidence"], 3), "ms": r["duration_ms"]}
            for r in reversed(claims.audit(claim_id))])
        show("STATS", claims.stats())
    return 0


def _flat(payload: dict, prefix: str = "") -> dict:
    """Walk the extraction payload down to its `Field` leaves."""
    out: dict = {}
    for key, value in (payload or {}).items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and "confidence" in value and "value" in value:
            if value.get("value") not in (None, "", []):
                out[path] = value
        elif isinstance(value, dict):
            out.update(_flat(value, path))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
