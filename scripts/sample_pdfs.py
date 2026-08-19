"""Realistic sample PDFs for the ingestion demo, written without a PDF library.

The demo needs documents that behave like the ones a customer will actually
upload: several pages, headings, tables of numbers, and specific facts that an
answer can be checked against. Generating them here rather than committing
binaries keeps the repo text-only and lets anyone regenerate or edit them, and
writing the PDF by hand rather than pulling in reportlab keeps `pip install
codeforge` unchanged for a file that exists only to be demo material.

The writer is deliberately small: base-14 Helvetica, WinAnsi, one content
stream per page. That is all a text-extraction demo needs, and it is exactly
what pypdf reads back out.

Run:
    python scripts/sample_pdfs.py [outdir]     # default: data/demo/pdfs
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

PAGE_W, PAGE_H = 612, 792          # US Letter, in points
MARGIN = 64
LEADING = 15.5
# Helvetica advance widths (per 1000 units) for the ASCII range, so wrapping is
# measured rather than guessed at "about 90 characters".
_WIDTHS = {
    " ": 278, "!": 278, '"': 355, "#": 556, "$": 556, "%": 889, "&": 667,
    "'": 191, "(": 333, ")": 333, "*": 389, "+": 584, ",": 278, "-": 333,
    ".": 278, "/": 278, ":": 278, ";": 278, "<": 584, "=": 584, ">": 584,
    "?": 556, "@": 1015, "[": 278, "\\": 278, "]": 278, "^": 469, "_": 556,
    "`": 333, "{": 334, "|": 260, "}": 334, "~": 584,
}
_DIGIT = 556
_LOWER = {"i": 222, "j": 222, "l": 222, "f": 278, "t": 278, "r": 333,
          "m": 833, "w": 722}
_UPPER = {"I": 278, "J": 500, "M": 833, "W": 944, "L": 556, "T": 611}


def _char_width(ch: str, bold: bool) -> int:
    if ch.isdigit():
        w = _DIGIT
    elif ch.islower():
        w = _LOWER.get(ch, 556 if ch in "acdeghknopqsuvxyzb" else 500)
    elif ch.isupper():
        w = _UPPER.get(ch, 722)
    else:
        w = _WIDTHS.get(ch, 500)
    return w + (28 if bold else 0)


def text_width(text: str, size: float, bold: bool = False) -> float:
    return sum(_char_width(c, bold) for c in text) * size / 1000.0


def wrap(text: str, size: float, max_width: float, bold: bool = False) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words, current = paragraph.split(), ""
        for word in words:
            trial = f"{current} {word}".strip()
            if current and text_width(trial, size, bold) > max_width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
    return lines


def _escape(text: str) -> str:
    out = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    # The base-14 fonts are declared WinAnsi; anything outside it would render as
    # a wrong glyph, and a demo about faithful extraction should not ship one.
    return out.encode("cp1252", errors="replace").decode("cp1252")


@dataclass
class Block:
    """One piece of document content. `style` picks size, weight, and spacing."""

    text: str
    style: str = "body"            # title | h1 | h2 | body | bullet | mono | note


@dataclass
class Document:
    filename: str
    title: str
    blocks: list[Block] = field(default_factory=list)


_STYLE = {                          # size, bold, space_before, space_after
    "title": (20, True, 0, 16),
    "h1": (14.5, True, 18, 8),
    "h2": (11.5, True, 12, 5),
    "body": (10.5, False, 0, 8),
    "bullet": (10.5, False, 0, 4),
    "mono": (9.5, False, 2, 8),
    "note": (9.5, False, 4, 8),
}


def _layout(doc: Document) -> list[list[tuple[float, float, float, bool, str]]]:
    """Blocks → pages of (x, y, size, bold, text) placements."""
    pages: list[list[tuple[float, float, float, bool, str]]] = []
    page: list[tuple[float, float, float, bool, str]] = []
    y = PAGE_H - MARGIN
    usable = PAGE_W - 2 * MARGIN

    for block in doc.blocks:
        size, bold, before, after = _STYLE[block.style]
        indent = 14 if block.style in ("bullet", "mono") else 0
        body = block.text
        prefix = ""
        if block.style == "bullet":
            prefix = "•  "
        lines = wrap(prefix + body, size, usable - indent, bold)
        y -= before
        # Keep a heading with at least two lines of what it introduces; a
        # heading alone at the foot of a page is the classic bad page break.
        needed = LEADING * (len(lines) if block.style.startswith("h") else 1)
        if y - needed < MARGIN:
            pages.append(page)
            page, y = [], PAGE_H - MARGIN
        for i, line in enumerate(lines):
            if y < MARGIN:
                pages.append(page)
                page, y = [], PAGE_H - MARGIN
            x = MARGIN + indent + (12 if (block.style == "bullet" and i) else 0)
            page.append((x, y, size, bold, line))
            y -= LEADING if size <= 11.5 else LEADING + (size - 11.5)
        y -= after
    pages.append(page)
    return [p for p in pages if p]


def build_pdf(doc: Document) -> bytes:
    """A complete, valid PDF for `doc`. Objects are written in order and the
    xref table is built from the byte offsets actually emitted."""
    pages = _layout(doc)
    n_pages = len(pages)
    # 1 catalog, 2 pages tree, 3 regular font, 4 bold font, then per page a page
    # object and its content stream.
    page_ids = [5 + 2 * i for i in range(n_pages)]
    content_ids = [6 + 2 * i for i in range(n_pages)]

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{pid} 0 R" for pid in page_ids).encode()
    objects[2] = (b"<< /Type /Pages /Count " + str(n_pages).encode()
                  + b" /Kids [" + kids + b"] >>")
    objects[3] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                  b"/Encoding /WinAnsiEncoding >>")
    objects[4] = (b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
                  b"/Encoding /WinAnsiEncoding >>")

    for i, placements in enumerate(pages):
        parts = [b"BT"]
        for x, y, size, bold, line in placements:
            font = b"/F2" if bold else b"/F1"
            parts.append(b"1 0 0 1 %.2f %.2f Tm" % (x, y))
            parts.append(font + b" %.2f Tf" % size)
            parts.append(b"(" + _escape(line).encode("cp1252") + b") Tj")
        parts.append(b"ET")
        stream = b"\n".join(parts)
        objects[content_ids[i]] = (b"<< /Length " + str(len(stream)).encode()
                                   + b" >>\nstream\n" + stream + b"\nendstream")
        objects[page_ids[i]] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
            + f"{PAGE_W} {PAGE_H}".encode() + b"] /Resources << /Font "
            b"<< /F1 3 0 R /F2 4 0 R >> >> /Contents "
            + str(content_ids[i]).encode() + b" 0 R >>")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for num in sorted(objects):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n".encode() + objects[num] + b"\nendobj\n"

    xref_at = len(out)
    count = max(objects) + 1
    out += f"xref\n0 {count}\n".encode()
    out += b"0000000000 65535 f \n"
    for num in range(1, count):
        out += f"{offsets.get(num, 0):010d} 00000 n \n".encode()
    out += (b"trailer\n<< /Size " + str(count).encode()
            + b" /Root 1 0 R /Info << /Title (" + _escape(doc.title).encode("cp1252")
            + b") >> >>\nstartxref\n" + str(xref_at).encode() + b"\n%%EOF\n")
    return bytes(out)


# ---------------------------------------------------------------------------
# demo content
#
# Fictional company, deliberately specific numbers. Every question the demo
# script asks has exactly one right answer that appears on one page, so a
# viewer can check the citation by opening the PDF and looking — which is the
# whole claim being demonstrated.
# ---------------------------------------------------------------------------
HANDBOOK = Document(
    filename="Northwind-Employee-Handbook-2026.pdf",
    title="Northwind Logistics — Employee Handbook 2026",
    blocks=[
        Block("Northwind Logistics", "title"),
        Block("Employee Handbook — Edition 2026.1, effective 1 April 2026", "note"),
        Block("This handbook describes the terms that apply to all permanent "
              "employees of Northwind Logistics Ltd. Where a local employment "
              "agreement conflicts with this handbook, the local agreement "
              "prevails. Questions go to People Operations at "
              "people@northwind.example.", "body"),

        Block("1. Working hours and location", "h1"),
        Block("The standard working week is 38 hours, worked between 07:00 and "
              "19:00 local time. Core hours, when everyone on a team is expected "
              "to be reachable, are 11:00 to 15:00.", "body"),
        Block("Remote work", "h2"),
        Block("Permanent employees may work remotely up to three days per week "
              "without prior approval. Working remotely for more than ten "
              "consecutive working days requires written approval from your "
              "manager and from People Operations, because it can change which "
              "tax jurisdiction applies.", "body"),
        Block("Employees who work remotely from outside their country of "
              "employment must notify People Operations at least fifteen working "
              "days in advance. Approval is capped at sixty calendar days in any "
              "rolling twelve-month period.", "body"),

        Block("2. Leave and time off", "h1"),
        Block("Annual leave is 26 working days per calendar year, accrued "
              "monthly at 2.17 days per completed month of service. Public "
              "holidays are additional and follow the calendar of the office to "
              "which the employee is assigned.", "body"),
        Block("Carry-over", "h2"),
        Block("Up to 5 unused annual leave days may be carried into the next "
              "calendar year. Carried days expire on 31 March. Days beyond the "
              "5-day cap are forfeited and are not paid out, except on "
              "termination, where all accrued and untaken leave is paid at the "
              "employee's final base rate.", "body"),
        Block("Sick leave", "h2"),
        Block("Employees receive 10 paid sick days per calendar year. A medical "
              "certificate is required from the fourth consecutive day of "
              "absence. Sick days do not carry over.", "body"),
        Block("Parental leave", "h2"),
        Block("The primary caregiver receives 18 weeks of leave at full pay. The "
              "secondary caregiver receives 6 weeks at full pay, which may be "
              "taken in up to three separate blocks within the first twelve "
              "months after birth or placement.", "body"),

        Block("3. Expenses", "h1"),
        Block("Expenses are reimbursed in the following month's payroll when "
              "submitted with a receipt within 30 days of the spend. Claims "
              "submitted after 60 days are not reimbursed.", "body"),
        Block("Per-diem allowances for business travel:", "body"),
        Block("Domestic travel: 55 EUR per day, meals included, no receipts "
              "required.", "bullet"),
        Block("International travel: 85 EUR per day, meals included, no receipts "
              "required.", "bullet"),
        Block("Accommodation: reimbursed at cost, up to 220 EUR per night. "
              "Anything above this cap needs written approval before booking.", "bullet"),
        Block("Client entertainment: up to 120 EUR per head, and it must be "
              "recorded in the CRM against the account within five working "
              "days.", "bullet"),
        Block("Equipment", "h2"),
        Block("Each employee has a hardware budget of 2,400 EUR over a rolling "
              "three-year period. Laptops are replaced on a 36-month cycle. "
              "Accessories under 150 EUR do not count against the budget and do "
              "not require approval.", "body"),

        Block("4. Performance and progression", "h1"),
        Block("Performance is reviewed twice per year, in March and September. "
              "Compensation changes take effect on 1 July, and are communicated "
              "no later than 15 June. Promotions may be made at either review "
              "point.", "body"),
        Block("An employee who disagrees with a review outcome may request a "
              "review by a second manager within ten working days of receiving "
              "it. The second reviewer must not be in the employee's reporting "
              "line.", "body"),

        Block("5. Information security", "h1"),
        Block("Customer data may only be accessed from a company-managed device "
              "with full-disk encryption enabled. Passwords are managed in the "
              "company password manager; sharing credentials by email or chat is "
              "a disciplinary matter.", "body"),
        Block("Suspected security incidents must be reported to "
              "security@northwind.example within one hour of discovery, at any "
              "hour. Reporting an incident in good faith never carries a "
              "penalty, even where the reporter caused it.", "body"),
    ],
)

SLA = Document(
    filename="Northwind-Platform-SLA-v4.pdf",
    title="Northwind Platform — Service Level Agreement v4.2",
    blocks=[
        Block("Northwind Platform", "title"),
        Block("Service Level Agreement, version 4.2 — in force from 1 January 2026",
              "note"),
        Block("This agreement covers the Northwind Freight API, the Northwind "
              "web console, and the reporting exports. It does not cover the "
              "sandbox environment, which is provided without any service "
              "commitment.", "body"),

        Block("1. Availability commitment", "h1"),
        Block("Northwind commits to a Monthly Uptime Percentage of 99.9% for the "
              "Freight API and 99.5% for the web console, measured per calendar "
              "month across all production regions.", "body"),
        Block("Monthly Uptime Percentage is calculated as the total number of "
              "minutes in the month, minus the minutes of Downtime, divided by "
              "the total number of minutes in the month. Downtime means any "
              "period in which more than 5% of requests to a covered endpoint "
              "return a 5xx error, measured in five-minute intervals.", "body"),
        Block("Excluded from Downtime", "h2"),
        Block("Scheduled maintenance announced at least 72 hours in advance, "
              "capped at 4 hours per calendar month.", "bullet"),
        Block("Failures caused by the customer's own configuration, integration "
              "code, or exceeding the published rate limits.", "bullet"),
        Block("Force majeure, and failures of public internet transit outside "
              "Northwind's network boundary.", "bullet"),

        Block("2. Service credits", "h1"),
        Block("If the Monthly Uptime Percentage falls below the commitment, the "
              "customer may claim a service credit against the following "
              "month's invoice, calculated on the monthly fee for the affected "
              "service:", "body"),
        Block("Below 99.9% and at or above 99.5%: 10% credit.", "bullet"),
        Block("Below 99.5% and at or above 99.0%: 25% credit.", "bullet"),
        Block("Below 99.0% and at or above 95.0%: 50% credit.", "bullet"),
        Block("Below 95.0%: 100% credit for that month.", "bullet"),
        Block("Credits are the customer's sole and exclusive remedy for any "
              "failure to meet the availability commitment. The total credits "
              "issued in any calendar month will not exceed 100% of that "
              "month's fee for the affected service.", "body"),
        Block("Claiming a credit", "h2"),
        Block("A claim must be submitted through the support console within 30 "
              "days of the end of the affected month, and must include the "
              "dates and times of each incident, the affected endpoints, and "
              "request logs showing the errors. Claims submitted after 30 days "
              "are not eligible.", "body"),

        Block("3. Support response times", "h1"),
        Block("Support is provided in English, 24 hours a day, seven days a "
              "week, for Severity 1 issues. Severity 2 and below are handled "
              "between 08:00 and 20:00 CET on business days.", "body"),
        Block("Severity 1 (production down, no workaround): first response "
              "within 30 minutes, updates every hour.", "bullet"),
        Block("Severity 2 (major function impaired, workaround exists): first "
              "response within 4 business hours, updates daily.", "bullet"),
        Block("Severity 3 (minor issue or question): first response within 1 "
              "business day.", "bullet"),
        Block("Severity 4 (feature request or documentation): first response "
              "within 3 business days, no resolution commitment.", "bullet"),
        Block("The customer sets the initial severity. Northwind may reclassify "
              "it, and must state the reason in writing when it does.", "body"),

        Block("4. Data retention and recovery", "h1"),
        Block("Shipment records are retained for 7 years. Application logs are "
              "retained for 90 days, and API access logs for 13 months.", "body"),
        Block("Backups are taken every 6 hours and replicated to a second "
              "region. The recovery point objective (RPO) is 6 hours and the "
              "recovery time objective (RTO) is 4 hours for the Freight API.", "body"),
        Block("On termination, the customer may export their data through the "
              "reporting API for 30 days. After 90 days, all customer data is "
              "deleted from primary storage, and after a further 35 days from "
              "backups.", "body"),

        Block("5. Rate limits", "h1"),
        Block("The Freight API is rate limited to 600 requests per minute per "
              "API key on the Standard plan, and 3,000 requests per minute on "
              "the Enterprise plan. Bursts of up to twice the limit are allowed "
              "for 30 seconds. Requests over the limit receive HTTP 429 with a "
              "Retry-After header, and do not count as Downtime.", "body"),
    ],
)

DOCUMENTS = [HANDBOOK, SLA]


def write_samples(outdir: str | Path) -> list[Path]:
    """Write every sample PDF into `outdir`; returns the paths."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for doc in DOCUMENTS:
        path = out / doc.filename
        path.write_bytes(build_pdf(doc))
        written.append(path)
    return written


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/demo/pdfs"
    for path in write_samples(target):
        print(f"{path}  ({path.stat().st_size / 1024:.0f} KB)")
