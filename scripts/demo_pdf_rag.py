"""End-to-end demo: PDFs in, grounded answers with citations out.

Run this in front of a customer. It takes a folder of PDFs, indexes them
through the real ingestion path — extract, chunk, embed, index — and then asks
questions and prints the answers together with the passage, the section, and a
verbatim quote that the server re-verified against the stored document.

What it is meant to show, in order:

1. **Nothing is faked.** The retrieval stack it prints is the configured one:
   the actual embedder, the actual vector backend, hybrid on or off, the actual
   reranker. Same code path as the product.
2. **Answers carry their evidence.** Every cited passage comes back with a quote
   located inside the stored text, so a viewer can open the PDF and check it.
   Quotes that could not be located are shown as UNVERIFIED rather than hidden.
3. **It declines to answer what the documents do not cover.** The last question
   is deliberately outside the PDFs. A knowledge assistant that answers it
   anyway is the one that will confidently invent a policy in front of a
   customer.

Usage:
    python scripts/demo_pdf_rag.py                       # sample PDFs, in-process
    python scripts/demo_pdf_rag.py --pdf-dir ~/their-pdfs
    python scripts/demo_pdf_rag.py --ask "What is the RTO?" --ask "..."
    python scripts/demo_pdf_rag.py --api http://localhost:8100   # drive a live server
    python scripts/demo_pdf_rag.py --report demo-report.md       # shareable transcript

`--api` runs the identical demo against a running CodeForge over HTTP, which is
what to use when the customer's question is "how would our app call this?".
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_PDF_DIR = ROOT / "data" / "demo" / "pdfs"

# One factual question per document, one that needs both, and one the PDFs do
# not answer. The mix is the point: a demo of only answerable questions says
# nothing about what happens on the questions a real user asks.
DEFAULT_QUESTIONS = [
    "How many days of annual leave do employees get, and how many can be carried over?",
    "What service credit applies if the Freight API is up 99.2% for a month, "
    "and how long do we have to claim it?",
    "I'm travelling internationally for a client meeting and want to expense "
    "dinner for four people. What are the limits?",
    "What is the recovery time objective for the Freight API?",
    "What is the company's policy on stock options and vesting?",
]

RULE = "─" * 78


def _c(code: str, text: str, plain: bool) -> str:
    return text if plain else f"\033[{code}m{text}\033[0m"


class Report:
    """Console output, optionally mirrored into a Markdown file to send on."""

    def __init__(self, path: Path | None, plain: bool):
        self.lines: list[str] = []
        self.path = path
        self.plain = plain

    def out(self, console: str = "", markdown: str | None = None) -> None:
        print(console)
        if self.path is not None:
            self.lines.append(console if markdown is None else markdown)

    def save(self) -> None:
        if self.path is not None:
            self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
            print(f"\nReport written to {self.path}")


# ---------------------------------------------------------------------------
# the two drivers: in-process and over HTTP
# ---------------------------------------------------------------------------
class LocalDriver:
    """Calls the services directly — no server needed, nothing to start."""

    name = "in-process"

    def __init__(self, scope: str):
        from codeforge.container import Container

        self.container = Container()
        self.scope = scope

    def describe(self) -> dict:
        return self.container.knowledge.describe_retrieval()

    def model(self) -> str:
        cfg = self.container.settings
        return f"{cfg.llm_provider} · {cfg.chat_model or cfg.llm_model or 'default'}"

    def ingest(self, files: list[Path]) -> dict:
        return self.container.knowledge.ingest_files(
            self.scope, [(f.name, f) for f in files], source_type="upload")

    def ask(self, question: str) -> dict:
        return self.container.answers.ask(question, scopes=[self.scope]).to_dict()

    def purge(self) -> int:
        removed = 0
        for entry in self.container.knowledge.list(self.scope, limit=1000):
            if entry.get("source", {}).get("type") == "upload":
                self.container.knowledge.delete(self.scope, entry["id"])
                removed += 1
        return removed


class ApiDriver:
    """Drives a running CodeForge over its public HTTP API.

    Deliberately uses the same endpoints a customer's own application would:
    POST /api/knowledge/upload to index, POST /api/knowledge/ask to answer.
    """

    def __init__(self, base_url: str, scope: str, token: str = ""):
        import httpx

        self.name = f"HTTP {base_url}"
        self.scope = scope
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=300,
                                   headers=headers)

    def _json(self, method: str, path: str, **kw) -> dict:
        resp = self.client.request(method, path, **kw)
        if resp.status_code >= 400:
            raise SystemExit(f"{method} {path} → {resp.status_code}: {resp.text[:400]}")
        return resp.json()

    def describe(self) -> dict:
        return self._json("GET", "/api/knowledge/retrieval")

    def model(self) -> str:
        resp = self.client.get("/api/settings")
        if resp.status_code >= 400:                 # settings may need an API key
            return self._json("GET", "/api/health").get("llm_provider", "?")
        cfg = resp.json()
        return f"{cfg.get('llm_provider', '?')} · " \
               f"{cfg.get('chat_model') or cfg.get('llm_model') or 'default'}"

    def ingest(self, files: list[Path]) -> dict:
        handles = [("files", (f.name, f.read_bytes(), "application/pdf")) for f in files]
        return self._json("POST", "/api/knowledge/upload",
                          data={"scope": self.scope}, files=handles)

    def ask(self, question: str) -> dict:
        return self._json("POST", "/api/knowledge/ask",
                          json={"query": question, "scopes": [self.scope]})

    def purge(self) -> int:
        entries = self.client.get(f"/api/knowledge/{self.scope}").json()
        removed = 0
        for entry in entries:
            if (entry.get("source") or {}).get("type") == "upload":
                self.client.delete(f"/api/knowledge/{self.scope}/{entry['id']}")
                removed += 1
        return removed


# ---------------------------------------------------------------------------
# demo steps
# ---------------------------------------------------------------------------
def show_stack(driver, report: Report) -> None:
    stack = driver.describe()
    chunking = stack.get("chunking", {})
    report.out(_c("1", "\nRetrieval stack in use", report.plain), "## Retrieval stack in use\n")
    rows = [
        ("driver", driver.name),
        # The answering model is the loudest variable in a demo: two runs on
        # different models produce visibly different citation discipline.
        ("answering model", driver.model()),
        ("embedder", f"{stack.get('embedder', '?')} ({stack.get('dim', '?')} dims)"),
        ("vector backend", stack.get("vector_backend", "?")),
        ("hybrid (dense + BM25)", "on" if stack.get("hybrid") else "off"),
        ("reranker", stack.get("reranker", "noop")),
        ("candidates per leg", stack.get("candidates", "?")),
        ("neighbour expansion", stack.get("neighbor_expansion", "?")),
        ("chunking", f"target {chunking.get('target')} tok, max {chunking.get('max')}, "
                     f"overlap {chunking.get('overlap')}, "
                     f"contextual prefix {'on' if chunking.get('contextualized') else 'off'}"),
    ]
    for label, value in rows:
        report.out(f"  {label:<24} {value}", f"- **{label}** — {value}")
    report.out("", "")


def ingest(driver, files: list[Path], report: Report) -> dict:
    report.out(_c("1", f"Indexing {len(files)} PDF(s)", report.plain),
               f"## Indexing {len(files)} PDF(s)\n")
    for f in files:
        report.out(f"  {f.name}  ({f.stat().st_size / 1024:.0f} KB)",
                   f"- `{f.name}` ({f.stat().st_size / 1024:.0f} KB)")
    started = time.time()
    result = driver.ingest(files)
    elapsed = time.time() - started

    report.out("", "")
    summary = (f"  indexed {result.get('added', 0)} document(s) into "
               f"{result.get('chunks', 0)} chunks in {elapsed:.1f}s "
               f"(updated {result.get('updated', 0)}, "
               f"unchanged {result.get('unchanged', 0)})")
    report.out(_c("32", summary, report.plain), f"\n**{summary.strip()}**\n")
    # Skips are named, never counted: a PDF that quietly failed to index is the
    # difference between "the assistant doesn't know that" and a bug nobody
    # sees until a customer asks.
    for skip in result.get("skipped", []):
        report.out(_c("33", f"  skipped {skip['name']}: {skip['reason']}", report.plain),
                   f"- skipped `{skip['name']}` — {skip['reason']}")
    if result.get("install_hint"):
        report.out(_c("33", f"  {result['install_hint']}", report.plain),
                   f"- {result['install_hint']}")
    return result


def ask(driver, question: str, report: Report, index: int) -> dict:
    report.out(RULE, "\n---\n")
    report.out(_c("1;36", f"Q{index}. {question}", report.plain), f"### Q{index}. {question}\n")
    started = time.time()
    result = driver.ask(question)
    elapsed = time.time() - started

    answered = result.get("answered")
    body = (result.get("answer") or "").strip()
    report.out("")
    if answered:
        report.out(_c("32", _wrap(body, "  "), report.plain), body)
    else:
        # The valuable negative result. Rendered as a distinct outcome, not an
        # error, because "not in these documents" is a correct answer.
        report.out(_c("33", _wrap(body, "  "), report.plain),
                   f"> **Declined to answer (nothing in the PDFs covers this).**\n>\n> {body}")

    cited = [s for s in result.get("sources", []) if s.get("cited")]
    if cited:
        report.out("\n  " + _c("1", "Sources", report.plain), "\n**Sources**\n")
    for source in cited:
        where = " › ".join(x for x in [source.get("title"), source.get("section")] if x)
        mark = "verified" if source.get("quote_verified") else "UNVERIFIED"
        colour = "32" if source.get("quote_verified") else "31"
        report.out(f"  [{source['n']}] {where}   "
                   + _c(colour, f"quote {mark}", report.plain)
                   + f"   score {source.get('score', 0):.3f}",
                   f"- **[{source['n']}]** {where} — quote **{mark}**, "
                   f"score {source.get('score', 0):.3f}")
        quote = (source.get("quote") or "").strip()
        if quote:
            report.out(_wrap(f'"{quote}"', "      "), f"  > {quote}")

    if result.get("citations_repaired"):
        report.out("  note: the model answered without citations; a second pass "
                   "attached them (prose unchanged, quotes verified as usual)",
                   "\n_The model answered without citations; a second pass attached "
                   "them — prose unchanged, quotes verified as usual._")
    for warning in result.get("warnings", []):
        report.out(_c("33", f"  ! {warning}", report.plain), f"- ⚠ {warning}")
    report.out(f"\n  {elapsed:.1f}s · {len(result.get('sources', []))} passages retrieved, "
               f"{len(cited)} cited", f"\n_{elapsed:.1f}s · "
               f"{len(result.get('sources', []))} passages retrieved, {len(cited)} cited_")
    return result


def _wrap(text: str, indent: str, width: int = 76) -> str:
    import textwrap

    return "\n".join(textwrap.fill(para, width=width, initial_indent=indent,
                                   subsequent_indent=indent)
                     for para in text.split("\n") if para.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", default=str(DEFAULT_PDF_DIR),
                        help="folder of PDFs to index (default: generated samples)")
    parser.add_argument("--scope", default="team", choices=["personal", "team", "org"])
    parser.add_argument("--ask", action="append", dest="questions", default=[],
                        help="question to ask (repeatable; replaces the defaults)")
    parser.add_argument("--api", default="", metavar="URL",
                        help="drive a running CodeForge over HTTP instead of in-process")
    parser.add_argument("--token", default="", help="API token, if the server requires one")
    parser.add_argument("--report", default="", metavar="FILE",
                        help="also write a Markdown transcript to share")
    parser.add_argument("--fresh", action="store_true",
                        help="delete previously uploaded documents in this scope first")
    parser.add_argument("--plain", action="store_true", help="no ANSI colour")
    args = parser.parse_args()

    pdf_dir = Path(args.pdf_dir).expanduser()
    if str(pdf_dir) == str(DEFAULT_PDF_DIR) and not list(pdf_dir.glob("*.pdf")):
        from scripts.sample_pdfs import write_samples

        write_samples(pdf_dir)
        print(f"Generated sample PDFs in {pdf_dir}")

    files = sorted(pdf_dir.glob("*.pdf"))
    if not files:
        print(f"No PDFs found in {pdf_dir}", file=sys.stderr)
        return 2

    report = Report(Path(args.report) if args.report else None, args.plain)
    report.out(_c("1", "\nCodeForge — PDF ingestion and grounded answers", report.plain),
               "# CodeForge — PDF ingestion and grounded answers\n")
    report.out(f"  {len(files)} PDF(s) from {pdf_dir}",
               f"_{len(files)} PDF(s) from `{pdf_dir}`, scope `{args.scope}`, "
               f"{time.strftime('%Y-%m-%d %H:%M')}_\n")

    driver = ApiDriver(args.api, args.scope, args.token) if args.api \
        else LocalDriver(args.scope)

    if args.fresh:
        print(f"  removed {driver.purge()} previously uploaded document(s)")

    show_stack(driver, report)
    ingest(driver, files, report)

    questions = args.questions or DEFAULT_QUESTIONS
    results = [ask(driver, q, report, i) for i, q in enumerate(questions, start=1)]

    answered = sum(1 for r in results if r.get("answered"))
    quotes = [s for r in results for s in r.get("sources", []) if s.get("cited")]
    verified = sum(1 for s in quotes if s.get("quote_verified"))
    report.out(RULE, "\n---\n")
    report.out(_c("1", "Summary", report.plain), "## Summary\n")
    report.out(f"  {answered}/{len(results)} questions answered from the PDFs "
               f"({len(results) - answered} declined as not covered)",
               f"- {answered}/{len(results)} questions answered from the PDFs "
               f"({len(results) - answered} declined as not covered)")
    report.out(f"  {verified}/{len(quotes)} citation quotes verified against the "
               f"stored document text",
               f"- {verified}/{len(quotes)} citation quotes verified against the "
               f"stored document text")
    report.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
