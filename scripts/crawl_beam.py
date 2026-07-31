"""Crawl the Apache Beam docs through the real stack, end to end.

The case that started all this: pasting https://beam.apache.org/documentation/
into the Knowledge page ingested exactly one page — the table of contents — and
retrieval found nothing useful. This drives the same path the UI now drives and
reports what actually landed.

Run: python scripts/crawl_beam.py [--pages 40] [--depth 2] [--scope personal]
"""

from __future__ import annotations

import argparse
import sys
import time

ROOT = "https://beam.apache.org/documentation/"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=ROOT)
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--scope", default="personal")
    ap.add_argument("--delay", type=float, default=0.3,
                    help="politeness delay between requests to the same host")
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()

    from codeforge.container import Container
    c = Container()
    try:
        started = c.crawls.crawl_url(
            args.url, kb_scope=args.scope, name="Apache Beam docs",
            config={"max_depth": args.depth, "max_pages": args.pages,
                    "request_delay_seconds": args.delay, "concurrency": 3})
        job_id, source_id = started["job"]["id"], started["source"]["id"]
        print(f"source {source_id} · job {job_id} · seeded {started['seeded']} URL(s)\n")

        deadline, last = time.time() + args.timeout, ""
        while time.time() < deadline:
            job = c.crawls.job(job_id)
            line = (f"  {job['state']:<10} {job['pages_done']:>4} pages · "
                    f"{job['chunks_written']:>5} chunks · queue={job['queue']}")
            if line != last:
                print(line)
                last = line
            if job["state"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(1.0)

        job = c.crawls.job(job_id)
        pages = c.crawls.pages(source_id, limit=args.pages + 10)
        print(f"\nfinal: {job['state']} · {len(pages)} page(s) · "
              f"{job['chunks_written']} chunk(s){' · ' + job['error'] if job['error'] else ''}")
        for p in pages[:25]:
            print(f"   [{p['depth']}] {p['title'] or '(untitled)'}  ←  {p['url']}")
        if len(pages) > 25:
            print(f"   … and {len(pages) - 25} more")

        # The point of the whole exercise: content that only exists on a page
        # the landing page merely links to must now be retrievable.
        for query in ("how does a runner execute a Beam pipeline",
                      "what is a PCollection windowing trigger",
                      "ParDo transform example"):
            hits = c.knowledge.search(query, scopes=[args.scope], k=3)
            top = hits[0]["title"] if hits else None
            print(f"\n? {query}\n  → {len(hits)} hit(s); top: {top!r}")
        return 0 if job["state"] == "completed" and len(pages) > 1 else 1
    finally:
        c.crawls.close()


if __name__ == "__main__":
    sys.exit(main())
