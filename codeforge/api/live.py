"""Live push of the event bus to the UI.

Before this existed the UI learned about everything by polling: the sidebar
badge hit `/api/attention` every 8 s from every open tab, the run monitor's
activity log fetched `/api/events?limit=300` every second, and a workflow's
detail view polled twice a second. On a real deployment `/api/events` was the
single most-requested route, and a gate still took up to 8 s to show up.

`GET /api/events/stream` inverts that: one long-lived NDJSON response per tab
carries every bus event the moment it is published, and the UI refreshes on
the events it cares about. Polling survives only as a slow safety net (and as
the fallback against an older server that lacks this route).

Framing matches the other NDJSON streams in the API:

* the first frame is `{"type": "hello", ...}` — sent immediately, so a client
  can tell "connected and quiet" from "still connecting";
* bus events follow verbatim (they carry `topic`, `id`, `ts`, ...);
* `{"type": "ping"}` every `heartbeat` seconds keeps proxies from reaping an
  idle socket;
* the stream ends with `{"type": "bye"}` after `max_seconds`, and the client
  reconnects. A bounded lifetime is what guarantees a subscription abandoned
  by a half-dead socket is eventually released.

It is an *async* generator on purpose. The other NDJSON routes are sync
generators, which Starlette drives from its worker threadpool one item at a
time; a stream that sits idle for minutes would pin a worker thread per open
tab (40 by default) and a dozen tabs would starve the API.
"""

from __future__ import annotations

import asyncio
import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

#: Per-connection buffer. A client that stops reading loses the *oldest*
#: events rather than stalling the publisher: producers are worker threads
#: running workflows, and they must never block on a slow browser.
QUEUE_SIZE = 1000


def _frame(payload: dict) -> str:
    return json.dumps(payload, default=str, separators=(",", ":")) + "\n"


def register_live_routes(app: FastAPI, c, dep) -> None:
    @app.get("/api/events/stream", dependencies=dep)
    async def events_stream(request: Request, topics: str = "", since: float = 0.0,
                            heartbeat: float = 15.0, max_seconds: float = 900.0,
                            limit: int = 0) -> StreamingResponse:
        """Push every event-bus event as it is published (NDJSON).

        `topics` is a comma-separated list of topic *prefixes* (`workflow.,flow.`);
        empty means everything. `since` (epoch seconds) replays buffered events
        newer than it first, so a reconnect does not drop what happened while the
        socket was down. `limit` ends the stream after that many events (tests).
        """
        prefixes = tuple(p.strip() for p in topics.split(",") if p.strip())
        heartbeat = min(max(heartbeat, 0.05), 60.0)
        max_seconds = min(max(max_seconds, 1.0), 3600.0)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_SIZE)

        def wanted(event: dict) -> bool:
            return not prefixes or str(event.get("topic", "")).startswith(prefixes)

        def enqueue(event: dict) -> None:            # runs on the event loop
            if queue.full():
                try:
                    queue.get_nowait()               # drop oldest, keep newest
                except asyncio.QueueEmpty:           # pragma: no cover
                    pass
            queue.put_nowait(event)

        def on_event(event: dict) -> None:           # runs on the publisher's thread
            if wanted(event):
                try:
                    loop.call_soon_threadsafe(enqueue, event)
                except RuntimeError:                 # loop closed during shutdown
                    pass

        unsubscribe = c.bus.subscribe("*", on_event)
        backlog = ([e for e in c.bus.recent(limit=500)
                    if e.get("ts", 0) > since and wanted(e)] if since else [])

        async def gen():
            sent = 0
            deadline = time.monotonic() + max_seconds
            try:
                yield _frame({"type": "hello", "ts": time.time(),
                              "topics": list(prefixes)})
                seen: set[str] = set()
                for event in backlog:
                    seen.add(event.get("id", ""))
                    yield _frame(event)
                    sent += 1
                    if limit and sent >= limit:
                        return
                while time.monotonic() < deadline:
                    if await request.is_disconnected():
                        return
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=heartbeat)
                    except asyncio.TimeoutError:
                        yield _frame({"type": "ping", "ts": time.time()})
                        continue
                    if event.get("id") in seen:      # replayed and live at once
                        continue
                    yield _frame(event)
                    sent += 1
                    if limit and sent >= limit:
                        return
                yield _frame({"type": "bye", "ts": time.time()})
            finally:
                unsubscribe()

        return StreamingResponse(gen(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})
