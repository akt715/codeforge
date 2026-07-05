"""Structured logging, in-process metrics, and log ring-buffer for the UI."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
import uuid
from collections import deque
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("repo_id", "run_id", "workflow_id", "request_id"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


class RingBufferHandler(logging.Handler):
    """Keeps the last N log records in memory so the UI /logs endpoint can serve them."""

    def __init__(self, capacity: int = 2000):
        super().__init__()
        self.buffer: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "id": uuid.uuid4().hex[:12],
            "ts": time.time(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("repo_id", "run_id", "workflow_id", "request_id"):
            if hasattr(record, key):
                entry[key] = getattr(record, key)
        with self._lock:
            self.buffer.append(entry)

    def tail(self, limit: int = 200, level: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self.buffer)
        if level:
            items = [i for i in items if i["level"] == level.upper()]
        return items[-limit:]


LOG_BUFFER = RingBufferHandler()


def setup_logging(level: str = "INFO", json_logs: bool = False) -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    root.handlers = [h for h in root.handlers if not isinstance(h, (logging.StreamHandler, RingBufferHandler))]
    stream = logging.StreamHandler(sys.stderr)
    if json_logs:
        stream.setFormatter(JsonFormatter())
    else:
        stream.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root.addHandler(stream)
    root.addHandler(LOG_BUFFER)


class Metrics:
    """Minimal counter/gauge registry, exported as JSON and Prometheus text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, float] = {}
        self.gauges: dict[str, float] = {}

    def inc(self, name: str, value: float = 1.0) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0.0) + value

    def gauge(self, name: str, value: float) -> None:
        with self._lock:
            self.gauges[name] = value

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"counters": dict(self.counters), "gauges": dict(self.gauges)}

    def prometheus(self) -> str:
        snap = self.snapshot()
        lines = []
        for name, val in sorted(snap["counters"].items()):
            lines.append(f"# TYPE codeforge_{name} counter\ncodeforge_{name} {val}")
        for name, val in sorted(snap["gauges"].items()):
            lines.append(f"# TYPE codeforge_{name} gauge\ncodeforge_{name} {val}")
        return "\n".join(lines) + "\n"


METRICS = Metrics()
