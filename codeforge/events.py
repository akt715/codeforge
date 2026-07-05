"""In-process event bus.

Decouples the pipeline/orchestrator from the API layer: producers publish,
the API layer (SSE/polling) and notifiers subscribe. Swappable for a real
broker (Redis, NATS) behind the same publish/subscribe surface.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Any, Callable

Handler = Callable[[dict[str, Any]], None]


class EventBus:
    def __init__(self, history: int = 500):
        self._subs: dict[str, list[Handler]] = {}
        self._history: deque[dict[str, Any]] = deque(maxlen=history)
        self._lock = threading.Lock()

    def publish(self, topic: str, **data: Any) -> dict[str, Any]:
        event = {"id": uuid.uuid4().hex[:12], "topic": topic, "ts": time.time(), **data}
        with self._lock:
            self._history.append(event)
            handlers = list(self._subs.get(topic, [])) + list(self._subs.get("*", []))
        for handler in handlers:
            try:
                handler(event)
            except Exception:  # noqa: BLE001 — a bad subscriber must not break producers
                pass
        return event

    def subscribe(self, topic: str, handler: Handler) -> Callable[[], None]:
        with self._lock:
            self._subs.setdefault(topic, []).append(handler)

        def unsubscribe() -> None:
            with self._lock:
                if handler in self._subs.get(topic, []):
                    self._subs[topic].remove(handler)

        return unsubscribe

    def recent(self, topic_prefix: str = "", limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = [e for e in self._history if e["topic"].startswith(topic_prefix)]
        return items[-limit:]
