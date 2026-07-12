"""Recurring flow runs — run a workflow on a schedule with no one at the keyboard.

A schedule is a small document on the `flows` purpose (collection `schedules`)
referencing a flow: {flow_id, spec, inputs, enabled, next_run_at, last_run_at,
last_run_id, last_error}. Multiple schedules per flow are allowed (e.g. a
daily smoke review and a weekly deep one with different inputs).

The spec is deliberately tiny — no cron dependency:

    {"every": "hour"}                                — top of every hour
    {"every": "day", "at": "09:00"}                  — daily at 09:00
    {"every": "week", "weekday": 0, "at": "09:00"}   — Mondays 09:00 (0=Monday)
    {"every_minutes": 30}                            — fixed interval

Missed runs while the server was down are coalesced: one catch-up run fires on
the next tick, then the schedule realigns forward from now.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import datetime, timedelta

log = logging.getLogger("codeforge.flows.scheduler")

SCHEDULES = "schedules"

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday")


def _parse_at(spec: dict) -> tuple[int, int]:
    at = str(spec.get("at") or "09:00")
    try:
        hh, mm = at.split(":")
        hour, minute = int(hh), int(mm)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError
    except ValueError:
        raise ValueError(f"invalid time {at!r}; expected HH:MM") from None
    return hour, minute


def next_run(spec: dict, after: datetime | None = None) -> datetime:
    """The first datetime strictly after `after` matching the spec.
    Raises ValueError on an invalid spec (doubles as validation)."""
    now = after or datetime.now()
    if "every_minutes" in spec:
        minutes = int(spec["every_minutes"])
        if minutes < 1:
            raise ValueError("every_minutes must be >= 1")
        return now + timedelta(minutes=minutes)

    every = str(spec.get("every") or "")
    if every == "hour":
        return (now + timedelta(hours=1)).replace(minute=0, second=0,
                                                  microsecond=0)
    if every == "day":
        hour, minute = _parse_at(spec)
        candidate = now.replace(hour=hour, minute=minute, second=0,
                                microsecond=0)
        return candidate if candidate > now else candidate + timedelta(days=1)
    if every == "week":
        weekday = spec.get("weekday", 0)
        if isinstance(weekday, str):
            try:
                weekday = _WEEKDAYS.index(weekday.strip().lower())
            except ValueError:
                raise ValueError(f"unknown weekday {spec['weekday']!r}") from None
        weekday = int(weekday)
        if not 0 <= weekday <= 6:
            raise ValueError("weekday must be 0 (Monday) … 6 (Sunday)")
        hour, minute = _parse_at(spec)
        candidate = now.replace(hour=hour, minute=minute, second=0,
                                microsecond=0)
        days_ahead = (weekday - candidate.weekday()) % 7
        candidate += timedelta(days=days_ahead)
        return candidate if candidate > now else candidate + timedelta(days=7)
    raise ValueError(
        "spec needs either every_minutes or every: hour | day | week")


def describe(spec: dict) -> str:
    """Human summary used by the UI list ('weekly on Monday at 09:00')."""
    if "every_minutes" in spec:
        return f"every {int(spec['every_minutes'])} min"
    every = spec.get("every")
    if every == "hour":
        return "hourly"
    if every == "day":
        return f"daily at {spec.get('at', '09:00')}"
    if every == "week":
        wd = spec.get("weekday", 0)
        if isinstance(wd, int) or str(wd).isdigit():
            wd = _WEEKDAYS[int(wd) % 7]
        return f"weekly on {str(wd).capitalize()} at {spec.get('at', '09:00')}"
    return "invalid schedule"


class FlowScheduler:
    """CRUD for schedules + the daemon tick that fires due runs."""

    def __init__(self, store, flows, runner, bus):
        self.store = store
        self.flows = flows
        self.runner = runner
        self.bus = bus
        self._started = False

    # ---------------- CRUD ------------------------------------------------
    def create(self, flow_id: str, spec: dict, inputs: dict | None = None,
               enabled: bool = True, deliver: bool = False) -> dict:
        self.flows.get(flow_id)                      # KeyError for the API's 404
        due = next_run(spec)                         # ValueError -> 422
        schedule_id = uuid.uuid4().hex[:12]
        doc = {"flow_id": flow_id, "spec": spec, "inputs": inputs or {},
               "enabled": enabled, "deliver": deliver,
               "next_run_at": due.timestamp(),
               "last_run_at": None, "last_run_id": "", "last_error": ""}
        self.store.put(SCHEDULES, schedule_id, doc)
        return self.get(schedule_id)

    def get(self, schedule_id: str) -> dict:
        doc = self.store.get(SCHEDULES, schedule_id)
        if not doc:
            raise KeyError(f"schedule {schedule_id} not found")
        return {**doc, "describe": describe(doc.get("spec", {}))}

    def list(self, flow_id: str | None = None) -> list[dict]:
        filters = {"flow_id": flow_id} if flow_id else None
        rows = self.store.find(SCHEDULES, filters=filters, limit=200)
        return [{**r, "describe": describe(r.get("spec", {}))} for r in rows]

    def update(self, schedule_id: str, spec: dict | None = None,
               inputs: dict | None = None, enabled: bool | None = None,
               deliver: bool | None = None) -> dict:
        doc = self.store.get(SCHEDULES, schedule_id)
        if not doc:
            raise KeyError(f"schedule {schedule_id} not found")
        if deliver is not None:
            doc["deliver"] = bool(deliver)
        if spec is not None:
            doc["spec"] = spec
            doc["next_run_at"] = next_run(spec).timestamp()
        if inputs is not None:
            doc["inputs"] = inputs
        if enabled is not None:
            doc["enabled"] = bool(enabled)
            if enabled and doc.get("next_run_at") is None:
                doc["next_run_at"] = next_run(doc["spec"]).timestamp()
        self.store.put(SCHEDULES, schedule_id, doc)
        return self.get(schedule_id)

    def delete(self, schedule_id: str) -> None:
        self.store.delete(SCHEDULES, schedule_id)

    # ---------------- ticking ---------------------------------------------
    def tick(self, now: float | None = None) -> list[str]:
        """Fire every due schedule once; returns started run ids (tests call
        this directly — the thread is just tick-on-an-interval)."""
        now = now or time.time()
        started: list[str] = []
        for sched in self.store.find(SCHEDULES, limit=200):
            if not sched.get("enabled") or not sched.get("next_run_at"):
                continue
            if sched["next_run_at"] > now:
                continue
            sid = sched["id"]
            # realign forward from now first, so a run that itself takes
            # longer than the interval never queues a backlog
            sched["next_run_at"] = next_run(
                sched["spec"], datetime.fromtimestamp(now)).timestamp()
            sched["last_run_at"] = now
            try:
                run = self.runner.start(
                    sched["flow_id"], dict(sched.get("inputs") or {}),
                    meta={"schedule_id": sid,
                          "deliver": bool(sched.get("deliver"))})
                sched["last_run_id"] = run["id"]
                sched["last_error"] = ""
                started.append(run["id"])
                self.bus.publish("flow.scheduled_run", schedule_id=sid,
                                 flow_id=sched["flow_id"], run_id=run["id"])
                log.info("schedule %s started run %s of flow %s",
                         sid, run["id"], sched["flow_id"])
            except KeyError:
                # flow was deleted from under the schedule — disable, keep the
                # record so the UI can show why it stopped
                sched["enabled"] = False
                sched["last_error"] = "flow no longer exists"
                log.warning("schedule %s disabled: flow %s is gone",
                            sid, sched["flow_id"])
            except Exception as exc:  # noqa: BLE001 — one bad schedule must not stop the rest
                sched["last_error"] = str(exc)[:500]
                log.exception("schedule %s failed to start flow %s",
                              sid, sched["flow_id"])
            self.store.put(SCHEDULES, sid, sched)
        return started

    def start(self, interval_seconds: int = 30) -> None:
        if self._started:
            return
        self._started = True

        def loop() -> None:
            while True:
                time.sleep(interval_seconds)
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    log.exception("scheduler tick failed")

        threading.Thread(target=loop, daemon=True,
                         name="codeforge-flow-scheduler").start()
        log.info("flow scheduler ticking every %ss", interval_seconds)
