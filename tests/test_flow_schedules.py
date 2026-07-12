"""Scheduled flow runs: spec parsing/next-run math, the tick loop firing due
schedules exactly once and realigning, error handling for deleted flows, and
the /api/schedules CRUD surface."""

from __future__ import annotations

import time
from datetime import datetime

import pytest

from codeforge.flows.scheduler import describe, next_run


# ---------------- next_run math -------------------------------------------

def test_next_run_every_minutes_and_validation():
    base = datetime(2026, 7, 13, 10, 0)
    assert next_run({"every_minutes": 30}, base) == datetime(2026, 7, 13, 10, 30)
    with pytest.raises(ValueError, match=">= 1"):
        next_run({"every_minutes": 0}, base)


def test_next_run_hourly_daily_weekly():
    base = datetime(2026, 7, 13, 10, 17)          # a Monday
    assert next_run({"every": "hour"}, base) == datetime(2026, 7, 13, 11, 0)
    # daily: today if the time is still ahead, tomorrow otherwise
    assert next_run({"every": "day", "at": "11:00"}, base) == \
        datetime(2026, 7, 13, 11, 0)
    assert next_run({"every": "day", "at": "09:00"}, base) == \
        datetime(2026, 7, 14, 9, 0)
    # weekly: same-day future time stays this week; past time rolls a week
    assert next_run({"every": "week", "weekday": 0, "at": "11:00"}, base) == \
        datetime(2026, 7, 13, 11, 0)
    assert next_run({"every": "week", "weekday": 0, "at": "09:00"}, base) == \
        datetime(2026, 7, 20, 9, 0)
    assert next_run({"every": "week", "weekday": "friday", "at": "09:00"},
                    base) == datetime(2026, 7, 17, 9, 0)


def test_next_run_rejects_bad_specs():
    for spec in ({}, {"every": "fortnight"}, {"every": "day", "at": "25:00"},
                 {"every": "week", "weekday": 9}):
        with pytest.raises(ValueError):
            next_run(spec)


def test_describe_summaries():
    assert describe({"every": "hour"}) == "hourly"
    assert describe({"every": "day", "at": "08:30"}) == "daily at 08:30"
    assert describe({"every": "week", "weekday": 0, "at": "09:00"}) == \
        "weekly on Monday at 09:00"
    assert describe({"every_minutes": 15}) == "every 15 min"


# ---------------- tick loop -------------------------------------------------

def _tiny_flow(container, name="sched target"):
    return container.flows.create(name, [
        {"id": "s", "type": "start", "label": "s", "x": 0, "y": 0, "config": {}},
        {"id": "e", "type": "end", "label": "e", "x": 0, "y": 0,
         "config": {"output": "{{start.goal}}"}},
    ], [{"source": "s", "target": "e", "when": ""}])


def test_tick_fires_due_schedule_once_and_realigns(container, wait_until):
    flow = _tiny_flow(container)
    sched = container.flow_schedules.create(
        flow["id"], {"every_minutes": 60}, inputs={"goal": "weekly review"})
    assert sched["describe"] == "every 60 min"
    assert sched["next_run_at"] > time.time()

    # not due yet → nothing fires
    assert container.flow_schedules.tick() == []

    # force due, tick → exactly one run starts, schedule realigns forward
    container.flow_schedules.update(sched["id"], spec={"every_minutes": 60})
    doc = container.storage.store("flows").get("schedules", sched["id"])
    doc["next_run_at"] = time.time() - 5
    container.storage.store("flows").put("schedules", sched["id"], doc)

    started = container.flow_schedules.tick()
    assert len(started) == 1
    assert container.flow_schedules.tick() == []      # realigned, not due again

    after = container.flow_schedules.get(sched["id"])
    assert after["last_run_id"] == started[0]
    assert after["next_run_at"] > time.time() + 3000  # ~60 min out
    run = wait_until(
        lambda: (r := container.flow_runs.get(started[0]))["status"] == "completed" and r)
    assert run["inputs"] == {"goal": "weekly review"}


def test_tick_disables_schedule_when_flow_deleted(container):
    flow = _tiny_flow(container, "doomed")
    sched = container.flow_schedules.create(flow["id"], {"every_minutes": 5})
    container.flows.delete(flow["id"])
    doc = container.storage.store("flows").get("schedules", sched["id"])
    doc["next_run_at"] = time.time() - 5
    container.storage.store("flows").put("schedules", sched["id"], doc)

    assert container.flow_schedules.tick() == []
    after = container.flow_schedules.get(sched["id"])
    assert after["enabled"] is False
    assert "no longer exists" in after["last_error"]


def test_disabled_schedules_never_fire(container):
    flow = _tiny_flow(container, "paused")
    sched = container.flow_schedules.create(
        flow["id"], {"every_minutes": 5}, enabled=False)
    doc = container.storage.store("flows").get("schedules", sched["id"])
    doc["next_run_at"] = time.time() - 5
    container.storage.store("flows").put("schedules", sched["id"], doc)
    assert container.flow_schedules.tick() == []


# ---------------- REST -------------------------------------------------------

def test_schedule_crud_over_rest(client, container):
    flow = _tiny_flow(container, "rest flow")
    r = client.post("/api/schedules", json={
        "flow_id": flow["id"], "spec": {"every": "week", "weekday": 0, "at": "09:00"},
        "inputs": {"goal": "monday review"}})
    assert r.status_code == 201
    sched = r.json()
    assert sched["describe"] == "weekly on Monday at 09:00"

    assert client.post("/api/schedules", json={
        "flow_id": "nope", "spec": {"every": "hour"}}).status_code == 404
    assert client.post("/api/schedules", json={
        "flow_id": flow["id"], "spec": {"every": "fortnight"}}).status_code == 422

    listed = client.get(f"/api/schedules?flow_id={flow['id']}").json()
    assert [s["id"] for s in listed] == [sched["id"]]

    r = client.put(f"/api/schedules/{sched['id']}", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False

    assert client.delete(f"/api/schedules/{sched['id']}").status_code == 200
    assert client.get(f"/api/schedules?flow_id={flow['id']}").json() == []
