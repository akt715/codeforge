from codeforge.events import EventBus


def test_publish_returns_enriched_event():
    bus = EventBus()
    event = bus.publish("pipeline.started", repo_id="r1")
    assert event["topic"] == "pipeline.started"
    assert event["repo_id"] == "r1"
    assert event["id"] and event["ts"]


def test_subscribe_and_unsubscribe():
    bus = EventBus()
    seen: list[dict] = []
    unsubscribe = bus.subscribe("a.b", seen.append)

    bus.publish("a.b", n=1)
    assert len(seen) == 1

    unsubscribe()
    bus.publish("a.b", n=2)
    assert len(seen) == 1


def test_wildcard_subscriber_sees_everything():
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe("*", lambda e: seen.append(e["topic"]))
    bus.publish("x.one")
    bus.publish("y.two")
    assert seen == ["x.one", "y.two"]


def test_bad_subscriber_does_not_break_publish():
    bus = EventBus()
    healthy: list[dict] = []

    def broken(event):
        raise RuntimeError("boom")

    bus.subscribe("t", broken)
    bus.subscribe("t", healthy.append)
    bus.publish("t")
    assert len(healthy) == 1


def test_recent_filters_by_prefix_and_respects_history_cap():
    bus = EventBus(history=5)
    for i in range(8):
        bus.publish("keep.tick", i=i)
    bus.publish("drop.other")

    assert len(bus.recent()) == 5                     # deque cap
    kept = bus.recent(topic_prefix="keep.")
    assert all(e["topic"] == "keep.tick" for e in kept)
    assert bus.recent(topic_prefix="nope.") == []
