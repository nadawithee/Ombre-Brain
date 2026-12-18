import pytest

from music_cognition.telegram.jobs import (CANCELLED, DONE, FAILED, QUEUED, RUNNING, LeaseLost, QueueFull)


def add(store, **kw):
    base = dict(chat_id=1, file_id="f", file_unique_id=None)
    base.update(kw)
    return store.enqueue(**base)


def test_claim_complete_roundtrip(store):
    job = add(store)
    assert job["status"] == QUEUED and store.queue_position(job["id"]) == 1
    claimed = store.claim("w1")
    assert claimed["id"] == job["id"] and claimed["status"] == RUNNING and claimed["attempts"] == 1
    assert store.claim("w2") is None
    store.heartbeat(job["id"], "w1", progress=50, stage="features", detail="x")
    assert store.get(job["id"])["progress"] == 50
    store.complete(job["id"], "w1", {"detected": []})
    done = store.get(job["id"])
    assert done["status"] == DONE and done["result"] == {"detected": []}


def test_fifo_and_queue_position(store):
    a, b, c = add(store), add(store), add(store)
    assert [store.queue_position(j["id"]) for j in (a, b, c)] == [1, 2, 3]
    assert store.claim("w")["id"] == a["id"]
    assert store.queue_position(b["id"]) == 1 and store.queue_position(a["id"]) == 0


def test_expired_lease_is_requeued_then_failed(store, clock):
    job = add(store, max_attempts=2)
    store.claim("dead-worker")
    clock.advance(61)
    again = store.claim("w2")  # recovery puts it back and w2 takes it
    assert again["id"] == job["id"] and again["attempts"] == 2
    with pytest.raises(LeaseLost):
        store.heartbeat(job["id"], "dead-worker")
    clock.advance(61)
    assert store.claim("w3") is None
    j = store.get(job["id"])
    assert j["status"] == FAILED and "lease expired" in j["error"]


def test_retryable_failure_requeues_until_exhausted(store):
    job = add(store, max_attempts=2)
    store.claim("w")
    assert store.fail(job["id"], "w", "boom") == QUEUED
    store.claim("w")
    assert store.fail(job["id"], "w", "boom") == FAILED
    assert store.get(job["id"])["error"] == "boom"


def test_permanent_failure_and_retry_command(store):
    job = add(store)
    store.claim("w")
    assert store.fail(job["id"], "w", "bad file", retryable=False) == FAILED
    assert store.retry(job["id"], chat_id=1)
    j = store.get(job["id"])
    assert j["status"] == QUEUED and j["attempts"] == 0 and j["delivered"] == 0


def test_cancel_stops_worker_via_heartbeat(store):
    job = add(store)
    store.claim("w")
    assert store.cancel(job["id"], chat_id=1)
    assert store.get(job["id"])["status"] == CANCELLED
    with pytest.raises(LeaseLost):
        store.heartbeat(job["id"], "w", progress=10)
    with pytest.raises(LeaseLost):
        store.complete(job["id"], "w", {})
    assert not store.cancel(job["id"])


def test_cancel_respects_chat(store):
    job = add(store, chat_id=1)
    assert not store.cancel(job["id"], chat_id=2)


def test_queue_full_per_chat(store):
    for _ in range(2):
        add(store, chat_id=5, max_active_per_chat=2)
    with pytest.raises(QueueFull):
        add(store, chat_id=5, max_active_per_chat=2)
    add(store, chat_id=6, max_active_per_chat=2)  # other chats unaffected


def test_same_file_reuses_cached_result(store):
    first = add(store, file_unique_id="U")
    store.claim("w")
    store.complete(first["id"], "w", {"summary": "s"})
    second = add(store, file_unique_id="U")
    assert second["status"] == DONE and second["cached_from"] == first["id"]
    assert second["result"] == {"summary": "s"}
    assert store.claim("w") is None
    forced = add(store, file_unique_id="U", options={"force": True})
    assert forced["status"] == QUEUED
    other_range = add(store, file_unique_id="U", options={"start": 10.0, "end": 40.0})
    assert other_range["status"] == QUEUED


def test_pending_updates_and_mark_shown(store, clock):
    job = add(store)
    assert [j["id"] for j in store.pending_updates()] == [job["id"]]
    store.mark_shown(job["id"], at=store.get(job["id"])["updated_at"])
    assert store.pending_updates() == []
    clock.advance(1)
    store.claim("w")
    assert len(store.pending_updates()) == 1
    store.mark_shown(job["id"], delivered=True)
    clock.advance(1)
    store.cancel(job["id"])
    assert store.pending_updates() == []


def test_heartbeat_without_fields_does_not_bump_updated(store, clock):
    job = add(store)
    store.claim("w")
    before = store.get(job["id"])["updated_at"]
    clock.advance(5)
    store.heartbeat(job["id"], "w")
    j = store.get(job["id"])
    assert j["updated_at"] == before and j["lease_expires"] == clock() + 60


def test_purge_old_delivered(store, clock):
    job = add(store)
    store.claim("w")
    store.complete(job["id"], "w", {})
    store.mark_shown(job["id"], delivered=True)
    clock.advance(91 * 86400)
    assert store.purge(older_than_days=90) == 1
    assert store.get(job["id"]) is None
