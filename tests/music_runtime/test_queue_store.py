import pytest

from music_cognition.runtime.queue_store import JobQueue, LeaseLost


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def q(tmp_path, clock):
    return JobQueue(str(tmp_path / "q.sqlite3"), lease_seconds=60, max_attempts=2, clock=clock)


def test_enqueue_and_claim_by_priority_then_fifo(q, clock):
    a, _ = q.enqueue("features")
    clock.t += 1
    b, _ = q.enqueue("features", priority=5)
    clock.t += 1
    c, _ = q.enqueue("features")
    order = [q.claim("w1").id for _ in range(3)]
    assert order == [b.id, a.id, c.id]
    assert q.claim("w1") is None


def test_claim_filters_kinds(q):
    q.enqueue("native_analysis")
    f, _ = q.enqueue("features")
    assert q.claim("w", ["features"]).id == f.id
    assert q.claim("w", ["features"]) is None
    assert q.claim("w", ["*"]).kind == "native_analysis"


def test_dedupe_returns_existing_until_failed(q):
    j1, c1 = q.enqueue("features", dedupe_key="k")
    j2, c2 = q.enqueue("features", dedupe_key="k")
    assert c1 and not c2 and j1.id == j2.id
    q.claim("w")
    q.fail(j1.id, "w", "boom", retryable=False)
    j3, c3 = q.enqueue("features", dedupe_key="k")
    assert c3 and j3.id != j1.id


def test_heartbeat_extends_lease_and_records_progress(q, clock):
    j, _ = q.enqueue("x")
    q.claim("w")
    clock.t += 50
    hb = q.heartbeat(j.id, "w", progress=0.4, note="decoding")
    assert hb.progress == 0.4 and hb.progress_note == "decoding"
    assert hb.lease_expires_at == clock.t + 60
    with pytest.raises(LeaseLost):
        q.heartbeat(j.id, "other-worker")


def test_expired_lease_requeues_then_fails_after_max_attempts(q, clock):
    j, _ = q.enqueue("x")
    q.claim("w1")
    clock.t += 61
    again = q.claim("w2")  # claim 先回收过期租约
    assert again.id == j.id and again.attempts == 2 and again.lease_owner == "w2"
    with pytest.raises(LeaseLost):
        q.complete(j.id, "w1", {})  # 原 worker 迟到的结果被拒
    clock.t += 61
    assert q.requeue_expired() == 1
    assert q.get(j.id).status == "failed"


def test_retryable_fail_requeues_until_exhausted(q):
    j, _ = q.enqueue("x")
    q.claim("w")
    assert q.fail(j.id, "w", "transient").status == "queued"
    q.claim("w")
    assert q.fail(j.id, "w", "transient again").status == "failed"


def test_complete_and_purge(q, clock):
    j, _ = q.enqueue("x", input_path="/spool/a")
    q.claim("w")
    done = q.complete(j.id, "w", {"detected": {"bpm": 120}})
    assert done.status == "succeeded" and done.result["detected"]["bpm"] == 120
    assert q.purge_finished(3600) == []
    clock.t += 3601
    purged = q.purge_finished(3600)
    assert [p.id for p in purged] == [j.id]
    assert q.referenced_inputs() == set()


def test_cancel_running_job_blocks_worker(q):
    j, _ = q.enqueue("x")
    q.claim("w")
    assert q.cancel(j.id).status == "cancelled"
    with pytest.raises(LeaseLost):
        q.complete(j.id, "w", {})


def test_state_survives_reopen(tmp_path):
    path = str(tmp_path / "q.sqlite3")
    j, _ = JobQueue(path).enqueue("x", {"song": "测试"})
    again = JobQueue(path).get(j.id)
    assert again.payload == {"song": "测试"} and again.status == "queued"
