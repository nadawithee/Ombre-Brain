import json

import pytest

from music_cognition.runtime.worker import GatewayClient, Worker, load_handler

AUDIO = b"fLaC" + b"\x01" * 4096


def make_worker(worker_cfg, worker_http, **overrides):
    for k, v in overrides.items():
        setattr(worker_cfg, k, v)
    client = GatewayClient(worker_cfg)
    client.http.close()
    worker_http.headers["X-Worker-Id"] = worker_cfg.worker_id
    client.http = worker_http
    return Worker(worker_cfg, client=client)


def submit(client, kind="features", data=AUDIO, payload=None):
    r = client.post("/v1/jobs", params={"kind": kind, "filename": "a.flac"}, content=data,
                    headers={"Content-Type": "application/octet-stream",
                             "X-Job-Payload": json.dumps(payload or {})})
    assert r.status_code == 201
    return r.json()["job"]["id"]


def test_load_handler_validation():
    assert callable(load_handler("music_cognition.runtime.handlers:probe"))
    with pytest.raises(ValueError):
        load_handler("no_colon")


@pytest.mark.parametrize("isolate", [True, False])
def test_end_to_end_success(client, worker_http, worker_cfg, isolate):
    job_id = submit(client)
    w = make_worker(worker_cfg, worker_http, isolate=isolate,
                    handler="tests.music_runtime.fixture_handlers:read_input")
    w.run()
    job = client.get(f"/v1/jobs/{job_id}").json()["job"]
    assert job["status"] == "succeeded", job
    assert job["result"]["detected"] == {"bytes": len(AUDIO), "head": "fLaC"}


def test_probe_handler_without_ffmpeg_still_works(client, worker_http, worker_cfg, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    job_id = submit(client)
    make_worker(worker_cfg, worker_http, isolate=False).run()
    job = client.get(f"/v1/jobs/{job_id}").json()["job"]
    assert job["result"]["detected"]["bytes"] == len(AUDIO)
    assert set(job["result"]) >= {"detected", "inferred", "opinion"}


def test_oom_like_crash_is_retryable(client, worker_http, worker_cfg):
    job_id = submit(client)
    w = make_worker(worker_cfg, worker_http, handler="tests.music_runtime.fixture_handlers:crash")
    assert w.process(w.client.claim()) == "retry"
    job = client.get(f"/v1/jobs/{job_id}").json()["job"]
    assert job["status"] == "queued" and "OOM" in job["error"]


def test_permanent_error_fails_job(client, worker_http, worker_cfg):
    cid = client.post("/v1/jobs", json={"kind": "x", "payload": {"seconds": 0.1, "fail": "permanent"}}).json()["job"]["id"]
    w = make_worker(worker_cfg, worker_http, handler="music_cognition.runtime.handlers:sleep_for_test")
    assert w.process(w.client.claim()) == "fail"
    assert client.get(f"/v1/jobs/{cid}").json()["job"]["status"] == "failed"


def test_bad_return_type_is_reported(client, worker_http, worker_cfg):
    cid = client.post("/v1/jobs", json={"kind": "x"}).json()["job"]["id"]
    w = make_worker(worker_cfg, worker_http, handler="tests.music_runtime.fixture_handlers:not_a_dict")
    assert w.process(w.client.claim()) == "retry"
    assert "must" in client.get(f"/v1/jobs/{cid}").json()["job"]["error"] or \
        "dict" in client.get(f"/v1/jobs/{cid}").json()["job"]["error"]


def test_timeout_kills_isolated_job(client, worker_http, worker_cfg):
    cid = client.post("/v1/jobs", json={"kind": "x", "payload": {"seconds": 20}}).json()["job"]["id"]
    w = make_worker(worker_cfg, worker_http, job_timeout_s=1,
                    handler="music_cognition.runtime.handlers:sleep_for_test")
    assert w.process(w.client.claim()) == "retry"
    assert "timeout" in client.get(f"/v1/jobs/{cid}").json()["job"]["error"]


def test_progress_is_forwarded_and_lost_lease_aborts(client, worker_http, worker_cfg):
    cid = client.post("/v1/jobs", json={"kind": "x", "payload": {"seconds": 3}}).json()["job"]["id"]
    w = make_worker(worker_cfg, worker_http, handler="music_cognition.runtime.handlers:sleep_for_test")
    job = w.client.claim()
    import threading
    seen = []

    def watcher():
        import time
        for _ in range(40):
            time.sleep(0.1)
            j = client.get(f"/v1/jobs/{cid}").json()["job"]
            seen.append(j["progress"])
            if j["progress"] > 0:
                client.post(f"/v1/jobs/{cid}/cancel")  # 用户取消 → worker 下次心跳 409
                return

    t = threading.Thread(target=watcher)
    t.start()
    outcome = w.process(job)
    t.join()
    assert any(p > 0 for p in seen)
    assert outcome == "lost"
    assert client.get(f"/v1/jobs/{cid}").json()["job"]["status"] == "cancelled"


def test_no_job_returns_immediately_in_once_mode(worker_http, worker_cfg):
    make_worker(worker_cfg, worker_http).run()  # 不应阻塞
