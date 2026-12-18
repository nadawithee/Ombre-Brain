import json
import os
import time

import pytest

from music_cognition.runtime.config import GatewayConfig

AUDIO = b"RIFF" + b"\x00" * 2000


def upload(client, data=AUDIO, **params):
    params.setdefault("kind", "features")
    return client.post("/v1/jobs", params=params, content=data,
                       headers={"Content-Type": "application/octet-stream",
                                "X-Job-Payload": json.dumps({"source": "telegram"})})


def test_config_validation():
    with pytest.raises(ValueError):
        GatewayConfig(api_token="x" * 32, worker_token="x" * 32).validate()
    with pytest.raises(ValueError):
        GatewayConfig(api_token="short", worker_token="y" * 32).validate()


def test_healthz_is_public(app):
    from starlette.testclient import TestClient
    with TestClient(app) as anon:
        r = anon.get("/healthz")
        assert r.status_code == 200 and r.json()["ok"] is True
        assert anon.get("/v1/jobs").status_code == 401


def test_tokens_are_not_interchangeable(client, worker_http):
    assert worker_http.post("/v1/jobs", json={"kind": "x"}).status_code == 401
    assert client.post("/v1/worker/claim", json={"worker_id": "w"}).status_code == 401


def test_submit_json_job(client):
    r = client.post("/v1/jobs", json={"kind": "compare", "payload": {"a": 1}, "priority": 3})
    assert r.status_code == 201
    job = r.json()["job"]
    assert job["status"] == "queued" and job["payload"] == {"a": 1} and job["priority"] == 3
    assert "input_path" not in job  # 不泄露服务器路径
    assert client.get(f"/v1/jobs/{job['id']}").json()["job"]["id"] == job["id"]


def test_upload_is_content_addressed_and_deduped(client, gw_cfg):
    r1 = upload(client, filename="歌曲.mp3")
    r2 = upload(client, filename="again.mp3")
    assert r1.status_code == 201 and r2.status_code == 200
    j = r1.json()["job"]
    assert r2.json()["job"]["id"] == j["id"]
    assert j["input_bytes"] == len(AUDIO) and j["has_input"]
    files = [f for f in os.listdir(gw_cfg.spool_dir) if not f.startswith(".")]
    assert len(files) == 1
    # 同一音频，不同分析类型 → 新任务，但共用暂存文件
    r3 = upload(client, kind="native_analysis")
    assert r3.status_code == 201
    assert len([f for f in os.listdir(gw_cfg.spool_dir) if not f.startswith(".")]) == 1


def test_upload_limits(client, gw_cfg):
    too_big = b"x" * (gw_cfg.max_upload_mb * 1048576 + 1)
    assert upload(client, data=too_big).status_code == 413
    assert upload(client, data=b"").status_code == 400
    assert upload(client, kind="").status_code == 400
    assert not [f for f in os.listdir(gw_cfg.spool_dir)]  # 失败的上传不留垃圾


def test_spool_quota(client, gw_cfg):
    blob = os.urandom(900 * 1024)
    assert upload(client, data=blob).status_code == 201
    assert upload(client, data=os.urandom(900 * 1024)).status_code == 201
    assert upload(client, data=os.urandom(900 * 1024)).status_code == 507


def test_full_worker_protocol(client, worker_http, gw_cfg):
    job = upload(client).json()["job"]
    assert worker_http.post("/v1/worker/claim", json={"worker_id": "w1", "kinds": ["other"]}).status_code == 204
    claimed = worker_http.post("/v1/worker/claim", json={"worker_id": "w1", "kinds": ["features"]})
    assert claimed.status_code == 200 and claimed.json()["job"]["id"] == job["id"]

    # 别的 worker 不能下载 / 提交
    assert worker_http.get(f"/v1/worker/jobs/{job['id']}/input",
                           headers={"X-Worker-Id": "intruder"}).status_code == 409
    dl = worker_http.get(f"/v1/worker/jobs/{job['id']}/input", headers={"X-Worker-Id": "w1"})
    assert dl.status_code == 200 and dl.content == AUDIO

    hb = worker_http.post(f"/v1/worker/jobs/{job['id']}/heartbeat",
                          json={"worker_id": "w1", "progress": 0.5, "note": "beat tracking"})
    assert hb.status_code == 200
    status = client.get(f"/v1/jobs/{job['id']}").json()["job"]
    assert status["status"] == "running" and status["progress"] == 0.5
    assert status["progress_note"] == "beat tracking"

    big = {"detected": {"x": "y" * 20000}}
    assert worker_http.post(f"/v1/worker/jobs/{job['id']}/complete",
                            json={"worker_id": "w1", "result": big}).status_code == 413

    done = worker_http.post(f"/v1/worker/jobs/{job['id']}/complete",
                            json={"worker_id": "w1", "result": {"detected": {"bpm": 92.3}}})
    assert done.status_code == 200
    final = client.get(f"/v1/jobs/{job['id']}").json()["job"]
    assert final["status"] == "succeeded" and final["result"]["detected"]["bpm"] == 92.3
    # 成功后暂存音频被清理
    assert not [f for f in os.listdir(gw_cfg.spool_dir) if not f.startswith(".")]


def test_fail_and_retry_over_http(client, worker_http):
    job = client.post("/v1/jobs", json={"kind": "x"}).json()["job"]
    worker_http.post("/v1/worker/claim", json={"worker_id": "w"})
    r = worker_http.post(f"/v1/worker/jobs/{job['id']}/fail",
                         json={"worker_id": "w", "error": "decoder crashed", "retryable": True})
    assert r.json()["job"]["status"] == "queued"
    worker_http.post("/v1/worker/claim", json={"worker_id": "w"})
    r = worker_http.post(f"/v1/worker/jobs/{job['id']}/fail",
                         json={"worker_id": "w", "error": "bad file", "retryable": False})
    assert r.json()["job"]["status"] == "failed"


def test_cancel_and_stats(client):
    job = client.post("/v1/jobs", json={"kind": "x"}).json()["job"]
    assert client.post(f"/v1/jobs/{job['id']}/cancel").json()["job"]["status"] == "cancelled"
    s = client.get("/v1/stats").json()
    assert s["queue"]["cancelled"] == 1 and "memory_mb" in s
    assert client.get("/v1/jobs/doesnotexist").status_code == 404


def test_maintenance_removes_orphans_and_old_jobs(app, client, gw_cfg):
    gw = app.state.gateway
    orphan = os.path.join(gw_cfg.spool_dir, ".upload-dead")
    with open(orphan, "wb") as f:
        f.write(b"partial")
    old = time.time() - 7200
    os.utime(orphan, (old, old))
    job = client.post("/v1/jobs", json={"kind": "x"}).json()["job"]
    client.post(f"/v1/jobs/{job['id']}/cancel")
    gw.queue._clock = lambda: time.time() + gw_cfg.job_ttl_hours * 3600 + 10
    out = gw.maintenance_once()
    assert out["spool_removed"] == 1 and out["purged"] == 1
    assert not os.path.exists(orphan)
