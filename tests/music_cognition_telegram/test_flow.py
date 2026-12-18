import asyncio
import shutil
from pathlib import Path

import httpx
import pytest

from music_cognition.telegram.bot_bridge import MusicBridge
from music_cognition.telegram.jobs import CANCELLED, DONE, FAILED, QUEUED, LeaseLost
from music_cognition.telegram.queue_api import create_app
from music_cognition.telegram.remote import QueueApiFetcher, RemoteJobStore
from music_cognition.telegram.worker import PermanentError, TelegramFetcher, Worker, ffprobe_analyzer

from .conftest import audio_message, make_wav

pytestmark = pytest.mark.asyncio


class CopyFetcher:
    def __init__(self, src: Path):
        self.src = src

    async def fetch(self, job, dest_dir: Path) -> Path:
        dest = dest_dir / "a.wav"
        shutil.copy(self.src, dest)
        return dest


def bridge(store, tg, clock, **kw):
    kw.setdefault("auto_audio", True)
    return MusicBridge(store, tg, edit_interval=4, clock=clock, **kw)


async def fake_analyzer(path, job, progress):
    await progress(40, "features", "tempo")
    await progress(70, "model")
    return {"detected": [{"label": "速度", "value": "120 BPM", "source": "librosa"}],
            "inferred": [{"label": "风格", "value": "爵士", "confidence": 0.7,
                          "evidence": [{"start": 5, "end": 9}], "source": "m"}],
            "aesthetic": [{"label": "感受", "value": "松弛"}],
            "meta": {"analyzed_range": [0, 120]}}


async def test_full_flow_with_progress_and_result(store, tg, clock, tmp_path):
    hook_calls = []

    async def on_result(job, result):
        hook_calls.append(job["id"])

    b = bridge(store, tg, clock, on_result=on_result)
    assert await b.handle_message(audio_message(mid=10, chat=42))
    ack = tg.sent()[0]
    assert "排队中" in ack["text"] and ack["reply_parameters"]["message_id"] == 10
    job = store.list_for_chat(42)[0]
    assert job["progress_message_id"] == 501

    w = Worker(store, CopyFetcher(make_wav(tmp_path / "s.wav")), fake_analyzer, worker_id="w", work_dir=tmp_path)
    assert await w.run_once()
    clock.advance(10)
    await b.pump_once()
    edits = tg.sent("editMessageText")
    assert edits and "完成" in edits[-1]["text"] and edits[-1]["message_id"] == 501
    result_msg = tg.sent()[-1]
    assert "🔬 实际检测" in result_msg["text"] and "🧠 模型推断" in result_msg["text"]
    assert result_msg["reply_parameters"]["message_id"] == 10
    assert hook_calls == [job["id"]]
    # delivered once only
    n = len(tg.calls)
    clock.advance(10)
    await b.pump_once()
    assert len(tg.calls) == n
    assert not (tmp_path / "omce-jobs" / str(job["id"])).exists()  # temp files cleaned


async def test_running_progress_is_throttled(store, tg, clock):
    b = bridge(store, tg, clock)
    await b.handle_message(audio_message())
    job = store.claim("w")
    store.heartbeat(job["id"], "w", progress=30, stage="features")
    await b.pump_once()  # within edit_interval of the ack: skipped
    assert tg.sent("editMessageText") == []
    clock.advance(5)
    await b.pump_once()
    assert "30%" in tg.sent("editMessageText")[-1]["text"]


async def test_cached_result_delivered_without_worker(store, tg, clock):
    b = bridge(store, tg, clock)
    await b.handle_message(audio_message(mid=1))
    job = store.claim("w")
    store.complete(job["id"], "w", {"summary": "旧结果"})
    await b.pump_once()
    tg.calls.clear()
    await b.handle_message(audio_message(mid=2))
    await b.pump_once()
    texts = [p["text"] for p in tg.sent()]
    assert any("旧结果" in t for t in texts) and any("沿用 #1" in t for t in texts)


async def test_non_music_message_passes_through(store, tg, clock):
    b = bridge(store, tg, clock)
    assert not await b.handle_message({"message_id": 1, "chat": {"id": 1}, "text": "早安"})
    assert not await b.handle_message({"message_id": 2, "chat": {"id": 1}, "voice": {"file_id": "v"}})
    assert tg.calls == []


async def test_disallowed_chat_ignored(store, tg, clock):
    b = bridge(store, tg, clock, allowed_chat_ids={1})
    assert not await b.handle_message(audio_message(chat=2))
    assert store.list_for_chat(2) == []


async def test_too_big_and_queue_full(store, tg, clock):
    b = bridge(store, tg, clock, max_active_per_chat=1)
    await b.handle_message(audio_message(file_size=30 * 1024 * 1024))
    assert "20 MB" in tg.sent()[-1]["text"]
    await b.handle_message(audio_message(file_unique_id="a"))
    await b.handle_message(audio_message(file_unique_id="b"))
    assert "排队" in tg.sent()[-1]["text"] and len(store.list_for_chat(42)) == 1


async def test_commands_status_cancel_retry(store, tg, clock):
    b = bridge(store, tg, clock)
    await b.handle_message(audio_message())
    jid = store.list_for_chat(42)[0]["id"]
    await b.handle_message({"message_id": 2, "chat": {"id": 42}, "text": "/music_status"})
    assert f"#{jid}" in tg.sent()[-1]["text"]
    await b.handle_message({"message_id": 3, "chat": {"id": 42}, "text": "/music_cancel"})
    assert store.get(jid)["status"] == CANCELLED
    await b.handle_message({"message_id": 4, "chat": {"id": 42}, "text": f"/music_retry #{jid}"})
    assert store.get(jid)["status"] == QUEUED
    await b.handle_message({"message_id": 5, "chat": {"id": 42}, "text": "/listen"})
    assert "让令听一首歌" in tg.sent()[-1]["text"]


async def test_parse_error_falls_back_to_plain_text(store, tg, clock):
    b = bridge(store, tg, clock)
    tg.fail_parse_once = True
    await b.handle_message(audio_message())
    last = tg.sent()[-1]
    assert "parse_mode" not in last and "<b>" not in last["text"]
    assert store.list_for_chat(42)[0]["progress_message_id"] is not None


async def test_cancel_during_analysis_stops_worker(store, tmp_path):
    store.enqueue(chat_id=1, file_id="f")

    async def slow(path, job, progress):
        store.cancel(job["id"])
        await progress(50, "model")  # raises LeaseLost
        raise AssertionError("should not get here")

    w = Worker(store, CopyFetcher(make_wav(tmp_path / "s.wav")), slow, worker_id="w", work_dir=tmp_path)
    await w.run_once()
    assert store.get(1)["status"] == CANCELLED


async def test_permanent_vs_retryable_errors(store, tmp_path):
    store.enqueue(chat_id=1, file_id="a", max_attempts=3)
    store.enqueue(chat_id=1, file_id="b", max_attempts=3)

    async def perm(path, job, progress):
        raise PermanentError("unsupported")

    async def flaky(path, job, progress):
        raise httpx.ConnectError("down")

    src = make_wav(tmp_path / "s.wav")
    await Worker(store, CopyFetcher(src), perm, worker_id="w", work_dir=tmp_path).run_once()
    assert store.get(1)["status"] == FAILED
    await Worker(store, CopyFetcher(src), flaky, worker_id="w", work_dir=tmp_path).run_once()
    assert store.get(2)["status"] == QUEUED and store.get(2)["attempts"] == 1


async def test_job_timeout(store, tmp_path):
    store.enqueue(chat_id=1, file_id="a", max_attempts=1)

    async def hang(path, job, progress):
        await asyncio.sleep(10)

    w = Worker(store, CopyFetcher(make_wav(tmp_path / "s.wav")), hang, worker_id="w", work_dir=tmp_path,
               job_timeout=0.2)
    await w.run_once()
    assert store.get(1)["status"] == FAILED and "TimeoutError" in store.get(1)["error"]


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe not installed")
async def test_ffprobe_analyzer_detects_metadata(tmp_path):
    async def progress(*a, **k):
        pass

    out = await ffprobe_analyzer(make_wav(tmp_path / "x.wav", seconds=2), {"id": 1}, progress)
    values = {f["label"]: f["value"] for f in out["detected"]}
    assert values["时长"] == "2.0 秒" and values["采样率"] == "8000 Hz"
    assert out["inferred"] if "inferred" in out else True
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(PermanentError):
        await ffprobe_analyzer(bad, {"id": 1}, progress)


def telegram_mock(payload: bytes, *, too_big=False):
    def handler(request: httpx.Request):
        if request.url.path.endswith("/getFile"):
            if too_big:
                return httpx.Response(400, json={"ok": False, "description": "Bad Request: file is too big"})
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "music/file_1.mp3"}})
        if "/file/bot" in request.url.path:
            return httpx.Response(200, content=payload)
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_telegram_fetcher(tmp_path):
    client = httpx.AsyncClient(transport=telegram_mock(b"abc"))
    f = TelegramFetcher("T", client=client)
    path = await f.fetch({"id": 3, "file_id": "x", "file_name": "../evil name.mp3"}, tmp_path)
    assert path.read_bytes() == b"abc" and path.parent == tmp_path and ".." not in path.name
    big = TelegramFetcher("T", client=httpx.AsyncClient(transport=telegram_mock(b"", too_big=True)))
    with pytest.raises(PermanentError):
        await big.fetch({"id": 3, "file_id": "x"}, tmp_path)


async def test_remote_worker_through_queue_api(store, tmp_path):
    tg_client = httpx.AsyncClient(transport=telegram_mock(make_wav(tmp_path / "s.wav").read_bytes()))
    app = create_app(store, token="x" * 20, bot_token="BOT", http=tg_client)
    api = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://q")

    assert (await api.post("/jobs/claim", json={"worker_id": "w"})).status_code == 401
    assert (await api.get("/health")).json()["ok"]

    store.enqueue(chat_id=1, file_id="f", file_name="s.wav")
    remote = RemoteJobStore("http://q", "x" * 20, client=api)
    worker = Worker(remote, QueueApiFetcher(remote), fake_analyzer, worker_id="remote-1", work_dir=tmp_path)
    assert await worker.run_once()
    job = store.get(1)
    assert job["status"] == DONE and job["result"]["inferred"][0]["value"] == "爵士"
    assert await worker.run_once() is False

    # someone else's job: audio refused, heartbeat returns 409 → LeaseLost
    store.enqueue(chat_id=1, file_id="g")
    store.claim("other")
    r = await api.get("/jobs/2/audio?worker_id=remote-1", headers=remote.headers)
    assert r.status_code == 409
    with pytest.raises(LeaseLost):
        await remote.heartbeat(2, "remote-1", progress=1)
    claimed_payload = await api.post("/jobs/claim", json={"worker_id": "z"}, headers=remote.headers)
    assert claimed_payload.json() == {"job": None}


def test_queue_api_requires_strong_token(store):
    with pytest.raises(ValueError):
        create_app(store, token="short", bot_token=None)
