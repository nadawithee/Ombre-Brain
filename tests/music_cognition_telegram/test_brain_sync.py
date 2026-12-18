import json

import httpx
import pytest

from music_cognition.telegram.brain_sync import BrainListenReporter, chain, listening_event

JOB = {"id": 4, "title": "Clair de Lune", "performer": "Debussy", "file_unique_id": "U1", "duration": 300,
       "caption": "/listen 0:30-2:30 重听 这首让我想起海边", "created_at": 1_700_000_000}
RESULT = {"meta": {"analyzed_range": [30, 150], "sha256": "abc", "duration": 301}}


def test_listening_event_shape():
    ev = listening_event(JOB, RESULT)
    assert ev["source"] == "telegram" and ev["user_reaction"] == "这首让我想起海边"
    assert ev["track"]["identifiers"] == {"telegram": "U1", "sha256": "abc"}
    assert ev["track"]["duration_sec"] == 301 and ev["listened_sec"] == 120
    assert ev["listened_at"].startswith("2023-11-14T")
    assert set(ev) == {"track", "source", "context", "user_reaction", "listened_sec", "listened_at"}


def test_plain_caption_kept_and_missing_fields():
    ev = listening_event({"id": 1, "caption": "好听吗", "file_name": "a.mp3"})
    assert ev["user_reaction"] == "好听吗" and ev["track"]["title"] == "a.mp3"
    assert ev["listened_sec"] is None and ev["listened_at"] is None


@pytest.mark.asyncio
async def test_reporter_posts_and_never_raises():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers["authorization"], json.loads(request.content)))
        return httpx.Response(422 if len(seen) > 1 else 200, json={})

    rep = BrainListenReporter("http://brain/", "tok", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    await rep(JOB, RESULT)
    await rep(JOB, RESULT)  # 422 only logged
    assert seen[0][0] == "/api/music/listen" and seen[0][1] == "Bearer tok"

    def down(request):
        raise httpx.ConnectError("down")

    await BrainListenReporter("http://b", "t", client=httpx.AsyncClient(transport=httpx.MockTransport(down)))(JOB, {})


@pytest.mark.asyncio
async def test_chain_isolates_failures():
    calls = []

    async def bad(job, result):
        raise RuntimeError("x")

    async def good(job, result):
        calls.append(job["id"])

    await chain(bad, None, good)(JOB, {})
    assert calls == [4]
