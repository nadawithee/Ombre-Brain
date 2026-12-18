"""Gemini / OpenAI 兼容适配器：全部通过 httpx.MockTransport，零网络、零费用。"""

import asyncio
import base64
import json

import httpx
import pytest

from music_cognition.models.adapters import gemini as gem_mod
from music_cognition.models.adapters.features_only import FeaturesOnlyAdapter
from music_cognition.models.adapters.gemini import GeminiAudioAdapter, guess_mime
from music_cognition.models.adapters.openai_compat import OpenAICompatAudioAdapter
from music_cognition.models.errors import (
    AdapterTimeout, ContentBlocked, InvalidResponse, NotConfigured, PermanentError, QuotaExceeded,
    RateLimited, Unavailable, UnsupportedInput,
)
from music_cognition.models.schema import AnalysisRequest, ClaimKind

from .helpers import GOOD


def gemini_ok(text, finish="STOP"):
    return {"candidates": [{"content": {"parts": [{"text": "思考中", "thought": True}, {"text": text}]},
                            "finishReason": finish}], "usageMetadata": {"totalTokenCount": 10}}


def run(coro):
    return asyncio.run(coro)


def make_gemini(handler, **kw):
    return GeminiAudioAdapter(api_key="test-key", model="gemini-test", transport=httpx.MockTransport(handler),
                              file_poll_interval_s=0, **kw)


def test_inline_request_shape(audio_file):
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["headers"] = req.headers
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json=gemini_ok("```json\n" + json.dumps(GOOD) + "\n```"))

    a = make_gemini(handler)
    out = run(a.analyze(AnalysisRequest(str(audio_file), duration_s=200)))
    assert seen["url"].endswith("/v1beta/models/gemini-test:generateContent")
    assert seen["headers"]["x-goog-api-key"] == "test-key"
    assert "key=" not in seen["url"]   # key 不进 URL，避免出现在日志里
    parts = seen["body"]["contents"][0]["parts"]
    assert parts[1]["inline_data"]["mime_type"] == "audio/mp3"
    assert base64.b64decode(parts[1]["inline_data"]["data"]) == audio_file.read_bytes()
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert "03:20" in parts[0]["text"]
    assert len(out.claims) == 4 and out.provider == "gemini"
    assert out.usage["totalTokenCount"] == 10


def test_features_not_leaked_into_prompt(audio_file, features):
    seen = {}

    def handler(req):
        seen["body"] = req.content.decode()
        return httpx.Response(200, json=gemini_ok(json.dumps(GOOD)))

    run(make_gemini(handler).analyze(AnalysisRequest(str(audio_file), features=features)))
    assert "120" not in json.loads(seen["body"])["contents"][0]["parts"][0]["text"]


def test_large_file_uses_files_api_and_cleans_up(audio_file, monkeypatch):
    monkeypatch.setattr(gem_mod, "INLINE_LIMIT_BYTES", 100)
    calls = []
    polls = {"n": 0}

    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path))
        if req.url.path == "/upload/v1beta/files":
            assert req.headers["X-Goog-Upload-Command"] == "start"
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/session1"}, json={})
        if req.url.host == "upload.example":
            assert req.headers["X-Goog-Upload-Command"] == "upload, finalize"
            return httpx.Response(200, json={"file": {"name": "files/abc", "uri": "https://g/files/abc", "state": "PROCESSING"}})
        if req.method == "GET" and req.url.path == "/v1beta/files/abc":
            polls["n"] += 1
            return httpx.Response(200, json={"state": "ACTIVE" if polls["n"] >= 2 else "PROCESSING"})
        if req.method == "DELETE":
            return httpx.Response(200, json={})
        body = json.loads(req.content)
        assert body["contents"][0]["parts"][1]["file_data"]["file_uri"] == "https://g/files/abc"
        return httpx.Response(200, json=gemini_ok(json.dumps(GOOD)))

    out = run(make_gemini(handler).analyze(AnalysisRequest(str(audio_file))))
    assert len(out.claims) == 4
    assert polls["n"] == 2
    assert calls[-1] == ("DELETE", "/v1beta/files/abc")


def test_upload_failed_state(audio_file, monkeypatch):
    monkeypatch.setattr(gem_mod, "INLINE_LIMIT_BYTES", 100)

    def handler(req):
        if req.url.path == "/upload/v1beta/files":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/s"}, json={})
        if req.url.host == "upload.example":
            return httpx.Response(200, json={"file": {"name": "files/x", "uri": "u", "state": "FAILED"}})
        return httpx.Response(200, json={})

    with pytest.raises(UnsupportedInput):
        run(make_gemini(handler).analyze(AnalysisRequest(str(audio_file))))


def test_upload_stuck_processing_times_out(audio_file, monkeypatch):
    monkeypatch.setattr(gem_mod, "INLINE_LIMIT_BYTES", 100)

    def handler(req):
        if req.url.path == "/upload/v1beta/files":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://upload.example/s"}, json={})
        if req.url.host == "upload.example":
            return httpx.Response(200, json={"file": {"name": "files/x", "uri": "u", "state": "PROCESSING"}})
        return httpx.Response(200, json={"state": "PROCESSING"})

    with pytest.raises(AdapterTimeout):
        run(make_gemini(handler, file_poll_timeout_s=0).analyze(AnalysisRequest(str(audio_file))))


@pytest.mark.parametrize("status,body,exc", [
    (429, {"error": {"message": "Resource has been exhausted"}}, RateLimited),
    (429, {"error": {"message": "Quota exceeded for quota metric ... per day"}}, QuotaExceeded),
    (404, {"error": {"message": "models/gemini-1.5-pro is not found"}}, PermanentError),
    (400, {"error": {"message": "Unsupported MIME type: audio/x-m4a"}}, UnsupportedInput),
    (403, {"error": {"message": "API key not valid"}}, PermanentError),
    (503, {"error": {"message": "overloaded"}}, Unavailable),
    (413, {"error": {"message": "too large"}}, UnsupportedInput),
])
def test_http_error_mapping(audio_file, status, body, exc):
    a = make_gemini(lambda req: httpx.Response(status, json=body, headers={"retry-after": "3"}))
    with pytest.raises(exc) as ei:
        run(a.analyze(AnalysisRequest(str(audio_file))))
    if exc is RateLimited:
        assert ei.value.retry_after_s == 3


@pytest.mark.parametrize("payload,exc", [
    ({"promptFeedback": {"blockReason": "SAFETY"}}, ContentBlocked),
    ({"candidates": [{"finishReason": "RECITATION", "content": {"parts": []}}]}, ContentBlocked),
    ({"candidates": []}, InvalidResponse),
    ({"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "  "}]}}]}, InvalidResponse),
    (gemini_ok("I cannot listen to audio."), InvalidResponse),
])
def test_bad_payloads(audio_file, payload, exc):
    with pytest.raises(exc):
        run(make_gemini(lambda r: httpx.Response(200, json=payload)).analyze(AnalysisRequest(str(audio_file))))


def test_truncated_output_repaired_with_warning(audio_file):
    text = json.dumps(GOOD)[:-30]
    out = run(make_gemini(lambda r: httpx.Response(200, json=gemini_ok(text, "MAX_TOKENS")))
              .analyze(AnalysisRequest(str(audio_file))))
    assert out.claims and any("MAX_TOKENS" in w for w in out.warnings)


def test_network_errors(audio_file):
    def boom(req):
        raise httpx.ConnectError("dns")

    def slow(req):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(Unavailable):
        run(make_gemini(boom).analyze(AnalysisRequest(str(audio_file))))
    with pytest.raises(AdapterTimeout):
        run(make_gemini(slow).analyze(AnalysisRequest(str(audio_file))))


def test_not_configured_and_bad_input(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    a = GeminiAudioAdapter()
    assert not a.is_configured()
    with pytest.raises(NotConfigured):
        run(a.analyze(AnalysisRequest("x.mp3")))
    g = make_gemini(lambda r: httpx.Response(500))
    with pytest.raises(UnsupportedInput):
        run(g.analyze(AnalysisRequest(str(tmp_path / "missing.mp3"))))
    empty = tmp_path / "e.mp3"
    empty.write_bytes(b"")
    with pytest.raises(UnsupportedInput):
        run(g.analyze(AnalysisRequest(str(empty))))


@pytest.mark.parametrize("path,declared,expected", [
    ("a.mp3", None, "audio/mp3"), ("a.WAV", None, "audio/wav"), ("a.flac", None, "audio/flac"),
    ("a.bin", "audio/x-wav", "audio/wav"), ("a.opus", None, "audio/ogg"),
])
def test_guess_mime(path, declared, expected):
    assert guess_mime(path, declared) == expected


@pytest.mark.parametrize("path", ["song.ncm", "song.m4a", "noext"])
def test_guess_mime_rejects_with_hint(path):
    with pytest.raises(UnsupportedInput, match="转码"):
        guess_mime(path)


# ---------------------------------------------------------------- OpenAI 兼容
def test_openai_compat_request_and_parse(audio_file):
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        seen["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(GOOD)}}], "usage": {"t": 1}})

    a = OpenAICompatAudioAdapter(base_url="http://local/v1", api_key="k", model="qwen-omni",
                                 transport=httpx.MockTransport(handler))
    out = run(a.analyze(AnalysisRequest(str(audio_file))))
    content = seen["body"]["messages"][1]["content"]
    assert content[1]["type"] == "input_audio" and content[1]["input_audio"]["format"] == "mp3"
    assert seen["auth"] == "Bearer k"
    assert len(out.claims) == 4
    assert a.capabilities.cost_tier.value == "paid"


def test_openai_compat_errors(audio_file, tmp_path):
    a = OpenAICompatAudioAdapter(base_url="http://x", model="m",
                                 transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"oops": 1})))
    with pytest.raises(InvalidResponse):
        run(a.analyze(AnalysisRequest(str(audio_file))))
    flac = tmp_path / "a.flac"
    flac.write_bytes(b"x")
    with pytest.raises(UnsupportedInput):
        run(a.analyze(AnalysisRequest(str(flac))))
    assert not OpenAICompatAudioAdapter(base_url="", model="").is_configured()


# ---------------------------------------------------------------- features_only
def test_features_only(features, audio_file):
    out = run(FeaturesOnlyAdapter().analyze(AnalysisRequest(str(audio_file), features=features)))
    attrs = {c.attribute for c in out.claims}
    assert {"duration", "tempo", "key", "vocals", "event", "section", "time_signature"} <= attrs
    assert all(c.kind == ClaimKind.DETECTED for c in out.claims)
    loud = next(c for c in out.claims if c.attribute == "event")
    assert 60 <= loud.start_s < 90
    with pytest.raises(UnsupportedInput):
        run(FeaturesOnlyAdapter().analyze(AnalysisRequest(str(audio_file))))
