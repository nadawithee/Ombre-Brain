"""Tests for music_cognition.native_analysis. No network, no paid APIs, no real model."""
from __future__ import annotations

import asyncio
import json
import math
import shutil
import struct
import sys
import textwrap
import wave
from pathlib import Path

import pytest

from music_cognition.native_analysis import (AdapterError, AdapterErrorKind, DetectedContext,
                                             EngineConfig, EvidenceCategory, NativeAnalysisEngine)
from music_cognition.native_analysis.adapters.antigravity_cli import (AntigravityCliAdapter,
                                                                      parse_stream)
from music_cognition.native_analysis.adapters.mock import MockAdapter, default_response
from music_cognition.native_analysis.compat import to_listen_payload
from music_cognition.native_analysis.parse import parse_model_text
from music_cognition.native_analysis.segment import FfmpegCutter, Window, plan_windows
from music_cognition.native_analysis.timecode import parse_time
from music_cognition.native_analysis.validate import ValidationContext, validate

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


# ---------------------------------------------------------------- helpers
class FakeCutter:
    def __init__(self, duration: float | None = 200.0):
        self._duration = duration
        self.cuts: list[Window] = []

    async def duration(self, path):
        return self._duration

    async def cut(self, path, window, dest):
        self.cuts.append(window)
        out = Path(dest) / f"seg_{int(window.start)}.mp3"
        out.write_bytes(b"\0" * 2000)
        return out


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run(coro):
    return asyncio.run(coro)


def ev(start, end, cat, obs, conf=0.8):
    return {"start": start, "end": end, "category": cat, "observation": obs, "confidence": conf}


def make_sine_wav(path: Path, seconds: float = 6.0, sr: int = 22050):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        frames = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr)))
                          for i in range(int(seconds * sr)))
        w.writeframes(frames)


# ---------------------------------------------------------------- timecode
@pytest.mark.parametrize("value,expected", [
    (25, 25.0), ("25", 25.0), ("25s", 25.0), ("0:25", 25.0), ("1:02.5", 62.5),
    ("00:01:02", 62.0), ("1分02秒", 62.0), ("47秒", 47.0), ("0：34", 34.0),
    ("", None), ("soon", None), (None, None), (-3, None), (True, None),
])
def test_parse_time(value, expected):
    assert parse_time(value) == expected


# ---------------------------------------------------------------- parsing
def test_parse_json_inside_fence_with_chatter():
    text = "Sure!\n```json\n" + json.dumps({"heard": True, "summary": "s",
                                             "evidence": [ev("0:05", "0:10", "人声", "女声进入")]}) + "\n```"
    p = parse_model_text(text)
    assert p.mode == "json" and p.heard
    assert p.items[0].start == 5 and p.items[0].category is EvidenceCategory.VOCALS


def test_parse_percent_confidence_and_bad_items():
    p = parse_model_text(json.dumps({"evidence": [ev(1, 2, "rhythm", "鼓组进入", 85), "junk",
                                                  ev(3, 4, "mood", "")]}))
    assert len(p.items) == 1 and p.items[0].confidence == pytest.approx(0.85)
    assert "non_object_evidence" in p.problems and "empty_observation" in p.problems


def test_parse_not_heard():
    assert parse_model_text('{"heard": false}').heard is False
    assert parse_model_text("听不到").heard is False
    assert parse_model_text("").heard is False


def test_parse_legacy_prose_notes():
    # Shape of real production listening_notes (rei_music_listen.py prompt).
    notes = textwrap.dedent("""\
        1. **人声**：有。主唱为日语女声，音色纤细轻柔；0:34 左右穿插了低沉模糊的切片人声采样。能听清的歌词有：「浮き足立つ」（0:25 起）。
        2. **乐器与音色**：包含电钢琴和弦循环、电子鼓。
        3. **节奏**：中速，约 96 BPM。
        5. **结构**：0:00-0:12 前奏；约 47 秒 出现女声吟唱。""")
    p = parse_model_text(notes)
    assert p.mode == "text" and "non_json_output" in p.problems
    starts = sorted(i.start for i in p.items)
    assert 34 in starts and 25 in starts and 0 in starts and 47 in starts
    struct_items = [i for i in p.items if i.category is EvidenceCategory.STRUCTURE]
    assert struct_items and struct_items[0].end == 12


# ---------------------------------------------------------------- validation
def _validate(items, clip_start=0.0, clip_seconds=60.0, **kw):
    parsed = parse_model_text(json.dumps({"heard": True, "evidence": items}))
    return validate(parsed, ValidationContext(clip_start=clip_start, clip_seconds=clip_seconds, **kw))


def test_validate_offsets_to_absolute_time_and_caps_confidence():
    out = _validate([ev(5, 10, "vocals", "女声进入，气声唱法", 0.99)], clip_start=60)
    assert (out[0].start, out[0].end) == (65, 70)
    assert out[0].confidence == 0.9   # never certain
    assert out[0].provenance.value == "model_inference"


def test_validate_rejects_out_of_range_and_rebases_song_time():
    out = _validate([ev(500, 510, "vocals", "不可能的时间"), ev(75, 80, "rhythm", "鼓组进入，节奏加快")],
                    clip_start=60, clip_seconds=30)
    bad, rebased = out
    assert "rejected" in bad.flags and bad.confidence == 0
    assert "time_rebased" in rebased.flags and rebased.start == 75


def test_validate_untimed_and_lyrics_and_dedupe():
    parsed = parse_model_text(json.dumps({"evidence": [
        {"category": "mood", "observation": "整体氛围温暖安静", "confidence": 0.9},
        ev(1, 2, "lyrics", "「浮き足立つ」", 0.95), ev(1, 2, "lyrics", "「浮き足立つ」", 0.95)]}))
    out = validate(parsed, ValidationContext(0, 30))
    assert len(out) == 2
    assert "untimed" in out[0].flags and out[0].confidence <= 0.3
    assert "lyrics_unverified" in out[1].flags and out[1].confidence <= 0.6


def test_validate_cross_checks_detected_context():
    det = DetectedContext(tempo_bpm=96, has_vocals=False, silences=[(40.0, 50.0)])
    out = _validate([
        ev(41, 48, "instrumentation", "钢琴旋律持续演奏"),
        ev(0, 10, "rhythm", "中速，约 192 BPM"),
        ev(0, 10, "rhythm", "鼓点约 130 BPM"),
        ev(12, 20, "vocals", "女声主唱进入"),
        ev(12, 20, "vocals", "纯器乐，无人声"),
    ], detected=det)
    silent, tempo_ok, tempo_bad, vocal_bad, vocal_neg = out
    assert "conflicts_detected_silence" in silent.flags and silent.confidence < 0.3
    assert "tempo_consistent" in tempo_ok.flags
    assert "tempo_conflict" in tempo_bad.flags and tempo_bad.confidence < 0.4
    assert "conflicts_detected_no_vocals" in vocal_bad.flags
    assert not any(f.startswith("conflicts") for f in vocal_neg.flags)


def test_validate_flags_outside_knowledge():
    out = _validate([ev(0, 5, "other", "这是 YOASOBI 的代表作")], forbidden_terms=["YOASOBI"])
    assert "outside_knowledge" in out[0].flags and out[0].confidence < 0.3


def test_detected_context_from_whale_listen():
    data = {"duration_sec": 30, "notes": [
        {"start": 2.0, "end": 3.0}, {"start": 3.1, "end": 4.0}, {"start": 12.0, "end": 13.0}]}
    det = DetectedContext.from_whale_listen(data)
    assert det.silences == [(0.0, 2.0), (4.0, 12.0), (13.0, 30.0)]
    assert det.note_density == {0.0: 2, 10.0: 1}


# ---------------------------------------------------------------- windows
def test_plan_windows():
    assert plan_windows(0, 50, 60) == [Window(0, 50)]
    ws = plan_windows(0, 120, 60, overlap=2)
    assert ws[0] == Window(0, 60) and ws[1].start == 58 and ws[-1].end == 120
    tail = plan_windows(0, 61, 60, overlap=2)   # tiny tail is kept as its own short window
    assert tail[-1].end == 61
    assert plan_windows(10, 10, 60) == []
    with pytest.raises(ValueError):
        plan_windows(0, 10, 2, overlap=2)


# ---------------------------------------------------------------- engine
def test_engine_two_minute_listen_with_absolute_evidence():
    cutter = FakeCutter(duration=240)
    adapter = MockAdapter([default_response(60), default_response(60), default_response(60)])
    engine = NativeAnalysisEngine([adapter], cutter=cutter)
    res = run(engine.analyze("song.mp3", start=30, duration=120))
    assert res.ok and len(res.segments) == 3        # 120 s in ≤60 s windows with overlap
    assert res.analysed_start == 30 and res.analysed_end == 150
    assert min(e.start for e in res.evidence) == 30
    assert all(30 <= e.start <= 150 for e in res.evidence)
    assert res.to_dict()["provenance"] == "model_inference"
    assert res.heard_seconds >= 120


def test_engine_falls_back_after_auth_and_skips_dead_adapter():
    first = MockAdapter([AdapterError(AdapterErrorKind.AUTH, "expired")], model="a")
    second = MockAdapter(model="b")
    engine = NativeAnalysisEngine([first, second], cutter=FakeCutter(200))
    res = run(engine.analyze("x.mp3", duration=100))
    assert res.ok and all(s.model_id == "b" for s in res.segments)
    assert len(first.calls) == 1        # disqualified after first auth failure


def test_engine_retries_timeout_then_succeeds():
    a = MockAdapter([AdapterError(AdapterErrorKind.TIMEOUT), default_response()])
    res = run(NativeAnalysisEngine([a], EngineConfig(retries=1), cutter=FakeCutter(30)).analyze("x.mp3"))
    assert res.ok and [r["ok"] for r in res.segments[0].attempts] == [False, True]


def test_engine_not_heard_moves_to_next_adapter():
    deaf = MockAdapter(["听不到"], model="deaf")
    unconsumed = MockAdapter(model="lazy", audio_consumed=False)
    good = MockAdapter(model="good")
    res = run(NativeAnalysisEngine([deaf, unconsumed, good], cutter=FakeCutter(30)).analyze("x.mp3"))
    assert res.ok and res.segments[0].model_id == "good"
    kinds = [a["error_kind"] for a in res.segments[0].attempts if not a["ok"]]
    assert kinds == ["not_heard", "not_heard"]


def test_engine_rejects_output_without_usable_evidence():
    garbage = MockAdapter(["I love this song so much", "I love this song so much"])
    res = run(NativeAnalysisEngine([garbage], cutter=FakeCutter(30)).analyze("x.mp3"))
    assert not res.ok and res.segments[0].error_kind == "bad_output"
    assert to_listen_payload(res)["error"] == "listen_failed"


def test_engine_never_uses_billable_adapter_by_default():
    paid = MockAdapter(billable=True)
    res = run(NativeAnalysisEngine([paid], cutter=FakeCutter(30)).analyze("x.mp3"))
    assert not res.ok and paid.calls == []
    assert any("billable" in w for w in res.warnings) and "no_usable_adapter" in res.warnings
    res2 = run(NativeAnalysisEngine([MockAdapter(billable=True)], EngineConfig(allow_billable=True),
                                    cutter=FakeCutter(30)).analyze("x.mp3"))
    assert res2.ok


def test_engine_respects_total_budget():
    clock = FakeClock()

    def slow(clip, prompt):
        clock.t += 200
        return default_response()

    a = MockAdapter([slow, slow, slow])
    res = run(NativeAnalysisEngine([a], EngineConfig(total_budget=280), cutter=FakeCutter(300),
                                   clock=clock).analyze("x.mp3", duration=180))
    assert res.segments[0].ok
    assert "budget_exhausted" in res.warnings and not res.segments[-1].ok
    assert len(a.calls) < 3
    assert a.calls[0]["timeout"] <= 150


def test_engine_adapter_bug_does_not_crash():
    a = MockAdapter([RuntimeError("boom")])
    res = run(NativeAnalysisEngine([a], cutter=FakeCutter(30)).analyze("x.mp3"))
    assert not res.ok and res.segments[0].error_kind == "adapter_exception"


def test_engine_accepts_audio_asset_and_start_past_end():
    class Asset:
        path = "/tmp/a.mp3"
        duration = 40.0

    cutter = FakeCutter(duration=None)
    res = run(NativeAnalysisEngine([MockAdapter()], cutter=cutter).analyze(Asset(), start=100, duration=30))
    assert res.ok and res.source_duration == 40
    assert "start_past_end_adjusted" in res.warnings and res.analysed_end == 40


def test_listen_payload_shape_matches_legacy_tool():
    res = run(NativeAnalysisEngine([MockAdapter()], cutter=FakeCutter(30)).analyze("x.mp3", start=0, duration=30))
    payload = to_listen_payload(res, {"song_id": 1, "title": "t"})
    assert payload["song_id"] == 1 and payload["clip_start"] == 0 and payload["clip_seconds"] == 30
    assert payload["listening_notes"].startswith("【模型推断")
    assert "[0:00–0:08]" in payload["listening_notes"]
    assert payload["provenance"] == "model_inference"


# ---------------------------------------------------------------- antigravity CLI adapter
FAKE_AGY = r'''#!{python}
import json, sys, os
mode = os.path.basename(sys.argv[0]).split("_", 1)[1]
line = sys.stdin.readline()
prompt = json.loads(line)["message"]["content"]
path = prompt.rsplit("read_file: ", 1)[1].strip()
if mode == "quota":
    sys.stderr.write("Error: RESOURCE_EXHAUSTED quota exceeded\n"); sys.exit(1)
if mode == "slow":
    import time; time.sleep(5)
if mode != "deaf":
    print(json.dumps({{"step_update": {{"tool_name": "read_file", "state": "DONE", "args": {{"path": path}}}}}}))
resp = {{"heard": True, "evidence": [{{"start": 1, "end": 3, "category": "vocals", "observation": "女声进入", "confidence": 0.7}}]}}
print(json.dumps({{"event": "result", "result": {{"response": json.dumps(resp, ensure_ascii=False)}}}}))
'''


@pytest.fixture
def fake_agy(tmp_path):
    def make(mode):
        p = tmp_path / f"agy_{mode}"
        p.write_text(FAKE_AGY.format(python=sys.executable))
        p.chmod(0o755)
        return str(p)
    return make


def _clip(tmp_path):
    c = tmp_path / "clip.mp3"
    c.write_bytes(b"\0" * 3000)
    return str(c)


def test_agy_adapter_success(fake_agy, tmp_path):
    cleaned = []
    a = AntigravityCliAdapter(fake_agy("ok"), "m", workspace_root=str(tmp_path), cleanup=cleaned.append, nice=0)
    out = run(a.analyze(_clip(tmp_path), "listen", timeout=20))
    assert out.audio_consumed and json.loads(out.text)["heard"] and cleaned
    assert not list(tmp_path.glob("mce_listen_*"))     # workspace removed


@pytest.mark.parametrize("mode,kind,timeout", [
    ("deaf", AdapterErrorKind.NOT_HEARD, 20), ("quota", AdapterErrorKind.QUOTA, 20),
    ("slow", AdapterErrorKind.TIMEOUT, 1),
])
def test_agy_adapter_failures_are_classified(fake_agy, tmp_path, mode, kind, timeout):
    a = AntigravityCliAdapter(fake_agy(mode), "m", workspace_root=str(tmp_path), nice=0)
    with pytest.raises(AdapterError) as e:
        run(a.analyze(_clip(tmp_path), "listen", timeout=timeout))
    assert e.value.kind is kind


def test_agy_adapter_unavailable_without_binary(tmp_path):
    a = AntigravityCliAdapter(str(tmp_path / "missing"), "m")
    assert a.available()[0] is False
    with pytest.raises(AdapterError) as e:
        run(a.analyze(_clip(tmp_path), "p", timeout=5))
    assert e.value.kind is AdapterErrorKind.UNAVAILABLE


def test_parse_stream_ignores_reads_of_other_files():
    lines = [{"step_update": {"tool_name": "read_file", "state": "DONE", "args": {"path": "/etc/x"}}},
             {"event": "result", "result": {"response": "hi"}}]
    text, heard, err = parse_stream("\n".join(json.dumps(l) for l in lines).encode(), "clip.mp3")
    assert text == "hi" and heard is False and err is None


# ---------------------------------------------------------------- Gemini API adapter (mocked HTTP)
def test_gemini_api_adapter_with_mock_transport(tmp_path):
    httpx = pytest.importorskip("httpx")
    from music_cognition.native_analysis.adapters.gemini_api import GeminiApiAdapter

    seen = {}

    def handler(request):
        seen["key"] = request.headers.get("x-goog-api-key")
        body = json.loads(request.content)
        seen["mime"] = body["contents"][0]["parts"][0]["inline_data"]["mime_type"]
        if "quota" in str(request.url):
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [
            {"text": json.dumps(default_response())}]}}]})

    async def go(model):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await GeminiApiAdapter("k", model, client=client).analyze(_clip(tmp_path), "p", timeout=5)

    out = run(go("test-model"))
    assert json.loads(out.text)["heard"] and seen == {"key": "k", "mime": "audio/mpeg"}
    with pytest.raises(AdapterError) as e:
        run(go("quota-model"))
    assert e.value.kind is AdapterErrorKind.QUOTA
    assert GeminiApiAdapter("", "m").available()[0] is False
    assert GeminiApiAdapter("k", "m").billable is True


# ---------------------------------------------------------------- real ffmpeg (no model)
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_ffmpeg_cutter_and_cli_end_to_end(tmp_path, capsys):
    src = tmp_path / "tone.wav"
    make_sine_wav(src, seconds=6)
    cutter = FfmpegCutter()
    assert abs(run(cutter.duration(str(src))) - 6) < 0.2
    clip = run(cutter.cut(str(src), Window(1, 4), tmp_path))
    assert clip.stat().st_size > 1000

    from music_cognition.native_analysis.cli import main
    code = main([str(src), "--adapter", "mock", "--format", "listen"])
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0 and payload["clip_seconds"] == 6 and "listening_notes" in payload


# ---------------------------------------------------------------- Ombre Brain ingest contract
def test_ingest_payload_matches_brain_schema():
    jsonschema = pytest.importorskip("jsonschema")
    from music_cognition.native_analysis.ingest import push_ingest, to_analysis_ingest

    schema = json.loads((Path(__file__).parent / "fixtures" / "analysis_ingest.v1.json").read_text("utf-8"))
    first = MockAdapter([AdapterError(AdapterErrorKind.TIMEOUT)], model="a")
    second = MockAdapter(model="b")
    res = run(NativeAnalysisEngine([first, second], EngineConfig(retries=0), cutter=FakeCutter(100)).analyze(
        "x.mp3", duration=100, detected=DetectedContext(tempo_bpm=92)))
    payloads = to_analysis_ingest(res, {"title": "t", "identifiers": {"netease": "186016"}})
    # window 1 fell back to model b, window 2 was answered by a: one payload per producer
    assert sorted(p["producer"]["name"] for p in payloads) == ["mock:a", "mock:b"]
    for p in payloads:
        jsonschema.validate(p, schema)
        assert p["producer"]["kind"] == "model"
        assert all(c["kind"] == "inferred" for c in p["claims"])
        assert all(c["evidence"][0]["start_sec"] is not None for c in p["claims"])
    assert any(c["verification"] == "consistent" for p in payloads for c in p["claims"])   # 92 BPM matches
    again = to_analysis_ingest(res, {"title": "t", "identifiers": {"netease": "186016"}})
    assert again[0]["analysis_id"] == payloads[0]["analysis_id"]                    # idempotent id

    httpx = pytest.importorskip("httpx")
    got = {}

    def handler(request):
        got["auth"] = request.headers["authorization"]
        got["path"] = request.url.path
        return httpx.Response(200, json={"track_id": "trk_1", "analysis_id": payloads[0]["analysis_id"]})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await push_ingest(payloads, "http://brain.local/", "tok", client=c)

    assert run(go())[0]["track_id"] == "trk_1"
    assert got == {"auth": "Bearer tok", "path": "/api/music/ingest"}


# ---------------------------------------------------------------- bot drop-in (fake bot dir, fake agy)
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_rei_listen_v2_netease_and_file(tmp_path, fake_agy, monkeypatch, capsys):
    bot = tmp_path / "bot"
    bot.mkdir()
    src = tmp_path / "tone.wav"
    make_sine_wav(src, seconds=8)
    (bot / "rei_music_listen.py").write_text(textwrap.dedent(f"""
        import shutil
        MAX_SECONDS = 90
        def fetch_clip(song_id, start, seconds, dest):
            out = dest / "listen.wav"
            shutil.copyfile({str(src)!r}, out)
            return {{"song_id": song_id, "title": "T", "artists": "A", "clip_start": 30,
                     "clip_seconds": 8, "path": str(out), "seen_max": MAX_SECONDS}}
    """))
    monkeypatch.setenv("REI_BOT_DIR", str(bot))
    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("ok"))
    from music_cognition.native_analysis import rei_listen_v2

    assert rei_listen_v2.main(["--song-id", "7", "--duration", "120"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["song_id"] == 7 and out["clip_start"] == 30
    assert out["evidence"][0]["start"] == 31            # clip time 1 s -> song time 31 s
    assert "[0:31–0:33]" in out["listening_notes"]
    assert sys.modules["rei_music_listen"].MAX_SECONDS == 120   # 2-minute listens allowed

    assert rei_listen_v2.main(["--file", str(src), "--duration", "60"]) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["clip_start"] == 0 and out["evidence"][0]["start"] == 1

    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("quota"))
    assert rei_listen_v2.main(["--file", str(src)]) == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["error"] == "listen_failed" and out["error_kinds"] == ["quota"]
