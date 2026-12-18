"""Tests for music_cognition.native_analysis (agy provider for the module-9 router).

No network, no paid API, no real model: a fake ``agy`` script speaks the CLI's stream-json.
"""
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

from music_cognition.models import AnalysisRequest, ObjectiveFeatures, build_router
from music_cognition.models.errors import (AdapterTimeout, InvalidResponse, NotConfigured,
                                           PermanentError, QuotaExceeded, UnsupportedInput)
from music_cognition.models.schema import Claim, ClaimKind, Verdict, VerifiedAnalysis, VerifiedClaim
from music_cognition.native_analysis import AntigravityCliProvider, features_from_whale_listen, parse_stream
from music_cognition.native_analysis.compat import to_listen_payload
from music_cognition.native_analysis.provider import rebase_claims
from music_cognition.native_analysis.segment import FfmpegCutter, Window, plan_windows
from music_cognition.native_analysis.whale import silences_from_notes

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")


def run(coro):
    return asyncio.run(coro)


def make_sine_wav(path: Path, seconds: float = 8.0, sr: int = 22050) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr)))
                               for i in range(int(seconds * sr))))
    return path


FAKE_AGY = r'''#!{python}
import json, os, re, sys, time
mode = os.path.basename(sys.argv[0]).split("_", 1)[1]
prompt = json.loads(sys.stdin.readline())["message"]["content"]
path = re.search(r"读取音频文件 (\S+) 并真正去听", prompt).group(1)
if mode == "quota":
    sys.stderr.write("Error: RESOURCE_EXHAUSTED quota exceeded\n"); sys.exit(1)
if mode == "auth":
    sys.stderr.write("Error: please login again (oauth token expired)\n"); sys.exit(1)
if mode == "slow":
    time.sleep(5)
if mode != "deaf":
    print(json.dumps({{"step_update": {{"tool_name": "read_file", "state": "DONE", "args": {{"path": path}}}}}}))
if mode == "cant_hear":
    resp = {{"summary": "听不到", "claims": []}}
else:
    resp = {{"summary": "钢琴与女声", "claims": [
        {{"text": "女声进入", "kind": "inferred", "attribute": "vocals", "value": True,
          "start": "0:01", "end": "0:03", "evidence": "气声女声", "confidence": 0.7}},
        {{"text": "钢琴分解和弦", "kind": "inferred", "attribute": "instrument", "value": "piano",
          "start": 0, "end": 2, "confidence": 0.8}},
        {{"text": "九分钟处的吉他独奏", "kind": "inferred", "attribute": "instrument", "value": "guitar",
          "start": "9:00", "confidence": 0.9}},
        {{"text": "很温柔", "kind": "aesthetic", "start": 0}}]}}
print(json.dumps({{"event": "result", "result": {{"response": json.dumps(resp, ensure_ascii=False)}}}}))
'''


@pytest.fixture
def fake_agy(tmp_path):
    def make(mode="ok"):
        p = tmp_path / f"agy_{mode}"
        p.write_text(FAKE_AGY.format(python=sys.executable))
        p.chmod(0o755)
        return str(p)
    return make


@pytest.fixture
def wav(tmp_path):
    return make_sine_wav(tmp_path / "tone.wav")


@pytest.fixture(autouse=True)
def _agy_registered():
    # other test modules may unregister "agy" in their teardown
    from music_cognition.models import register_adapter
    register_adapter("agy", AntigravityCliProvider, replace=True)


def provider(binary, tmp_path, **kw):
    return AntigravityCliProvider(binary, "test-model", workspace_root=str(tmp_path), nice=0, **kw)


# ---------------------------------------------------------------- stream parsing
def test_parse_stream_requires_read_of_the_clip():
    other = [{"step_update": {"tool_name": "read_file", "state": "DONE", "args": {"path": "/etc/x"}}},
             {"event": "result", "result": {"response": "hi"}}]
    text, heard, err = parse_stream("\n".join(json.dumps(l) for l in other).encode(), "clip.mp3")
    assert (text, heard, err) == ("hi", False, None)
    ok = [{"step_update": {"tool_name": "read_file", "state": "DONE", "args": {"path": "/w/clip.mp3"}}},
          "not json", {"event": "result", "result": {"response": "r", "error": "boom"}}]
    raw = "\n".join(l if isinstance(l, str) else json.dumps(l) for l in ok).encode()
    assert parse_stream(raw, "clip.mp3") == ("r", True, "boom")


def test_rebase_claims_offsets_and_drops_out_of_clip_times():
    cs = [Claim("a", start_s=1, end_s=3), Claim("b", start_s=540), Claim("c"), Claim("d", start_s=5, end_s=99)]
    warns = rebase_claims(cs, 30, 10)
    assert (cs[0].start_s, cs[0].end_s) == (31, 33)
    assert cs[1].start_s is None and warns and "out_of_clip" in warns[0]
    assert cs[2].start_s is None
    assert cs[3].end_s == 40                      # clamped to clip end


# ---------------------------------------------------------------- provider
@needs_ffmpeg
def test_provider_listens_to_segment_with_absolute_times(fake_agy, tmp_path, wav):
    cleaned = []
    p = provider(fake_agy("ok"), tmp_path, cleanup=cleaned.append)
    ma = run(p.analyze(AnalysisRequest(str(wav), segment_start_s=2, segment_end_s=7)))
    vocals = next(c for c in ma.claims if c.attribute == "vocals")
    assert (vocals.start_s, vocals.end_s) == (3, 5)         # clip 0:01-0:03 + offset 2
    guitar = next(c for c in ma.claims if c.value == "guitar")
    assert guitar.start_s is None                            # 9:00 is outside a 5 s clip
    assert any(c.kind == ClaimKind.AESTHETIC for c in ma.claims)
    assert "heard 2-7s" in ma.warnings and cleaned
    assert not list(tmp_path.glob("mce_listen_*")), "workspace must be removed"


@needs_ffmpeg
@pytest.mark.parametrize("mode,exc", [("deaf", InvalidResponse), ("cant_hear", InvalidResponse),
                                      ("quota", QuotaExceeded), ("auth", PermanentError)])
def test_provider_classifies_failures(fake_agy, tmp_path, wav, mode, exc):
    with pytest.raises(exc):
        run(provider(fake_agy(mode), tmp_path).analyze(AnalysisRequest(str(wav))))


@needs_ffmpeg
def test_provider_timeout_kills_cli(fake_agy, tmp_path, wav):
    with pytest.raises(AdapterTimeout):
        run(provider(fake_agy("slow"), tmp_path, timeout_s=1).analyze(AnalysisRequest(str(wav))))


def test_provider_not_configured_and_bad_input(tmp_path, fake_agy):
    p = provider(str(tmp_path / "missing"), tmp_path)
    assert not p.is_configured()
    with pytest.raises(NotConfigured):
        run(p.analyze(AnalysisRequest(str(tmp_path / "x.mp3"))))
    with pytest.raises(UnsupportedInput):
        run(provider(fake_agy(), tmp_path).analyze(AnalysisRequest("")))


def test_provider_capabilities_are_free_and_capped():
    caps = AntigravityCliProvider("x").capabilities
    assert caps.native_audio and caps.max_duration_s == 120 and caps.cost_tier.value == "free"


@needs_ffmpeg
def test_provider_netease_via_fetcher(fake_agy, tmp_path, wav):
    seen = {}

    def fetch(song_id, start, seconds, dest):
        seen.update(song_id=song_id, start=start, seconds=seconds)
        out = Path(dest) / "listen.wav"
        shutil.copyfile(wav, out)
        return {"path": str(out), "clip_start": 0, "clip_seconds": 8, "trial_only": True}

    p = provider(fake_agy(), tmp_path, netease_fetcher=fetch)
    ma = run(p.analyze(AnalysisRequest("", source_ids={"netease_id": "186016"},
                                       segment_start_s=30, segment_end_s=150)))
    assert seen == {"song_id": 186016, "start": 30, "seconds": 120}
    assert any("trial_only" in w for w in ma.warnings)       # NetEase forced the preview window
    assert next(c for c in ma.claims if c.attribute == "vocals").start_s == 1

    def fail(*a):
        return {"error": "audio_unavailable"}

    with pytest.raises(UnsupportedInput):
        run(provider(fake_agy(), tmp_path, netease_fetcher=fail).analyze(
            AnalysisRequest("", source_ids={"netease_id": "1"})))


# ---------------------------------------------------------------- through the module-9 router
@needs_ffmpeg
def test_router_uses_agy_then_falls_back(fake_agy, tmp_path, wav, monkeypatch):
    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("ok"))
    r = build_router("agy,features_only")
    va = run(r.analyze(AnalysisRequest(str(wav), segment_start_s=0, segment_end_s=8)))
    assert va.provider == "agy" and not va.degraded
    payload = to_listen_payload(va, start=0, end=8, info={"song_id": 1})
    assert payload["listening_notes"].startswith("【模型推断")
    assert "[0:01–0:03] 人声：女声进入（听到：气声女声）" in payload["listening_notes"]
    assert "很温柔" not in payload["listening_notes"]          # aesthetic stays out of module 3

    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("quota"))
    r = build_router("agy,features_only")
    va = run(r.analyze(AnalysisRequest(str(wav), features=ObjectiveFeatures(duration_s=8, tempo_bpm=90))))
    assert va.provider == "features_only" and va.degraded
    assert va.attempts[0].error_type == "QuotaExceeded"
    failed = to_listen_payload(va, start=0, end=8, native_audio=False)
    assert failed["error"] == "listen_failed" and "does not listen" in failed["error_detail"]


def test_contradicted_claims_are_marked():
    va = VerifiedAnalysis("agy", "m", [
        VerifiedClaim(Claim("约 95 BPM", attribute="tempo", start_s=0, end_s=5), Verdict.CONTRADICTED, 0.1),
        VerifiedClaim(Claim("钢琴", attribute="instrument"), Verdict.UNVERIFIABLE, 0.3)],
        hallucination_rate=1.0, overall_confidence=0.2, degraded=False)
    notes = to_listen_payload(va, start=0, end=60)["listening_notes"]
    assert "（与客观检测矛盾，可能是幻觉）" in notes and "[时间不明] 乐器：钢琴（不确定）" in notes


# ---------------------------------------------------------------- bot entry point
@needs_ffmpeg
def test_rei_listen_v2_song_id_file_and_failure(tmp_path, fake_agy, wav, monkeypatch, capsys):
    bot = tmp_path / "bot"
    bot.mkdir()
    (bot / "rei_music_listen.py").write_text(textwrap.dedent(f"""
        import shutil
        MAX_SECONDS = 90
        def fetch_clip(song_id, start, seconds, dest):
            out = dest / "listen.wav"
            shutil.copyfile({str(wav)!r}, out)
            return {{"song_id": song_id, "title": "T", "clip_start": start, "clip_seconds": 8, "path": str(out)}}
    """))
    monkeypatch.setenv("REI_BOT_DIR", str(bot))
    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("ok"))
    monkeypatch.delenv("MUSIC_MODEL_CHAIN", raising=False)
    from music_cognition.native_analysis import rei_listen_v2

    def last_json():
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert rei_listen_v2.main(["--song-id", "7", "--start", "30", "--duration", "300"]) == 0
    out = last_json()
    assert out["song_id"] == 7 and out["clip_start"] == 30 and out["clip_seconds"] == 8
    assert "[0:31–0:33]" in out["listening_notes"]
    assert sys.modules["rei_music_listen"].MAX_SECONDS == 120   # 2-minute listens allowed

    assert rei_listen_v2.main(["--file", str(wav)]) == 0
    out = last_json()
    assert out["clip_start"] == 0 and "[0:01–0:03]" in out["listening_notes"]

    monkeypatch.setenv("REI_GEMINI_BIN", fake_agy("quota"))
    assert rei_listen_v2.main(["--file", str(wav)]) == 1
    out = last_json()
    assert out["error"] == "listen_failed" and out["attempts"][0]["error_type"] == "QuotaExceeded"


# ---------------------------------------------------------------- segments and whale-listen
def test_plan_windows():
    assert plan_windows(0, 50, 60) == [Window(0, 50)]
    ws = plan_windows(0, 120, 60, overlap=2)
    assert ws[0] == Window(0, 60) and ws[1].start == 58 and ws[-1].end == 120
    assert plan_windows(10, 10, 60) == []
    with pytest.raises(ValueError):
        plan_windows(0, 10, 2, overlap=2)


@needs_ffmpeg
def test_ffmpeg_cutter(tmp_path, wav):
    cutter = FfmpegCutter()
    assert abs(run(cutter.duration(str(wav))) - 8) < 0.2
    assert run(cutter.cut(str(wav), Window(1, 4), tmp_path)).stat().st_size > 1000


def test_whale_listen_features():
    data = {"duration_sec": 10, "notes": [{"start": 2.0, "end": 3.0}, {"start": 3.1, "end": 4.0},
                                          {"start": 8.0, "end": 9.0}]}
    assert silences_from_notes(data["notes"], 10) == [(0.0, 2.0), (4.0, 8.0), (9.0, 10.0)]
    f = features_from_whale_listen(data)
    assert f.duration_s == 10 and f.onsets_s == [2.0, 3.1, 8.0] and f.source == "whale-listen"
    assert f.rms[0] == 0.0 and f.rms[5] == 1.0 and f.rms[12] == 0.0 and f.rms_hop_s == 0.5
