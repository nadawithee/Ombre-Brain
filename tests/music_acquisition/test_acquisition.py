"""Tests for music_cognition.acquisition. Needs ffmpeg/ffprobe on PATH (skipped otherwise)."""
from __future__ import annotations

import http.server
import json
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from music_cognition.acquisition import (
    AcquisitionConfig,
    AudioPipeline,
    HttpSource,
    InvalidAudio,
    LocalFileSource,
    NeteaseSource,
    NeteaseTrack,
    SourceTooLarge,
    SourceUnavailable,
    plan_listen_window,
    plan_segments,
)
from music_cognition.acquisition.errors import DownloadFailed, PermanentError, TransientError
from music_cognition.acquisition.recovery import JobJournal, retry

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")


def make_tone(path: Path, seconds: float, freq: int = 440, rate: int = 44100, channels: int = 2) -> Path:
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"sine=frequency={freq}:sample_rate={rate}:duration={seconds}",
         "-ac", str(channels), str(path)],
        check=True,
    )
    return path


def cfg_for(tmp_path: Path, **kw) -> AcquisitionConfig:
    base = dict(cache_dir=tmp_path / "cache", max_attempts=3, backoff_base_seconds=0, segment_seconds=10,
                segment_overlap_seconds=1, min_segment_seconds=3)
    base.update(kw)
    return AcquisitionConfig(**base)


def no_sleep(_):
    return None


# --------------------------------------------------------------------------- pure logic
class TestPlanSegments:
    def test_short_audio_single_segment(self):
        segs = plan_segments(7.5, 30, 2, 5)
        assert [(s.start_seconds, s.end_seconds) for s in segs] == [(0, 7.5)]

    def test_overlap_and_coverage(self):
        segs = plan_segments(65, 30, 2, 5)
        assert [(s.start_seconds, s.end_seconds) for s in segs] == [(0, 30), (28, 58), (56, 65)]
        assert segs[0].end_seconds > segs[1].start_seconds  # overlap
        assert segs[-1].end_seconds == 65

    def test_tiny_tail_is_merged(self):
        segs = plan_segments(60, 30, 2, 5)  # tail 56..60 = 4 s < 5
        assert segs[-1].end_seconds == 60
        assert all(s.duration_seconds >= 5 for s in segs)

    def test_zero_duration(self):
        assert plan_segments(0, 30) == []

    def test_bad_overlap(self):
        with pytest.raises(ValueError):
            plan_segments(10, 5, 5)


class TestListenWindow:
    def track(self, **kw):
        return NeteaseTrack(song_id=1, url="x", duration_seconds=kw.pop("duration", 240), **kw)

    def test_default_is_two_minutes(self):
        w = plan_listen_window(self.track())
        assert w.seconds == 120 and w.start == 0 and not w.trial_only

    def test_clamped_to_three_minutes(self):
        assert plan_listen_window(self.track(duration=400), seconds=999).seconds == 180
        assert plan_listen_window(self.track(), seconds=3).seconds == 10

    def test_late_start_slides_back_to_keep_full_window(self):
        w = plan_listen_window(self.track(duration=200), start=150)
        assert w.start == 80 and w.seconds == 120

    def test_song_shorter_than_window(self):
        w = plan_listen_window(self.track(duration=95))
        assert w.seconds == 95 and w.limited_by == "song_end"

    def test_free_trial_reports_limit(self):
        w = plan_listen_window(self.track(trial_start=30, trial_end=60), start=40)
        assert w.trial_only and w.start == 0 and w.seconds == 30 and w.limited_by == "netease_free_trial"


class TestRetry:
    def test_retries_transient_then_succeeds(self):
        calls = []

        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise DownloadFailed("blip")
            return "ok"

        assert retry(fn, attempts=4, sleep=no_sleep) == "ok"
        assert len(calls) == 3

    def test_permanent_is_not_retried(self):
        calls = []

        def fn():
            calls.append(1)
            raise SourceUnavailable("gone")

        with pytest.raises(SourceUnavailable):
            retry(fn, attempts=4, sleep=no_sleep)
        assert len(calls) == 1

    def test_oserror_counts_as_transient_and_is_reraised_wrapped(self):
        def fn():
            raise ConnectionResetError()

        with pytest.raises(TransientError):
            retry(fn, attempts=2, sleep=no_sleep)


def test_config_from_env(tmp_path):
    cfg = AcquisitionConfig.from_env({"OMBRE_AUDIO_SAMPLE_RATE": "16000", "OMBRE_AUDIO_EXPORT_SEGMENTS": "true",
                                      "OMBRE_AUDIO_CACHE_DIR": str(tmp_path)})
    assert cfg.sample_rate == 16000 and cfg.export_segments is True and cfg.cache_dir == tmp_path


# --------------------------------------------------------------------------- pipeline
@needs_ffmpeg
class TestPipeline:
    def test_local_file_end_to_end(self, tmp_path):
        src = make_tone(tmp_path / "tone.mp3", 25)
        pipe = AudioPipeline(cfg_for(tmp_path, export_segments=True), sleep=no_sleep)
        stages = []
        asset = pipe.acquire(LocalFileSource(src), progress=lambda s, f: stages.append(s))
        assert asset.normalized_path.is_file()
        assert asset.normalized_probe.sample_rate == 22050 and asset.normalized_probe.channels == 1
        assert abs(asset.duration_seconds - 25) < 0.2
        assert asset.original_probe.channels == 2
        assert [s.start_seconds for s in asset.segments] == [0, 9, 18]
        assert all(s.path and s.path.is_file() for s in asset.segments)
        assert asset.evidence_kind == "measured"
        assert asset.identifiers() == {"sha256": asset.content_id}
        assert stages[0] == "fetching" and stages[-1] == "done"
        # no journal or staging left behind
        assert not list(pipe.cache.jobs_dir.iterdir())
        assert not list(pipe.cache.staging.iterdir())

    def test_cache_hit_by_key_and_by_content(self, tmp_path):
        src = make_tone(tmp_path / "a.wav", 5)
        copy = tmp_path / "b.wav"
        shutil.copyfile(src, copy)
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        first = pipe.acquire(LocalFileSource(src))
        stages = []
        again = pipe.acquire(LocalFileSource(src), progress=lambda s, f: stages.append(s))
        assert stages == ["cached"] and again.content_id == first.content_id
        dup = pipe.acquire(LocalFileSource(copy))  # same bytes, different source
        assert dup.content_id == first.content_id
        assert len(list((pipe.cache.root / "objects").rglob("manifest.json"))) == 1

    def test_long_input_truncated(self, tmp_path):
        src = make_tone(tmp_path / "long.wav", 12, channels=1)
        pipe = AudioPipeline(cfg_for(tmp_path, max_duration_seconds=5), sleep=no_sleep)
        asset = pipe.acquire(LocalFileSource(src))
        assert asset.truncated and abs(asset.duration_seconds - 5) < 0.1

    def test_invalid_audio_is_permanent(self, tmp_path):
        bad = tmp_path / "bad.mp3"
        bad.write_bytes(b"not audio at all" * 100)
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        with pytest.raises(InvalidAudio):
            pipe.acquire(LocalFileSource(bad))
        # permanent failures are journaled but not offered for resume
        assert pipe.journal.pending() == []
        assert len(pipe.journal.pending(include_permanent_failures=True)) == 1

    def test_too_large(self, tmp_path):
        src = make_tone(tmp_path / "t.wav", 3)
        pipe = AudioPipeline(cfg_for(tmp_path, max_source_bytes=1000), sleep=no_sleep)
        with pytest.raises(SourceTooLarge):
            pipe.acquire(LocalFileSource(src))

    def test_resume_after_crash_between_stages(self, tmp_path):
        src = make_tone(tmp_path / "t.wav", 6)
        cfg = cfg_for(tmp_path)
        pipe = AudioPipeline(cfg, sleep=no_sleep)
        source = LocalFileSource(src)
        # Simulate a crash right after normalize: journal says "normalized", no manifest.
        boom = RuntimeError("killed")
        real_advance = pipe.journal.advance

        def advance(rec, stage, **kw):
            real_advance(rec, stage, **kw)
            if stage == "normalized":
                raise boom

        pipe.journal.advance = advance
        with pytest.raises(RuntimeError):
            pipe.acquire(source, job_id="job1")
        pipe.journal.advance = real_advance
        normalized = next((pipe.cache.root / "objects").rglob("normalized.wav"))
        mtime = normalized.stat().st_mtime_ns

        fresh = AudioPipeline(cfg, sleep=no_sleep)  # new process
        pending = fresh.journal.pending()
        assert [r.job_id for r in pending] == ["job1"] and pending[0].stage == "normalized"
        [(job_id, asset)] = fresh.resume_pending()
        assert job_id == "job1" and asset.normalized_path == normalized
        assert normalized.stat().st_mtime_ns == mtime  # normalize was not redone
        assert fresh.journal.pending() == []

    def test_gc_evicts_lru_and_incomplete(self, tmp_path):
        pipe = AudioPipeline(cfg_for(tmp_path, cache_max_bytes=0), sleep=no_sleep)
        a = pipe.acquire(LocalFileSource(make_tone(tmp_path / "a.wav", 3, freq=300)))
        pipe.cache.max_bytes = 10**12
        b = pipe.acquire(LocalFileSource(make_tone(tmp_path / "b.wav", 3, freq=500)))
        half = pipe.cache.object_dir("f" * 64)
        half.mkdir(parents=True)
        (half / "original.wav").write_bytes(b"x")
        pipe.cache.max_bytes = 1
        res = pipe.cache.gc(stale_seconds=0, keep={b.content_id})
        assert res["removed_incomplete"] == 1
        assert pipe.get(a.content_id) is None and pipe.get(b.content_id) is not None

    def test_corrupt_cache_entry_is_rebuilt(self, tmp_path):
        src = make_tone(tmp_path / "t.wav", 4)
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        asset = pipe.acquire(LocalFileSource(src))
        asset.normalized_path.unlink()
        again = pipe.acquire(LocalFileSource(src))
        assert again.normalized_path.is_file()


# --------------------------------------------------------------------------- remote sources
class _Handler(http.server.SimpleHTTPRequestHandler):
    fail_first = {"n": 0}

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/flaky") and self.fail_first["n"] > 0:
            self.fail_first["n"] -= 1
            self.send_error(503)
            return
        if self.path.startswith("/missing"):
            self.send_error(404)
            return
        self.path = "/tone.mp3"
        return super().do_GET()


@pytest.fixture
def http_root(tmp_path):
    if not HAVE_FFMPEG:
        pytest.skip("ffmpeg not installed")
    root = tmp_path / "www"
    root.mkdir()
    make_tone(root / "tone.mp3", 150)

    def handler(*a, **kw):
        return _Handler(*a, directory=str(root), **kw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@needs_ffmpeg
class TestRemote:
    def test_http_retry_on_503(self, tmp_path, http_root):
        _Handler.fail_first["n"] = 2
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        asset = pipe.acquire(HttpSource(http_root + "/flaky.mp3?sig=SECRET"))
        assert asset.source.kind == "http" and "SECRET" not in json.dumps(asset.to_dict())

    def test_http_404_permanent(self, tmp_path, http_root):
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        with pytest.raises(SourceUnavailable):
            pipe.acquire(HttpSource(http_root + "/missing.mp3"))

    def test_netease_two_minute_window(self, tmp_path, http_root):
        calls = []

        def resolver(song_id):
            calls.append(song_id)
            return NeteaseTrack(song_id=song_id, url=http_root + "/song.mp3?token=SECRET", title="T",
                                artists="A", duration_seconds=150)

        pipe = AudioPipeline(cfg_for(tmp_path, segment_seconds=30, segment_overlap_seconds=0), sleep=no_sleep)
        asset = pipe.acquire(NeteaseSource(42, resolver))
        assert 118 <= asset.duration_seconds <= 121  # two minutes, not one
        assert asset.source.trial_only is False and asset.source.external_id == "42"
        assert asset.identifiers()["netease"] == "42"
        assert "SECRET" not in json.dumps(asset.to_dict())
        # second request for the same window is a cache hit without resolving again
        pipe.acquire(NeteaseSource(42, resolver))
        assert calls == [42]

    def test_netease_unavailable(self, tmp_path):
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        with pytest.raises(SourceUnavailable):
            pipe.acquire(NeteaseSource(1, lambda sid: NeteaseTrack(song_id=sid, url=None)))

    def test_netease_resume_needs_resolver(self, tmp_path):
        journal = JobJournal(tmp_path / "cache" / "jobs")
        journal.create({"kind": "netease", "song_id": 5, "start": 0, "seconds": None}, job_id="n1")
        pipe = AudioPipeline(cfg_for(tmp_path), sleep=no_sleep)
        [(job, err)] = pipe.resume_pending()
        assert job == "n1" and isinstance(err, PermanentError)
