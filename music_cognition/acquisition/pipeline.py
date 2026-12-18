"""The acquisition pipeline: fetch -> hash -> normalize -> segment -> cache.

Usage::

    from music_cognition.acquisition import AudioPipeline, AcquisitionConfig, LocalFileSource

    pipe = AudioPipeline(AcquisitionConfig.from_env())
    asset = pipe.acquire(LocalFileSource("song.flac"))
    asset.normalized_path   # mono 22.05 kHz WAV for librosa / Essentia
    asset.segments          # time ranges (and files, if export_segments) for model upload
    asset.content_id        # sha256 of the original bytes: the key for every other store

Each stage is idempotent and its output is written atomically, so a crashed job
resumes from whatever finished last (:meth:`AudioPipeline.resume_pending`).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from . import ffmpeg
from .cache import AudioCache, sha256_file
from .config import AcquisitionConfig
from .errors import AcquisitionError, CacheCorrupted, InvalidAudio, SourceTooLarge
from .models import AudioAsset, ProbeInfo, Segment, SourceInfo
from .recovery import JobJournal, JobRecord, retry
from .segment import plan_segments
from .sources import AudioSource, NeteaseResolver, source_from_description

log = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]

# One heavy ffmpeg at a time per process: the VPS has a single core.
_FFMPEG_SLOT = threading.BoundedSemaphore(int(os.environ.get("OMBRE_AUDIO_FFMPEG_PARALLEL", "1")))


class AudioPipeline:
    def __init__(self, cfg: AcquisitionConfig | None = None, *, netease_resolver: NeteaseResolver | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg or AcquisitionConfig.from_env()
        self.cache = AudioCache(self.cfg.cache_dir, self.cfg.cache_max_bytes)
        self.journal = JobJournal(self.cache.jobs_dir)
        self.netease_resolver = netease_resolver
        self._sleep = sleep

    # ------------------------------------------------------------------ API
    def acquire(self, source: AudioSource, *, job_id: str | None = None,
                progress: ProgressCallback | None = None, use_cache: bool = True) -> AudioAsset:
        progress = progress or (lambda stage, frac: None)
        if use_cache:
            hit = self.cache.lookup_key(source.key)
            if hit is not None:
                progress("cached", 1.0)
                return hit
        rec = self.journal.get(job_id) if job_id else None
        if rec is None:
            rec = self.journal.create(source.describe(), job_id=job_id)
        return self._run(rec, source, progress)

    async def acquire_async(self, source: AudioSource, **kw) -> AudioAsset:
        """Non-blocking wrapper for asyncio callers such as the Telegram bot."""
        return await asyncio.to_thread(self.acquire, source, **kw)

    def get(self, content_id: str) -> AudioAsset | None:
        return self.cache.get(content_id)

    def resume_pending(self) -> list[tuple[str, AudioAsset | AcquisitionError]]:
        """Finish every job a previous process left behind. Call at startup."""
        results: list[tuple[str, AudioAsset | AcquisitionError]] = []
        for rec in self.journal.pending():
            try:
                src = source_from_description(rec.source, netease_resolver=self.netease_resolver)
                results.append((rec.job_id, self._run(rec, src, lambda *_: None)))
            except AcquisitionError as exc:
                log.warning("resume %s failed: %s", rec.job_id, exc.code)
                results.append((rec.job_id, exc))
        return results

    def gc(self) -> dict[str, int]:
        return self.cache.gc()

    # ------------------------------------------------------------ internals
    def _retry(self, fn, what: str, rec: JobRecord):
        def on_retry(attempt: int, err: AcquisitionError):
            rec.attempts += 1
            log.info("%s %s attempt %d failed (%s); retrying", rec.job_id, what, attempt, err.code)

        return retry(fn, attempts=self.cfg.max_attempts, base=self.cfg.backoff_base_seconds,
                     cap=self.cfg.backoff_max_seconds, sleep=self._sleep, on_retry=on_retry)

    def _run(self, rec: JobRecord, source: AudioSource, progress: ProgressCallback) -> AudioAsset:
        staging = self.cache.staging / rec.job_id
        try:
            asset = self._stages(rec, source, staging, progress)
        except AcquisitionError as exc:
            self.journal.fail(rec, exc)
            if not exc.transient:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        self.journal.finish(rec)
        shutil.rmtree(staging, ignore_errors=True)
        progress("done", 1.0)
        return asset

    def _stages(self, rec: JobRecord, source: AudioSource, staging: Path, progress: ProgressCallback) -> AudioAsset:
        cfg = self.cfg
        # 1. fetch (skipped if a previous attempt already staged the bytes) ----
        info_path = staging / "source_info.json"
        originals = [p for p in staging.glob("original*") if not p.name.startswith(".")] if staging.is_dir() else []
        if originals and info_path.is_file():
            original = originals[0]
            source_info = SourceInfo(**json.loads(info_path.read_text(encoding="utf-8")))
        else:
            progress("fetching", 0.05)

            def _fetch():
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir(parents=True)
                return source.fetch(staging, cfg)

            original, source_info = self._retry(_fetch, "fetch", rec)
            if original.stat().st_size > cfg.max_source_bytes:
                raise SourceTooLarge(f"{original.stat().st_size} bytes")
            info_path.write_text(json.dumps(asdict(source_info), ensure_ascii=False), encoding="utf-8")
        content_id = rec.content_id or sha256_file(original)
        self.journal.advance(rec, "fetched", content_id=content_id)

        # 2. dedupe: identical bytes from another source are already cached ---
        existing = self.cache.get(content_id)
        if existing is not None:
            self.cache.link_key(source.key, content_id)
            return existing

        with self.cache.lock(content_id):
            existing = self.cache.get(content_id)
            if existing is not None:
                self.cache.link_key(source.key, content_id)
                return existing
            obj = self.cache.object_dir(content_id)
            obj.mkdir(parents=True, exist_ok=True)
            stored = obj / f"original{original.suffix}"
            if not stored.is_file() or stored.stat().st_size != original.stat().st_size:
                shutil.copyfile(original, stored.with_name(".original.tmp"))
                os.replace(stored.with_name(".original.tmp"), stored)

            # 3. probe + normalize --------------------------------------------
            progress("probing", 0.2)
            original_probe = ffmpeg.probe(stored, cfg)
            normalized = obj / "normalized.wav"
            truncated = original_probe.duration_seconds > cfg.max_duration_seconds
            norm_probe = self._probe_if_valid(normalized, original_probe)
            if norm_probe is None:
                progress("normalizing", 0.3)
                with _FFMPEG_SLOT:
                    self._retry(lambda: ffmpeg.normalize(stored, normalized, cfg), "normalize", rec)
                norm_probe = ffmpeg.probe(normalized, cfg)
                if norm_probe.sample_rate != cfg.sample_rate or norm_probe.channels != cfg.channels:
                    normalized.unlink(missing_ok=True)
                    raise CacheCorrupted("normalized output has wrong format")
            self.journal.advance(rec, "normalized")

            # 4. segment ------------------------------------------------------
            progress("segmenting", 0.7)
            plan = plan_segments(norm_probe.duration_seconds, cfg.segment_seconds,
                                 cfg.segment_overlap_seconds, cfg.min_segment_seconds)
            segments = self._export_segments(normalized, obj / "segments", plan, rec) if cfg.export_segments else plan
            self.journal.advance(rec, "segmented")

            asset = AudioAsset(
                content_id=content_id, source=source_info, original_path=stored, normalized_path=normalized,
                original_probe=original_probe, normalized_probe=norm_probe, segments=tuple(segments),
                sample_rate=cfg.sample_rate, channels=cfg.channels, truncated=truncated, created_at=time.time(),
            )
            self.cache.commit(asset)
            self.cache.link_key(source.key, content_id)
            self.journal.advance(rec, "done")

        if self.cache.max_bytes:
            try:
                self.cache.gc(keep={content_id})
            except OSError as exc:  # housekeeping must never fail a job
                log.warning("cache gc failed: %s", exc)
        return asset

    def _probe_if_valid(self, normalized: Path, original: ProbeInfo) -> ProbeInfo | None:
        """Reuse a normalized file left by a crashed run if it is complete."""
        if not normalized.is_file():
            return None
        try:
            p = ffmpeg.probe(normalized, self.cfg)
        except InvalidAudio:
            normalized.unlink(missing_ok=True)
            return None
        expected = min(original.duration_seconds, self.cfg.max_duration_seconds)
        if p.sample_rate != self.cfg.sample_rate or abs(p.duration_seconds - expected) > 1.0:
            normalized.unlink(missing_ok=True)
            return None
        return p

    def _export_segments(self, normalized: Path, seg_dir: Path, plan: list[Segment], rec: JobRecord) -> list[Segment]:
        out = []
        ext = self.cfg.segment_format
        for seg in plan:
            dest = seg_dir / f"{seg.index:03d}.{ext}"
            if not (dest.is_file() and dest.stat().st_size > 0):
                with _FFMPEG_SLOT:
                    self._retry(lambda s=seg, d=dest: ffmpeg.cut(normalized, d, s.start_seconds,
                                                                 s.duration_seconds, self.cfg), "segment", rec)
            out.append(Segment(seg.index, seg.start_seconds, seg.end_seconds, dest))
        return out
