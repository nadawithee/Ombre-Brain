"""Configuration for the acquisition pipeline.

Defaults are tuned for a 1 vCPU / 2 GB VPS: everything streams through ffmpeg
subprocesses (no audio is ever loaded fully into Python memory), the cache is
size-capped, and only one ffmpeg runs at a time unless configured otherwise.

All values can be overridden with ``OMBRE_AUDIO_*`` environment variables, see
:meth:`AcquisitionConfig.from_env`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class AcquisitionConfig:
    cache_dir: Path = Path("./data/audio_cache")
    # Hard cap on the whole cache; least-recently-used assets are evicted beyond it.
    cache_max_bytes: int = 2 * 1024**3
    # Refuse sources larger than this (Telegram bot API itself caps downloads at 20 MB).
    max_source_bytes: int = 200 * 1024**2
    # Longer inputs are truncated to this many seconds during normalization.
    max_duration_seconds: float = 20 * 60

    # Canonical analysis format: mono PCM WAV. 22.05 kHz covers librosa defaults and
    # is a good compromise for Essentia; downstream can resample cheaply.
    sample_rate: int = 22050
    channels: int = 1

    # Segmentation for models with per-request audio limits.
    segment_seconds: float = 30.0
    segment_overlap_seconds: float = 2.0
    # A trailing segment shorter than this is merged into the previous one.
    min_segment_seconds: float = 5.0
    # Write compressed segment files (for model upload) in addition to time ranges.
    export_segments: bool = False
    segment_format: str = "mp3"
    segment_bitrate: str = "128k"

    # Retry / recovery.
    max_attempts: int = 4
    backoff_base_seconds: float = 1.0
    backoff_max_seconds: float = 30.0
    download_timeout_seconds: float = 120.0
    ffmpeg_timeout_seconds: float = 300.0

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    # ffmpeg threads; keep at 1 on a single-core VPS.
    ffmpeg_threads: int = 1

    _ENV_PREFIX = "OMBRE_AUDIO_"

    @classmethod
    def from_env(cls, environ: dict | None = None, **overrides) -> "AcquisitionConfig":
        env = os.environ if environ is None else environ
        values: dict = {}
        for f in fields(cls):
            if f.name.startswith("_"):
                continue
            raw = env.get(cls._ENV_PREFIX + f.name.upper())
            if raw is None or raw == "":
                continue
            default = f.default
            if isinstance(default, bool):
                values[f.name] = raw.strip().lower() in {"1", "true", "yes", "on"}
            elif isinstance(default, int):
                values[f.name] = int(raw)
            elif isinstance(default, float):
                values[f.name] = float(raw)
            elif isinstance(default, Path):
                values[f.name] = Path(raw)
            else:
                values[f.name] = raw
        values.update(overrides)
        return cls(**values)

    def __post_init__(self):
        object.__setattr__(self, "cache_dir", Path(self.cache_dir))
        if self.segment_overlap_seconds >= self.segment_seconds:
            raise ValueError("segment_overlap_seconds must be smaller than segment_seconds")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
