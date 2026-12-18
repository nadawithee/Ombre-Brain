"""Audio acquisition, transcoding, segmentation, caching and recovery.

Lightweight by design (stdlib + ffmpeg/ffprobe binaries): safe to run on the
low-memory VPS next to the Telegram bot. Heavy analysis (librosa, Essentia,
audio-LLMs) consumes :class:`AudioAsset` objects and may run elsewhere.
"""
from .config import AcquisitionConfig
from .errors import (
    AcquisitionError,
    InvalidAudio,
    PermanentError,
    SourceTooLarge,
    SourceUnavailable,
    TransientError,
)
from .models import AudioAsset, ProbeInfo, Segment, SourceInfo
from .pipeline import AudioPipeline
from .segment import plan_segments
from .sources import (
    AudioSource,
    HttpSource,
    ListenWindow,
    LocalFileSource,
    NeteaseSource,
    NeteaseTrack,
    TelegramFileSource,
    plan_listen_window,
)

__all__ = [
    "AcquisitionConfig", "AcquisitionError", "AudioAsset", "AudioPipeline", "AudioSource", "HttpSource",
    "InvalidAudio", "ListenWindow", "LocalFileSource", "NeteaseSource", "NeteaseTrack", "PermanentError",
    "ProbeInfo", "Segment", "SourceInfo", "SourceTooLarge", "SourceUnavailable", "TelegramFileSource",
    "TransientError", "plan_listen_window", "plan_segments",
]
