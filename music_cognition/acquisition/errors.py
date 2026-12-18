"""Error taxonomy for the acquisition pipeline.

Every failure is classified as *transient* (worth retrying: network blips, timeouts,
HTTP 5xx/429) or *permanent* (retrying cannot help: unsupported codec, file too
large, copyright-blocked stream). Retry logic in :mod:`.recovery` relies on this.

Messages never contain source URLs or credentials, only a short code and detail,
so they are safe to log and to show to users.
"""
from __future__ import annotations


class AcquisitionError(Exception):
    """Base class. ``code`` is a stable machine-readable identifier."""

    code = "acquisition_failed"
    transient = False

    def __init__(self, detail: str = "", *, code: str | None = None):
        if code:
            self.code = code
        self.detail = detail
        super().__init__(f"{self.code}: {detail}" if detail else self.code)

    def to_dict(self) -> dict:
        return {"error": self.code, "detail": self.detail, "transient": self.transient}


class TransientError(AcquisitionError):
    code = "transient_failure"
    transient = True


class PermanentError(AcquisitionError):
    code = "permanent_failure"
    transient = False


class SourceUnavailable(PermanentError):
    """The source exists but serves no audio (copyright, VIP, region, deleted)."""

    code = "audio_unavailable"


class SourceTooLarge(PermanentError):
    code = "source_too_large"


class InvalidAudio(PermanentError):
    """ffprobe found no decodable audio stream."""

    code = "invalid_audio"


class DownloadFailed(TransientError):
    code = "download_failed"


class ToolTimeout(TransientError):
    code = "timeout"


class ToolMissing(PermanentError):
    code = "ffmpeg_missing"


class CacheCorrupted(TransientError):
    """A cache entry failed verification; it is evicted and rebuilt on retry."""

    code = "cache_corrupted"
