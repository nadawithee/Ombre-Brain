"""Data types returned by the acquisition pipeline.

Everything in an :class:`AudioAsset` is a **measured fact** about the file (bytes,
hashes, ffprobe output, computed time ranges). Nothing here is a model inference
or an aesthetic judgement; downstream modules must keep that distinction when they
attach their own results (see ``evidence_kind``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ProbeInfo:
    duration_seconds: float
    codec: str
    sample_rate: int
    channels: int
    bit_rate: int | None = None
    format_name: str = ""
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Segment:
    index: int
    start_seconds: float
    end_seconds: float
    # Only set when segments are exported as files (config.export_segments).
    path: Path | None = None

    @property
    def duration_seconds(self) -> float:
        return round(self.end_seconds - self.start_seconds, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "duration_seconds": self.duration_seconds,
            "path": str(self.path) if self.path else None,
        }


@dataclass(frozen=True)
class SourceInfo:
    """Where the audio came from. ``key`` identifies the source, not the content."""

    kind: str  # "file" | "http" | "telegram" | "netease" | ...
    key: str
    title: str | None = None
    artists: str | None = None
    album: str | None = None
    external_id: str | None = None
    # Restrictions reported by the source (e.g. NetEase free-trial window).
    trial_only: bool = False
    limited_by: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AudioAsset:
    """A cached, normalized piece of audio ready for analysis.

    ``content_id`` is the SHA-256 of the *original* bytes, so the same recording
    fetched from different sources (Telegram upload, NetEase, local file) maps to
    one cache entry and one long-term memory record.
    """

    content_id: str
    source: SourceInfo
    original_path: Path
    normalized_path: Path
    original_probe: ProbeInfo
    normalized_probe: ProbeInfo
    segments: tuple[Segment, ...]
    sample_rate: int
    channels: int
    truncated: bool = False
    created_at: float = 0.0
    evidence_kind: str = "measured"
    schema_version: int = SCHEMA_VERSION

    @property
    def duration_seconds(self) -> float:
        return self.normalized_probe.duration_seconds

    def identifiers(self) -> dict[str, str]:
        """Track identifiers in the Ombre Brain ingest format (``track.identifiers``)."""
        ids = {"sha256": self.content_id}
        if self.source.kind == "netease" and self.source.external_id:
            ids["netease"] = self.source.external_id
        isrc = self.original_probe.tags.get("isrc")
        if isrc:
            ids["isrc"] = isrc
        return ids

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["original_path"] = str(self.original_path)
        d["normalized_path"] = str(self.normalized_path)
        d["segments"] = [s.to_dict() for s in self.segments]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AudioAsset":
        return cls(
            content_id=d["content_id"],
            source=SourceInfo(**d["source"]),
            original_path=Path(d["original_path"]),
            normalized_path=Path(d["normalized_path"]),
            original_probe=ProbeInfo(**d["original_probe"]),
            normalized_probe=ProbeInfo(**d["normalized_probe"]),
            segments=tuple(
                Segment(
                    index=s["index"],
                    start_seconds=s["start_seconds"],
                    end_seconds=s["end_seconds"],
                    path=Path(s["path"]) if s.get("path") else None,
                )
                for s in d["segments"]
            ),
            sample_rate=d["sample_rate"],
            channels=d["channels"],
            truncated=d.get("truncated", False),
            created_at=d.get("created_at", 0.0),
            evidence_kind=d.get("evidence_kind", "measured"),
            schema_version=d.get("schema_version", SCHEMA_VERSION),
        )
