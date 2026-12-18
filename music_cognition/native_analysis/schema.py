"""Data model for native-audio analysis results.

Three layers are kept apart across the whole engine:

* ``detected``  – objective measurement (librosa / essentia / note detection). Not produced here.
* ``model_inference`` – what an audio-understanding model says it heard. Produced here.
* ``aesthetic`` – subjective evaluation by the aesthetic system. Not produced here.

Results are plain JSON-serialisable dicts via ``to_dict`` so they can be stored in any
database, and they always carry the model id/adapter so a later model swap never
requires rebuilding memory or aesthetic stores: old rows simply keep their provenance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Provenance(str, Enum):
    DETECTED = "detected"
    MODEL_INFERENCE = "model_inference"
    AESTHETIC = "aesthetic"


class EvidenceCategory(str, Enum):
    VOCALS = "vocals"
    LYRICS = "lyrics"
    INSTRUMENTATION = "instrumentation"
    TIMBRE = "timbre"
    RHYTHM = "rhythm"
    HARMONY = "harmony"
    MELODY = "melody"
    DYNAMICS = "dynamics"
    STRUCTURE = "structure"
    PRODUCTION = "production"
    MOOD = "mood"
    OTHER = "other"

    @classmethod
    def coerce(cls, value: Any) -> "EvidenceCategory":
        text = str(value or "").strip().lower()
        aliases = {
            "vocal": "vocals", "voice": "vocals", "singing": "vocals", "人声": "vocals",
            "lyric": "lyrics", "歌词": "lyrics",
            "instrument": "instrumentation", "instruments": "instrumentation", "乐器": "instrumentation",
            "tone": "timbre", "音色": "timbre",
            "tempo": "rhythm", "beat": "rhythm", "groove": "rhythm", "节奏": "rhythm",
            "chord": "harmony", "chords": "harmony", "key": "harmony", "和声": "harmony",
            "旋律": "melody", "dynamic": "dynamics", "loudness": "dynamics", "力度": "dynamics",
            "form": "structure", "section": "structure", "结构": "structure",
            "mix": "production", "mixing": "production", "混音": "production",
            "emotion": "mood", "atmosphere": "mood", "情绪": "mood", "氛围": "mood",
        }
        text = aliases.get(text, text)
        try:
            return cls(text)
        except ValueError:
            return cls.OTHER


@dataclass
class Evidence:
    """One timestamped auditory observation. Times are absolute seconds in the source audio."""

    start: float
    end: float
    category: EvidenceCategory
    observation: str
    model_confidence: float | None = None   # what the model claimed (0-1), if it said anything
    confidence: float = 0.5                 # calibrated by the validator
    flags: list[str] = field(default_factory=list)
    provenance: Provenance = Provenance.MODEL_INFERENCE

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        d["provenance"] = self.provenance.value
        d["start"] = round(self.start, 2)
        d["end"] = round(self.end, 2)
        d["confidence"] = round(self.confidence, 3)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Evidence":
        return cls(
            start=float(d["start"]), end=float(d["end"]),
            category=EvidenceCategory.coerce(d.get("category")),
            observation=str(d.get("observation", "")),
            model_confidence=d.get("model_confidence"),
            confidence=float(d.get("confidence", 0.5)),
            flags=list(d.get("flags") or []),
            provenance=Provenance(d.get("provenance", Provenance.MODEL_INFERENCE.value)),
        )


@dataclass
class DetectedContext:
    """Objective measurements supplied by the feature-extraction module (optional).

    Used only to cross-check model claims. All times are absolute seconds.
    ``silences`` are (start, end) spans with no detected musical content;
    ``note_density`` maps window start (s) -> notes per window, e.g. from whale-listen.
    """

    duration: float | None = None
    tempo_bpm: float | None = None
    has_vocals: bool | None = None
    silences: list[tuple[float, float]] = field(default_factory=list)
    note_density: dict[float, float] = field(default_factory=dict)
    density_window: float = 10.0

    @classmethod
    def from_whale_listen(cls, data: dict[str, Any], *, min_gap: float = 1.0) -> "DetectedContext":
        """Build from whale-listen (MIT, migratorywhale/whale-listen) note JSON."""
        notes = sorted(data.get("notes") or [], key=lambda n: n["start"])
        duration = data.get("duration_sec")
        silences: list[tuple[float, float]] = []
        if notes and notes[0]["start"] >= min_gap:
            silences.append((0.0, float(notes[0]["start"])))
        last_end = notes[0]["end"] if notes else 0.0
        for n in notes[1:]:
            if n["start"] - last_end >= min_gap:
                silences.append((float(last_end), float(n["start"])))
            last_end = max(last_end, n["end"])
        if notes and duration and float(duration) - last_end >= min_gap:
            silences.append((float(last_end), float(duration)))
        density: dict[float, float] = {}
        for n in notes:
            w = float(int(n["start"] // 10) * 10)
            density[w] = density.get(w, 0) + 1
        return cls(duration=float(duration) if duration else None, silences=silences,
                   note_density=density, density_window=10.0)


@dataclass
class SegmentResult:
    start: float
    end: float
    adapter: str
    model_id: str
    ok: bool
    evidence: list[Evidence] = field(default_factory=list)
    summary: str = ""
    error: str | None = None
    error_kind: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    elapsed_s: float = 0.0
    parse_mode: str = ""   # "json" | "text" | ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 2), "end": round(self.end, 2), "adapter": self.adapter,
            "model_id": self.model_id, "ok": self.ok, "summary": self.summary,
            "evidence": [e.to_dict() for e in self.evidence], "error": self.error,
            "error_kind": self.error_kind, "attempts": self.attempts,
            "elapsed_s": round(self.elapsed_s, 2), "parse_mode": self.parse_mode,
        }


@dataclass
class AnalysisResult:
    source: str
    source_duration: float | None
    analysed_start: float
    analysed_end: float
    segments: list[SegmentResult]
    schema_version: str = "1.0"
    provenance: Provenance = Provenance.MODEL_INFERENCE
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return any(s.ok for s in self.segments)

    @property
    def evidence(self) -> list[Evidence]:
        return sorted((e for s in self.segments for e in s.evidence), key=lambda e: (e.start, e.end))

    @property
    def heard_seconds(self) -> float:
        return sum(s.end - s.start for s in self.segments if s.ok)

    @property
    def models(self) -> list[str]:
        return sorted({f"{s.adapter}:{s.model_id}" for s in self.segments if s.ok})

    @property
    def overall_confidence(self) -> float:
        ev = [e for e in self.evidence if "rejected" not in e.flags]
        if not ev:
            return 0.0
        return round(sum(e.confidence for e in ev) / len(ev), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provenance": self.provenance.value,
            "label": "模型推断 / model inference — not an objective measurement",
            "source": self.source,
            "source_duration": self.source_duration,
            "analysed_start": round(self.analysed_start, 2),
            "analysed_end": round(self.analysed_end, 2),
            "heard_seconds": round(self.heard_seconds, 2),
            "ok": self.ok,
            "models": self.models,
            "overall_confidence": self.overall_confidence,
            "warnings": self.warnings,
            "segments": [s.to_dict() for s in self.segments],
            "evidence": [e.to_dict() for e in self.evidence if "rejected" not in e.flags],
        }
