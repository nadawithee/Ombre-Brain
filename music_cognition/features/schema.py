"""Data model for objective feature reports.

Everything in a :class:`FeatureReport` is a *measurement* computed directly
from the audio signal by a deterministic DSP algorithm. It is tagged with
``provenance = "detected"`` (实际检测结果) so that downstream consumers can keep
it apart from ``inferred`` (模型推断, e.g. an audio-LLM's description) and
``aesthetic`` (主观审美评价) data.

``confidence`` fields are *algorithmic* confidences (e.g. how clearly one key
profile beats the others). They are not probabilities produced by a language
model, and they say nothing about whether the music is good.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SCHEMA_ID = "ombre.music.features/v1"
PROVENANCE = "detected"
PROVENANCE_LABEL = "实际检测结果"
ENGINE_VERSION = "0.1.0"


@dataclass
class Measurement:
    """A single scalar (or small vector) measurement."""

    value: Any
    unit: str
    method: str
    confidence: Optional[float] = None
    alternatives: Optional[list] = None
    notes: Optional[str] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Section:
    start: float
    end: float
    label: str
    mean_rms_db: float
    mean_centroid_hz: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Event:
    """A timestamped observation, usable as auditory evidence (听觉证据)."""

    type: str
    start: float
    end: Optional[float] = None
    value: Optional[float] = None
    unit: Optional[str] = None
    detail: Optional[str] = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class FeatureReport:
    source: dict
    params: dict
    extractors: dict
    global_features: dict = field(default_factory=dict)  # name -> Measurement
    cross_checks: dict = field(default_factory=dict)
    beats: list = field(default_factory=list)
    onsets: list = field(default_factory=list)
    sections: list = field(default_factory=list)  # list[Section]
    events: list = field(default_factory=list)  # list[Event]
    timeline: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    notes: Optional[dict] = None  # basic-pitch transcription, see notes.py
    artifacts: list = field(default_factory=list)  # e.g. spectrogram PNG
    elapsed_s: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA_ID,
            "provenance": PROVENANCE,
            "provenance_label": PROVENANCE_LABEL,
            "engine_version": ENGINE_VERSION,
            "source": self.source,
            "params": self.params,
            "extractors": self.extractors,
            "global": {k: v.to_dict() for k, v in self.global_features.items()},
            "cross_checks": self.cross_checks,
            "beats": self.beats,
            "onsets": self.onsets,
            "sections": [s.to_dict() for s in self.sections],
            "events": [e.to_dict() for e in self.events],
            "timeline": self.timeline,
            "warnings": self.warnings,
            "notes": self.notes,
            "artifacts": self.artifacts,
            "elapsed_s": self.elapsed_s,
        }

    # Convenience for prompts / Telegram: a compact human-readable summary.
    def summary_lines(self) -> list:
        g = self.global_features
        out = [f"[{PROVENANCE_LABEL}] 时长 {self.source.get('analyzed_duration_s', 0):.1f}s"]

        def fmt(name, label, digits=1):
            m = g.get(name)
            if m is None or m.value is None:
                return
            val = m.value
            if isinstance(val, float):
                val = round(val, digits)
            conf = f"，置信度 {m.confidence:.2f}" if m.confidence is not None else ""
            out.append(f"{label}: {val} {m.unit}{conf}".replace("  ", " "))

        fmt("tempo", "速度")
        fmt("key", "调性")
        fmt("integrated_loudness", "整体响度")
        fmt("loudness_range", "响度范围")
        fmt("dynamic_range", "动态范围")
        fmt("spectral_centroid_mean", "频谱质心", 0)
        fmt("onset_rate", "起音密度", 2)
        fmt("harmonic_ratio", "谐波能量占比", 2)
        if self.notes and self.notes.get("analysis"):
            a = self.notes["analysis"]
            if a.get("total_notes"):
                pr = a.get("pitch_range", {})
                out.append(f"音符转写: {a['total_notes']} 个音符，{a['notes_per_second']}/s，"
                           f"音域 {pr.get('low')}–{pr.get('high')}")
        if self.sections:
            labels = "".join(s.label for s in self.sections)
            out.append(f"段落结构: {labels}（{len(self.sections)} 段）")
        for k, v in self.cross_checks.items():
            out.append(f"交叉校验 {k}: {v.get('agreement')}")
        return out
