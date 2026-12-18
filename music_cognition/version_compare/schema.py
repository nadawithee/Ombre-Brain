"""
Data model for version comparison reports.
版本比较报告的数据结构。

Every statement the engine makes lives in exactly one of three layers:
引擎给出的每一条结论都只属于以下三层之一：

  detected   实测结果  — numbers computed directly from the audio signal
                         (signal processing, deterministic, reproducible).
  inferred   模型推断  — interpretations of the measurements, produced by
                         transparent rules or by an audio-understanding model.
                         Always carries evidence ids + alternative explanations.
  subjective 主观评价  — aesthetic judgements from a named judge (e.g. the
                         Ombre aesthetic system). Never produced by default.

Findings reference each other by id so a reader (or a hallucination check)
can trace every inference back to the measurements it rests on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

ENGINE_VERSION = "version_compare/0.1.0"
FEATURE_VERSION = "vcfeat/1"  # bump when feature extraction changes

Layer = Literal["detected", "inferred", "subjective"]
LAYERS: tuple[str, ...] = ("detected", "inferred", "subjective")


@dataclass
class TimeSpan:
    """Time range in seconds. ref = reference recording, cand = candidate."""

    ref_start_s: Optional[float] = None
    ref_end_s: Optional[float] = None
    cand_start_s: Optional[float] = None
    cand_end_s: Optional[float] = None

    def is_empty(self) -> bool:
        return all(v is None for v in asdict(self).values())


@dataclass
class Finding:
    id: str
    layer: Layer
    kind: str                     # machine key, e.g. "tempo.global_ratio"
    label: str                    # short human-readable sentence (zh)
    value: Any = None             # number / dict / list
    unit: Optional[str] = None
    confidence: Optional[float] = None   # 0..1, None = not applicable
    span: TimeSpan = field(default_factory=TimeSpan)
    source: str = ENGINE_VERSION  # "version_compare/0.1.0", "rules/v1", "model:gemini-x", "judge:ombre-aesthetic/2" ...
    evidence: list[str] = field(default_factory=list)       # ids of findings this rests on
    alternatives: list[str] = field(default_factory=list)   # other plausible explanations
    method: Optional[str] = None  # how it was computed (detected layer)
    flags: list[str] = field(default_factory=list)          # e.g. "contradicts_measurement"

    def __post_init__(self) -> None:
        if self.layer not in LAYERS:
            raise ValueError(f"unknown layer {self.layer!r}")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence out of range: {self.confidence}")
        if self.layer == "inferred" and not self.evidence:
            # An inference with nothing behind it is exactly what we want to avoid.
            self.flags.append("no_evidence")

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.span.is_empty():
            d.pop("span")
        return d


@dataclass
class RecordingInfo:
    recording_id: str             # sha256 of decoded-source file (or caller supplied)
    title: Optional[str] = None
    performer: Optional[str] = None
    source_uri: Optional[str] = None
    duration_s: float = 0.0
    sample_rate: int = 22050


@dataclass
class ComparisonReport:
    reference: RecordingInfo
    candidate: RecordingInfo
    findings: list[Finding] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)   # per-segment table (detected)
    engine_version: str = ENGINE_VERSION
    feature_version: str = FEATURE_VERSION
    params: dict = field(default_factory=dict)
    alignment: Optional[dict] = None   # {"frame_rate": fps, "ref_frames": [...], "cand_frames": [...]}

    def layer(self, name: str) -> list[Finding]:
        return [f for f in self.findings if f.layer == name]

    def get(self, finding_id: str) -> Optional[Finding]:
        for f in self.findings:
            if f.id == finding_id:
                return f
        return None

    def by_kind(self, kind: str) -> Optional[Finding]:
        for f in self.findings:
            if f.kind == kind:
                return f
        return None

    def to_dict(self, include_alignment: bool = False) -> dict:
        out = {
            "engine_version": self.engine_version,
            "feature_version": self.feature_version,
            "reference": asdict(self.reference),
            "candidate": asdict(self.candidate),
            "params": self.params,
            "detected": [f.to_dict() for f in self.layer("detected")],
            "inferred": [f.to_dict() for f in self.layer("inferred")],
            "subjective": [f.to_dict() for f in self.layer("subjective")],
            "segments": self.segments,
        }
        if include_alignment and self.alignment is not None:
            out["alignment"] = self.alignment
        return out
