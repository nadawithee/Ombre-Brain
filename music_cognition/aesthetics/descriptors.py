"""Canonical, model-agnostic descriptor vocabulary and the Observation type.

Why this exists
---------------
The aesthetic database must survive a change of audio-understanding model.
So the engine never stores raw model outputs or embeddings in its taste
state. Everything is first mapped (by an adapter) onto this fixed vocabulary
of normalized descriptors in [0, 1]. Swapping the model only means writing a
new adapter; taste, judgments and listening memory stay valid.

Each observation carries a *layer*:

- ``detected``: measured by signal processing (Librosa / Essentia ...).
  Reproducible facts.
- ``inferred``: produced by a model (Gemini, a native audio LLM ...).
  Plausible but fallible; always carries a confidence.

The engine's own output is a third layer, ``subjective``, which is never
accepted as an *input* observation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class Layer(str, Enum):
    DETECTED = "detected"      # 实际检测结果
    INFERRED = "inferred"      # 模型推断
    SUBJECTIVE = "subjective"  # 主观审美评价 (engine output only)


LAYER_LABEL_ZH = {
    Layer.DETECTED: "实际检测",
    Layer.INFERRED: "模型推断",
    Layer.SUBJECTIVE: "主观审美评价",
}

# Version of the vocabulary. Bump only with a migration note in the docs.
DESCRIPTOR_VOCAB_VERSION = 1

# name -> (zh label, description). All values are normalized to [0, 1].
CANONICAL_DESCRIPTORS: dict[str, tuple[str, str]] = {
    "energy": ("能量", "overall intensity / loudness-energy"),
    "dynamic_range": ("动态范围", "loud-soft contrast; 0 = brickwalled, 1 = very wide"),
    "rhythmic_regularity": ("节奏稳定性", "beat/tempo steadiness"),
    "rhythmic_density": ("节奏密度", "onsets per unit time, normalized"),
    "harmonic_complexity": ("和声复杂度", "chord vocabulary, modulation, dissonance"),
    "tonal_clarity": ("调性清晰度", "key strength / tonal centre clarity"),
    "timbral_brightness": ("音色明亮度", "spectral centroid, normalized"),
    "timbral_richness": ("音色丰富度", "spectral/timbral variety, layering"),
    "structural_contrast": ("结构对比", "how different sections are from each other"),
    "repetition": ("重复度", "self-similarity; 1 = loop-like"),
    "tension_arc": ("张力弧线", "presence of build-up and release"),
    "expressive_variation": ("表现性变化", "micro-timing / dynamics nuance of performance"),
    "production_clarity": ("制作清晰度", "mix separation, absence of mud/clipping"),
    "valence": ("情绪效价", "perceived positivity"),
    "arousal": ("情绪唤醒度", "perceived excitement"),
}


class ObservationError(ValueError):
    pass


@dataclass(frozen=True)
class Observation:
    """One piece of evidence about a track, in canonical descriptor space."""

    descriptor: str
    value: float
    layer: Layer
    source: str                      # e.g. "librosa", "essentia", "gemini-2.5-flash"
    source_version: str = ""
    confidence: float = 1.0
    t_start: Optional[float] = None  # seconds, for time-stamped auditory evidence
    t_end: Optional[float] = None
    note: str = ""                   # free text from the producer (e.g. model rationale)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        layer = Layer(self.layer)
        object.__setattr__(self, "layer", layer)
        if layer is Layer.SUBJECTIVE:
            raise ObservationError("subjective judgments cannot be used as input evidence")
        if self.descriptor not in CANONICAL_DESCRIPTORS:
            raise ObservationError(f"unknown descriptor: {self.descriptor!r}")
        v = float(self.value)
        if math.isnan(v) or not (0.0 <= v <= 1.0):
            raise ObservationError(f"{self.descriptor}: value {self.value!r} not in [0,1]")
        object.__setattr__(self, "value", v)
        c = float(self.confidence)
        if math.isnan(c) or not (0.0 <= c <= 1.0):
            raise ObservationError(f"{self.descriptor}: confidence {self.confidence!r} not in [0,1]")
        object.__setattr__(self, "confidence", c)
        if not self.source:
            raise ObservationError("source is required (provenance)")
        if self.t_start is not None and self.t_end is not None and self.t_end < self.t_start:
            raise ObservationError("t_end < t_start")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer"] = self.layer.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Observation":
        allowed = {
            "descriptor", "value", "layer", "source", "source_version",
            "confidence", "t_start", "t_end", "note", "extra",
        }
        return cls(**{k: v for k, v in d.items() if k in allowed})


# Default trust per layer. Detected facts are trusted more than model claims.
DEFAULT_LAYER_TRUST = {Layer.DETECTED: 1.0, Layer.INFERRED: 0.7}


def consolidate(
    observations: list[Observation],
    source_trust: Optional[dict[str, float]] = None,
) -> dict[str, dict[str, Any]]:
    """Merge observations into one value per descriptor.

    Weighted by confidence x layer trust x per-source trust. Returns
    ``{descriptor: {value, weight, layers, conflict, evidence}}`` where
    ``conflict`` flags disagreement > 0.35 between detected and inferred
    values for the same descriptor (a cheap hallucination signal).
    """
    source_trust = source_trust or {}
    buckets: dict[str, list[tuple[Observation, float]]] = {}
    for o in observations:
        w = o.confidence * DEFAULT_LAYER_TRUST[o.layer] * source_trust.get(o.source, 1.0)
        buckets.setdefault(o.descriptor, []).append((o, w))

    out: dict[str, dict[str, Any]] = {}
    for name, items in buckets.items():
        total_w = sum(w for _, w in items)
        if total_w <= 0:
            continue
        value = sum(o.value * w for o, w in items) / total_w
        det = [o.value for o, _ in items if o.layer is Layer.DETECTED]
        inf = [o.value for o, _ in items if o.layer is Layer.INFERRED]
        conflict = bool(det and inf and abs(sum(det) / len(det) - sum(inf) / len(inf)) > 0.35)
        out[name] = {
            "value": value,
            # Saturating weight: 1 strong observation ~0.63, more evidence -> 1.
            "weight": 1.0 - math.exp(-total_w),
            "layers": sorted({o.layer.value for o, _ in items}),
            "conflict": conflict,
            "evidence": [o for o, _ in items],
        }
    return out
