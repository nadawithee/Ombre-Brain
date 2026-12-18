"""Adapters: raw extractor / model output -> canonical Observations.

These are the *only* place that knows about a specific extractor or model.
To change the audio-understanding model, add or edit an adapter here; the
aesthetic database does not need to be rebuilt.

Two adapters are provided:

``from_signal_features``
    For objective features from module 2 (Librosa / Essentia). Input is a
    flat dict of physical measurements; each known key is normalized onto a
    canonical descriptor and tagged ``detected``.

``from_model_analysis``
    For module 3 (native audio-understanding model). Input is the
    model-agnostic JSON contract documented in docs/music_cognition/AESTHETICS.md:
    a list of ``{"descriptor", "value", "confidence", "t_start", "t_end", "note"}``
    items. Tagged ``inferred``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Optional

from .descriptors import CANONICAL_DESCRIPTORS, Layer, Observation, ObservationError


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _linear(lo: float, hi: float) -> Callable[[float], float]:
    return lambda v: _clip01((float(v) - lo) / (hi - lo))


def _log(lo: float, hi: float) -> Callable[[float], float]:
    llo, lhi = math.log(lo), math.log(hi)
    return lambda v: _clip01((math.log(max(float(v), 1e-9)) - llo) / (lhi - llo))


def _inverse(f: Callable[[float], float]) -> Callable[[float], float]:
    return lambda v: 1.0 - f(v)


# raw feature key -> (canonical descriptor, normalizer)
# Keys follow the names module 2 is expected to emit; unknown keys are ignored
# and reported back so mismatches are visible instead of silent.
SIGNAL_FEATURE_MAP: dict[str, tuple[str, Callable[[float], float]]] = {
    "rms_mean": ("energy", _linear(0.0, 0.3)),
    "loudness_lufs": ("energy", _linear(-35.0, -5.0)),
    "dynamic_range_db": ("dynamic_range", _linear(2.0, 24.0)),
    "crest_factor_db": ("dynamic_range", _linear(6.0, 20.0)),
    "tempo_std_bpm": ("rhythmic_regularity", _inverse(_linear(0.0, 12.0))),
    "beat_regularity": ("rhythmic_regularity", _linear(0.0, 1.0)),
    "onset_rate": ("rhythmic_density", _linear(0.5, 8.0)),
    "chord_change_rate": ("harmonic_complexity", _linear(0.05, 1.5)),
    "chroma_entropy": ("harmonic_complexity", _linear(2.0, 3.58)),  # log2(12)=3.58
    "key_strength": ("tonal_clarity", _linear(0.3, 0.9)),
    "spectral_centroid_hz": ("timbral_brightness", _log(400.0, 5000.0)),
    "spectral_flatness": ("timbral_richness", _linear(0.0, 0.4)),
    "mfcc_std_mean": ("timbral_richness", _linear(5.0, 40.0)),
    "novelty_peak_mean": ("structural_contrast", _linear(0.0, 1.0)),
    "self_similarity_mean": ("repetition", _linear(0.2, 0.95)),
    "rms_slope_var": ("tension_arc", _linear(0.0, 1.0)),
    "onset_timing_dev_ms": ("expressive_variation", _linear(2.0, 40.0)),
    "clipping_ratio": ("production_clarity", _inverse(_linear(0.0, 0.02))),
}


def from_signal_features(
    features: dict[str, Any],
    source: str,
    source_version: str = "",
    segments: Optional[Iterable[dict[str, Any]]] = None,
) -> tuple[list[Observation], list[str]]:
    """Map objective features to ``detected`` observations.

    ``segments`` is optional: ``[{"t_start", "t_end", "features": {...}}]`` for
    time-stamped evidence. Returns ``(observations, ignored_keys)``.
    """
    obs: list[Observation] = []
    ignored: list[str] = []

    def _map(feats: dict[str, Any], t0: Optional[float], t1: Optional[float]) -> None:
        for key, raw in feats.items():
            if key in CANONICAL_DESCRIPTORS and isinstance(raw, (int, float)) and 0 <= raw <= 1:
                desc, val = key, float(raw)  # already canonical
            elif key in SIGNAL_FEATURE_MAP and isinstance(raw, (int, float)):
                desc, fn = SIGNAL_FEATURE_MAP[key]
                val = fn(raw)
            else:
                ignored.append(key)
                continue
            if isinstance(raw, float) and math.isnan(raw):
                ignored.append(key)
                continue
            obs.append(Observation(
                descriptor=desc, value=val, layer=Layer.DETECTED, source=source,
                source_version=source_version, confidence=1.0, t_start=t0, t_end=t1,
                extra={"raw_key": key, "raw_value": raw},
            ))

    _map(features, None, None)
    for seg in segments or []:
        _map(seg.get("features", {}), seg.get("t_start"), seg.get("t_end"))
    return obs, sorted(set(ignored))


def from_model_analysis(
    items: Iterable[dict[str, Any]],
    source: str,
    source_version: str = "",
) -> tuple[list[Observation], list[str]]:
    """Map a model's descriptor claims to ``inferred`` observations.

    Invalid items are skipped and reported (as error strings) instead of
    raising, because model output is untrusted.
    """
    obs: list[Observation] = []
    errors: list[str] = []
    for i, item in enumerate(items):
        try:
            obs.append(Observation(
                descriptor=item["descriptor"],
                value=item["value"],
                layer=Layer.INFERRED,
                source=source,
                source_version=source_version,
                confidence=item.get("confidence", 0.5),
                t_start=item.get("t_start"),
                t_end=item.get("t_end"),
                note=str(item.get("note", ""))[:500],
            ))
        except (KeyError, TypeError, ValueError, ObservationError) as e:
            errors.append(f"item {i}: {e}")
    return obs, errors
