"""Aesthetic values: the principles the engine judges music by.

Each value is a small, explainable function over canonical descriptors.
It returns a score in [0, 1], a coverage in [0, 1] (how much of the
evidence it needs was actually present), and the descriptors that drove it.

The values are deliberately *not* "what the user likes". They are a
point of view: craft, a balance of order and surprise, expressiveness,
texture, structural narrative, restraint, and novelty relative to what
the engine has already heard. The weights between them evolve over time
(see engine.reflect), but the principles themselves are stable, which is
what keeps the system an independent listener instead of a mirror.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

Consolidated = dict[str, dict]


@dataclass
class ValueResult:
    score: float
    coverage: float
    drivers: list[tuple[str, float]]  # (descriptor, signed contribution)


def _get(c: Consolidated, name: str) -> Optional[float]:
    d = c.get(name)
    return None if d is None else d["value"]


def _weighted(c: Consolidated, parts: list[tuple[str, float, bool]]) -> ValueResult:
    """parts: (descriptor, weight, invert). Missing descriptors reduce coverage."""
    total_w = sum(w for _, w, _ in parts)
    acc = 0.0
    got_w = 0.0
    drivers = []
    for name, w, invert in parts:
        v = _get(c, name)
        if v is None:
            continue
        ev_w = w * c[name]["weight"]
        x = 1.0 - v if invert else v
        acc += x * ev_w
        got_w += ev_w
        drivers.append((name, (x - 0.5) * w))
    if got_w == 0:
        return ValueResult(0.5, 0.0, [])
    return ValueResult(acc / got_w, min(1.0, got_w / total_w), drivers)


def _bell(x: float, center: float, width: float) -> float:
    return math.exp(-((x - center) ** 2) / (2 * width ** 2))


def coherence(c: Consolidated, p: dict) -> ValueResult:
    """Craft and internal consistency: clear tonality, steady pulse, clean mix."""
    return _weighted(c, [
        ("tonal_clarity", 1.0, False),
        ("rhythmic_regularity", 0.7, False),
        ("production_clarity", 1.0, False),
    ])


def complexity_of(c: Consolidated) -> tuple[Optional[float], float, list[str]]:
    parts = [("harmonic_complexity", False), ("rhythmic_density", False),
             ("structural_contrast", False), ("repetition", True),
             ("timbral_richness", False)]
    vals, used = [], []
    for name, inv in parts:
        v = _get(c, name)
        if v is not None:
            vals.append(1 - v if inv else v)
            used.append(name)
    if not vals:
        return None, 0.0, []
    return sum(vals) / len(vals), len(vals) / len(parts), used


def order_and_surprise(c: Consolidated, p: dict) -> ValueResult:
    """Berlyne-style inverted U: best at the engine's *own* preferred complexity.

    ``p['optimal_complexity']`` drifts with listening exposure (habituation),
    not with user ratings.
    """
    cx, cov, used = complexity_of(c)
    if cx is None:
        return ValueResult(0.5, 0.0, [])
    center = p.get("optimal_complexity", 0.55)
    width = p.get("complexity_tolerance", 0.18)
    s = _bell(cx, center, width)
    sign = 1 if s >= 0.5 else -1
    return ValueResult(s, cov, [(n, sign * 0.5 / max(1, len(used))) for n in used])


def expressiveness(c: Consolidated, p: dict) -> ValueResult:
    return _weighted(c, [
        ("expressive_variation", 1.2, False),
        ("dynamic_range", 1.0, False),
        ("tension_arc", 0.6, False),
    ])


def texture(c: Consolidated, p: dict) -> ValueResult:
    r = _weighted(c, [("timbral_richness", 1.0, False)])
    b = _get(c, "timbral_brightness")
    if b is None:
        return r
    # Prefers balanced brightness: neither muffled nor harsh.
    bal = _bell(b, 0.5, 0.22)
    if r.coverage == 0:
        return ValueResult(bal, 0.5, [("timbral_brightness", bal - 0.5)])
    return ValueResult(0.6 * r.score + 0.4 * bal, min(1.0, r.coverage + 0.3),
                       r.drivers + [("timbral_brightness", (bal - 0.5) * 0.4)])


def narrative(c: Consolidated, p: dict) -> ValueResult:
    """Does the piece go somewhere? Structural contrast and build/release."""
    return _weighted(c, [
        ("tension_arc", 1.0, False),
        ("structural_contrast", 0.8, False),
        ("repetition", 0.4, True),
    ])


def restraint(c: Consolidated, p: dict) -> ValueResult:
    """Penalizes loudness-war mastering: high energy with no dynamic room."""
    e, d = _get(c, "energy"), _get(c, "dynamic_range")
    if e is None or d is None:
        return ValueResult(0.5, 0.0, [])
    squash = max(0.0, e - d)  # loud and flat -> high squash
    s = 1.0 - min(1.0, squash * 1.6)
    return ValueResult(s, 1.0, [("dynamic_range", (s - 0.5)), ("energy", -(squash))])


def novelty(c: Consolidated, p: dict) -> ValueResult:
    """Distance from what the engine has already heard (engine fills p['novelty'])."""
    n = p.get("novelty")
    if n is None:
        return ValueResult(0.5, 0.0, [])
    # Slight inverted U: totally alien is not automatically good either.
    s = 0.25 + 0.75 * _bell(n, p.get("optimal_novelty", 0.45), 0.3)
    return ValueResult(s, 1.0, [])


ValueFn = Callable[[Consolidated, dict], ValueResult]

AESTHETIC_VALUES: dict[str, tuple[str, ValueFn, float]] = {
    # name: (zh label, function, prior weight)
    "coherence": ("完成度与一致性", coherence, 1.0),
    "order_and_surprise": ("秩序与意外的平衡", order_and_surprise, 1.2),
    "expressiveness": ("表现力", expressiveness, 1.1),
    "texture": ("音色质感", texture, 0.8),
    "narrative": ("结构叙事", narrative, 0.9),
    "restraint": ("克制（反过度压缩）", restraint, 0.6),
    "novelty": ("新鲜感", novelty, 0.7),
}
