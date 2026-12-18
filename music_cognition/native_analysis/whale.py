"""Turn whale-listen note JSON (MIT, github.com/migratorywhale/whale-listen) into ObjectiveFeatures.

Only what notes can honestly tell: duration, note onsets, and silent gaps (as an RMS-like
activity curve, 1 = notes sounding, 0 = no detected notes). No tempo/key guesses.
"""
from __future__ import annotations

from typing import Any

from ..models.schema import ObjectiveFeatures


def silences_from_notes(notes: list[dict], duration: float | None, min_gap: float = 1.0) -> list[tuple[float, float]]:
    notes = sorted(notes, key=lambda n: n["start"])
    if not notes:
        return [(0.0, float(duration))] if duration else []
    out = []
    if notes[0]["start"] >= min_gap:
        out.append((0.0, float(notes[0]["start"])))
    last = float(notes[0]["end"])
    for n in notes[1:]:
        if n["start"] - last >= min_gap:
            out.append((last, float(n["start"])))
        last = max(last, float(n["end"]))
    if duration and float(duration) - last >= min_gap:
        out.append((last, float(duration)))
    return out


def features_from_whale_listen(data: dict[str, Any], *, hop_s: float = 0.5) -> ObjectiveFeatures:
    notes = data.get("notes") or []
    duration = data.get("duration_sec") or (max((n["end"] for n in notes), default=0) or None)
    activity = None
    if duration:
        steps = int(float(duration) / hop_s) + 1
        activity = [0.0] * steps
        for n in notes:
            for i in range(int(n["start"] / hop_s), min(steps, int(n["end"] / hop_s) + 1)):
                activity[i] = 1.0
    return ObjectiveFeatures(duration_s=float(duration) if duration else None,
                             onsets_s=[round(float(n["start"]), 3) for n in sorted(notes, key=lambda n: n["start"])],
                             rms=activity, rms_hop_s=hop_s if activity else None, source="whale-listen")
