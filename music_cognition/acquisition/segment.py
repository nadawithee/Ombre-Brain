"""Pure segmentation planning (no I/O), so it is trivially testable."""
from __future__ import annotations

from .models import Segment


def plan_segments(
    duration: float,
    segment_seconds: float,
    overlap_seconds: float = 0.0,
    min_segment_seconds: float = 0.0,
) -> list[Segment]:
    """Split ``[0, duration)`` into windows of ``segment_seconds`` that overlap.

    * Consecutive windows start ``segment_seconds - overlap_seconds`` apart.
    * A trailing remainder shorter than ``min_segment_seconds`` is merged into the
      previous window instead of producing a useless sliver.
    * Audio shorter than one window yields a single segment.
    """
    if duration <= 0:
        return []
    if segment_seconds <= 0:
        raise ValueError("segment_seconds must be positive")
    if not 0 <= overlap_seconds < segment_seconds:
        raise ValueError("overlap must be in [0, segment_seconds)")
    step = segment_seconds - overlap_seconds
    bounds: list[list[float]] = []
    start = 0.0
    while start < duration:
        end = min(start + segment_seconds, duration)
        bounds.append([start, end])
        if end >= duration:
            break
        start += step
    if len(bounds) > 1 and (bounds[-1][1] - bounds[-1][0]) < min_segment_seconds:
        last = bounds.pop()
        bounds[-1][1] = last[1]
    # A remainder fully covered by the previous window's overlap is redundant.
    if len(bounds) > 1 and bounds[-1][1] <= bounds[-2][1]:
        bounds.pop()
    return [Segment(i, round(s, 3), round(e, 3)) for i, (s, e) in enumerate(bounds)]
