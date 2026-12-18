"""Time formatting for human-readable notes."""
from __future__ import annotations


def fmt(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"
