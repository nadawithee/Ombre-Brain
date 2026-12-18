"""Parse the many ways models write timestamps: 25, "25s", "0:25", "00:01:02.5", "1分02秒"."""
from __future__ import annotations

import re
from typing import Any

_CLOCK = re.compile(r"^\s*(?:(\d+):)?(\d{1,3}):(\d{1,2}(?:\.\d+)?)\s*$")
_SUFFIX = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds|秒)?\s*$", re.I)
_CN = re.compile(r"^\s*(?:(\d+)\s*分(?:钟)?)?\s*(?:(\d+(?:\.\d+)?)\s*秒)?\s*$")

# Inline timestamps inside free text: "0:25", "1:02-1:10", "约 20 秒", "47s"
INLINE = re.compile(
    r"(?P<a>\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|秒)(?![a-zA-Z]))"
    r"(?:\s*(?:-|–|—|~|～|到|至)\s*(?P<b>\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|秒)(?![a-zA-Z])))?"
)


def parse_time(value: Any) -> float | None:
    """Return seconds or None. Never raises."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value >= 0 else None
    text = str(value).strip().replace("：", ":")
    if not text:
        return None
    m = _CLOCK.match(text)
    if m:
        h, mnt, s = m.groups()
        return int(h or 0) * 3600 + int(mnt) * 60 + float(s)
    m = _SUFFIX.match(text)
    if m:
        return float(m.group(1))
    m = _CN.match(text)
    if m and any(m.groups()):
        return int(m.group(1) or 0) * 60 + float(m.group(2) or 0)
    return None


def fmt(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"
