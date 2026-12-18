"""Turn raw model text into clip-relative evidence.

Models do not always obey "JSON only": they wrap it in fences, prepend chatter, or answer
in numbered prose (the existing rei_music_listen notes are prose). We try strict JSON
first, then fall back to extracting timestamped sentences from prose so older-style
outputs are still usable, with lower confidence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .schema import EvidenceCategory
from .timecode import INLINE, parse_time

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
_NOT_HEARD = re.compile(r"听不到|无法听到|cannot hear|can't hear|unable to (?:hear|listen)|no audio", re.I)

# Section headings used by the legacy prompt ("1. 人声：...")
_HEADING_CATEGORY = [
    (re.compile(r"人声|vocal", re.I), EvidenceCategory.VOCALS),
    (re.compile(r"歌词|lyric", re.I), EvidenceCategory.LYRICS),
    (re.compile(r"乐器|音色|instrument|timbre", re.I), EvidenceCategory.INSTRUMENTATION),
    (re.compile(r"节奏|BPM|tempo|rhythm", re.I), EvidenceCategory.RHYTHM),
    (re.compile(r"情绪|氛围|mood|emotion", re.I), EvidenceCategory.MOOD),
    (re.compile(r"结构|structure", re.I), EvidenceCategory.STRUCTURE),
]


@dataclass
class RawEvidence:
    start: float | None
    end: float | None
    category: EvidenceCategory
    observation: str
    confidence: float | None = None


@dataclass
class ParsedOutput:
    heard: bool
    mode: str                      # "json" | "text"
    summary: str = ""
    items: list[RawEvidence] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _find_json_object(text: str) -> dict[str, Any] | None:
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start:i + 1])
                        except ValueError:
                            break
                        if isinstance(obj, dict):
                            return obj
                        break
            start = cand.find("{", start + 1)
    return None


def _conf(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v > 1.0 and v <= 100.0:   # "85" meaning 85 %
        v /= 100.0
    return min(1.0, max(0.0, v))


def _from_json(obj: dict[str, Any]) -> ParsedOutput:
    heard = obj.get("heard", True) is not False
    out = ParsedOutput(heard=heard, mode="json", summary=str(obj.get("summary") or "").strip())
    for raw in obj.get("evidence") or []:
        if not isinstance(raw, dict):
            out.problems.append("non_object_evidence")
            continue
        obs = str(raw.get("observation") or raw.get("text") or "").strip()
        if not obs:
            out.problems.append("empty_observation")
            continue
        start = parse_time(raw.get("start", raw.get("t_start", raw.get("time"))))
        end = parse_time(raw.get("end", raw.get("t_end")))
        out.items.append(RawEvidence(start, end if end is not None else start,
                                     EvidenceCategory.coerce(raw.get("category")), obs,
                                     _conf(raw.get("confidence"))))
    return out


def _from_text(text: str) -> ParsedOutput:
    out = ParsedOutput(heard=True, mode="text")
    category = EvidenceCategory.OTHER
    first_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        if not line:
            continue
        head = re.match(r"^\s*(?:\d+[.、)]|[-•])\s*\**([^：:*]{1,16})\**\s*[：:]", line)
        if head:
            for pat, cat in _HEADING_CATEGORY:
                if pat.search(head.group(1)):
                    category = cat
                    break
        if len(first_lines) < 2:
            first_lines.append(line)
        # split into sentences and keep those that carry a timestamp
        for sent in re.split(r"(?<=[。；;!?！？])\s*|(?<=\.)\s+", line):
            m = INLINE.search(sent)
            if not m:
                continue
            a = parse_time(m.group("a").replace(" ", ""))
            b = parse_time(m.group("b").replace(" ", "")) if m.group("b") else None
            out.items.append(RawEvidence(a, b if b is not None else a, category, sent.strip()))
    out.summary = " ".join(first_lines)[:400]
    return out


def parse_model_text(text: str) -> ParsedOutput:
    text = (text or "").strip()
    if not text:
        return ParsedOutput(heard=False, mode="", problems=["empty_output"])
    obj = _find_json_object(text)
    if obj is not None and ("evidence" in obj or "heard" in obj):
        return _from_json(obj)
    if _NOT_HEARD.search(text) and len(text) < 80:
        return ParsedOutput(heard=False, mode="text", problems=["model_reports_not_heard"])
    parsed = _from_text(text)
    parsed.problems.append("non_json_output")
    return parsed
