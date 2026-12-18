"""Hallucination guards and confidence calibration for model evidence.

Nothing here makes a claim true; it only lowers trust when a claim is unverifiable or
contradicts objective detection. Rejected items are kept in the segment record (flagged
``rejected``) for auditing but excluded from the public evidence list.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .parse import ParsedOutput, RawEvidence
from .schema import DetectedContext, Evidence, EvidenceCategory

# A model inference is never certain, whatever the model says.
MAX_CONFIDENCE = 0.9
TIME_TOLERANCE = 1.5          # seconds of slack past the clip end
_BPM = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:bpm|BPM|拍/分|拍每分钟)")
_NEGATED_VOCALS = re.compile(r"无人声|没有人声|纯器乐|无演唱|no vocals?|instrumental|without vocals?", re.I)
_SOUNDING = {EvidenceCategory.VOCALS, EvidenceCategory.LYRICS, EvidenceCategory.INSTRUMENTATION,
             EvidenceCategory.MELODY, EvidenceCategory.RHYTHM, EvidenceCategory.TIMBRE}


@dataclass
class ValidationContext:
    clip_start: float                 # absolute seconds of the clip in the source
    clip_seconds: float
    detected: DetectedContext | None = None
    forbidden_terms: list[str] = field(default_factory=list)   # title/artist the model was NOT told


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _tempo_matches(claimed: float, detected: float) -> bool:
    for mult in (1.0, 0.5, 2.0, 2 / 3, 1.5):
        if abs(claimed - detected * mult) <= detected * mult * 0.08:
            return True
    return False


def validate(parsed: ParsedOutput, ctx: ValidationContext) -> list[Evidence]:
    base = 0.6 if parsed.mode == "json" else 0.45
    seen: set[str] = set()
    out: list[Evidence] = []
    clip_end_abs = ctx.clip_start + ctx.clip_seconds
    for raw in parsed.items:
        ev = _to_evidence(raw, ctx, base, clip_end_abs)
        key = ev.observation.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        if ctx.detected:
            _cross_check(ev, ctx.detected)
        for term in ctx.forbidden_terms:
            if term and len(term) >= 2 and term.lower() in ev.observation.lower():
                ev.flags.append("outside_knowledge")
                ev.confidence *= 0.3
        if parsed.mode != "json":
            ev.confidence *= 0.85
        ev.confidence = round(min(MAX_CONFIDENCE, max(0.0, ev.confidence)), 3)
        out.append(ev)
    return out


def _to_evidence(raw: RawEvidence, ctx: ValidationContext, base: float, clip_end_abs: float) -> Evidence:
    flags: list[str] = []
    conf = raw.confidence if raw.confidence is not None else base
    if raw.confidence is None:
        flags.append("no_model_confidence")
    start, end = raw.start, raw.end
    if start is None:
        flags.append("untimed")
        start, end = 0.0, ctx.clip_seconds
        conf = min(conf, 0.3)
    if end is None:
        end = start
    if end < start:
        start, end = end, start
        flags.append("swapped_times")
    if start > ctx.clip_seconds + TIME_TOLERANCE:
        # Maybe the model used song time instead of clip time.
        if ctx.clip_start > 0 and ctx.clip_start - TIME_TOLERANCE <= start <= clip_end_abs + TIME_TOLERANCE:
            start, end = start - ctx.clip_start, end - ctx.clip_start
            flags.append("time_rebased")
        else:
            flags.append("out_of_range")
            flags.append("rejected")
            conf = 0.0
    end = min(end, ctx.clip_seconds)
    start = min(max(0.0, start), ctx.clip_seconds)
    if raw.category == EvidenceCategory.LYRICS:
        flags.append("lyrics_unverified")
        conf = min(conf, 0.6)
    if len(raw.observation) < 6:
        conf *= 0.8
        flags.append("vague")
    return Evidence(start=ctx.clip_start + start, end=ctx.clip_start + max(start, end),
                    category=raw.category, observation=raw.observation,
                    model_confidence=raw.confidence, confidence=conf, flags=flags)


def _cross_check(ev: Evidence, det: DetectedContext) -> None:
    span = max(ev.end - ev.start, 0.5)
    if ev.category in _SOUNDING and det.silences and not _NEGATED_VOCALS.search(ev.observation):
        silent = sum(_overlap(ev.start, ev.start + span, s0, s1) for s0, s1 in det.silences)
        if silent / span >= 0.8:
            ev.flags.append("conflicts_detected_silence")
            ev.confidence *= 0.3
    if det.tempo_bpm:
        m = _BPM.search(ev.observation)
        if m:
            if _tempo_matches(float(m.group(1)), det.tempo_bpm):
                ev.flags.append("tempo_consistent")
                ev.confidence = min(MAX_CONFIDENCE, ev.confidence + 0.1)
            else:
                ev.flags.append("tempo_conflict")
                ev.confidence *= 0.4
    if det.has_vocals is False and ev.category in {EvidenceCategory.VOCALS, EvidenceCategory.LYRICS} \
            and not _NEGATED_VOCALS.search(ev.observation):
        ev.flags.append("conflicts_detected_no_vocals")
        ev.confidence *= 0.3
    if det.has_vocals is True and _NEGATED_VOCALS.search(ev.observation):
        ev.flags.append("conflicts_detected_vocals")
        ev.confidence *= 0.5
