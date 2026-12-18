"""Legacy payload for the bot: same keys rei_music_listen.py prints (``listening_notes`` or
``error``, ``clip_start``, ``clip_seconds``), built from the router's ``VerifiedAnalysis``.

Notes are labelled as model inference; contradicted or low-confidence claims are marked so
the persona model does not repeat them as fact; aesthetic claims are left out (module 4's job).
"""
from __future__ import annotations

from typing import Any, Optional

from ..models.schema import ClaimKind, Verdict, VerifiedAnalysis
from .timecode import fmt

_ATTR_ZH = {"tempo": "节奏", "key": "调性", "mode": "调式", "time_signature": "拍号", "event": "事件",
            "dynamics": "力度", "vocals": "人声", "instrument": "乐器", "section": "段落", "duration": "时长"}


def render_notes(va: VerifiedAnalysis, start: float, end: float, max_items: int = 24) -> str:
    lines = [f"【模型推断，非客观测量】听了 {fmt(start)}–{fmt(end)}（{va.provider}）"]
    if va.summary:
        lines.append(f"概述：{va.summary}")
    inferred = [c for c in va.claims if c.claim.kind == ClaimKind.INFERRED]
    inferred.sort(key=lambda c: (c.claim.start_s is None, c.claim.start_s or 0))
    for vc in inferred[:max_items]:
        c = vc.claim
        when = f"[{fmt(c.start_s)}–{fmt(c.end_s if c.end_s is not None else c.start_s)}] " if c.start_s is not None else "[时间不明] "
        tag = ""
        if vc.verdict == Verdict.CONTRADICTED:
            tag = "（与客观检测矛盾，可能是幻觉）"
        elif vc.confidence is not None and vc.confidence < 0.5:
            tag = "（不确定）"
        label = _ATTR_ZH.get(c.attribute or "", "")
        heard = f"（听到：{c.evidence}）" if c.evidence and c.evidence != c.text else ""
        lines.append(f"{when}{label + '：' if label else ''}{c.text}{heard}{tag}")
    return "\n".join(lines)


def to_listen_payload(va: Optional[VerifiedAnalysis], *, start: float, end: float,
                      info: Optional[dict[str, Any]] = None, attempts: Optional[list] = None,
                      native_audio: bool = True) -> dict[str, Any]:
    payload = dict(info or {})
    payload.update(clip_start=round(start), clip_seconds=round(max(0.0, end - start)),
                   provenance="model_inference")
    if va is None or not native_audio:
        payload["error"] = "listen_failed"
        payload["attempts"] = [
            {"adapter": a.adapter, "error_type": a.error_type, "error": (a.error or "")[:160]}
            for a in (attempts if attempts is not None else (va.attempts if va else []))]
        if va is not None and not native_audio:
            payload["error_detail"] = f"only {va.provider} answered; it does not listen to audio"
        return payload
    payload.update(listening_notes=render_notes(va, start, end), model=f"{va.provider}:{va.model}",
                   overall_confidence=round(va.overall_confidence, 3),
                   hallucination_rate=round(va.hallucination_rate, 3), degraded=va.degraded)
    if va.warnings:
        payload["warnings"] = va.warnings[:10]
    return payload
