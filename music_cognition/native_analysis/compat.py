"""Bridge to the existing bot: produce the same JSON shape rei_music_listen.py prints.

``music__listen`` callers read ``listening_notes`` / ``error`` / ``clip_start`` /
``clip_seconds``. Keeping that shape lets the bot switch to this engine without changing
its tool code; the extra ``evidence`` list and ``provenance`` ride along.
"""
from __future__ import annotations

from typing import Any

from .schema import AnalysisResult
from .timecode import fmt

_CATEGORY_ZH = {
    "vocals": "人声", "lyrics": "歌词", "instrumentation": "乐器", "timbre": "音色", "rhythm": "节奏",
    "harmony": "和声", "melody": "旋律", "dynamics": "力度", "structure": "结构",
    "production": "制作/混音", "mood": "情绪", "other": "其他",
}


def render_notes(result: AnalysisResult, *, max_items: int = 24) -> str:
    lines = [f"【模型推断，非客观测量】听了 {fmt(result.analysed_start)}–{fmt(result.analysed_end)}"
             f"（实际听到 {result.heard_seconds:.0f} 秒）"]
    for seg in result.segments:
        if seg.ok and seg.summary:
            lines.append(f"{fmt(seg.start)}–{fmt(seg.end)} 概述：{seg.summary}")
    for e in [e for e in result.evidence if "rejected" not in e.flags][:max_items]:
        tag = "" if e.confidence >= 0.5 else "（不确定）"
        if any(f.startswith("conflicts_") or f == "tempo_conflict" for f in e.flags):
            tag = "（与检测结果矛盾，存疑）"
        lines.append(f"[{fmt(e.start)}–{fmt(e.end)}] {_CATEGORY_ZH.get(e.category.value, e.category.value)}："
                     f"{e.observation}{tag}")
    missing = [s for s in result.segments if not s.ok]
    if missing:
        lines.append("没听成的片段：" + "、".join(f"{fmt(s.start)}–{fmt(s.end)}" for s in missing))
    return "\n".join(lines)


def to_listen_payload(result: AnalysisResult, info: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = dict(info or {})
    payload.update(clip_start=round(result.analysed_start), clip_seconds=round(result.heard_seconds),
                   provenance=result.provenance.value, models=result.models,
                   overall_confidence=result.overall_confidence)
    if not result.ok:
        kinds = sorted({s.error_kind for s in result.segments if s.error_kind})
        payload["error"] = "listen_failed"
        payload["error_kinds"] = kinds or (["no_usable_adapter"] if not result.segments else [])
        payload["warnings"] = result.warnings
        return payload
    payload["listening_notes"] = render_notes(result)
    payload["evidence"] = [e.to_dict() for e in result.evidence if "rejected" not in e.flags]
    if result.warnings:
        payload["warnings"] = result.warnings
    return payload
