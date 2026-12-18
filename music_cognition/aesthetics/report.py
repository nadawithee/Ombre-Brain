"""Human-readable rendering (Telegram-friendly plain text, Chinese).

The three layers are always printed under separate headings so that a
reader can never mistake the engine's opinion for a measured fact.
"""

from __future__ import annotations

from typing import Any

from .descriptors import CANONICAL_DESCRIPTORS


def _ts(t0: Any, t1: Any) -> str:
    def f(t: float) -> str:
        m, s = divmod(int(t), 60)
        return f"{m}:{s:02d}"
    if t0 is None:
        return ""
    return f" @{f(t0)}" + (f"–{f(t1)}" if t1 is not None else "")


def _zh(desc: str) -> str:
    return CANONICAL_DESCRIPTORS.get(desc, (desc,))[0]


def format_judgment_text(result: dict[str, Any], max_items: int = 6) -> str:
    track = result.get("track") or {}
    head = " - ".join(x for x in (track.get("artist"), track.get("title")) if x) or track.get("track_id", "")
    lines = [f"🎧 {head}".rstrip()]

    det = result["layers"]["detected"][:max_items]
    if det:
        lines.append("\n【实际检测】")
        for e in det:
            lines.append(f"· {_zh(e['descriptor'])} {e['value']:.2f}{_ts(e['t_start'], e['t_end'])}（{e['source']}）")

    inf = result["layers"]["inferred"][:max_items]
    if inf:
        lines.append("\n【模型推断】")
        for e in inf:
            note = f"：{e['note']}" if e.get("note") else ""
            lines.append(f"· {_zh(e['descriptor'])} {e['value']:.2f}{_ts(e['t_start'], e['t_end'])}"
                         f"（{e['source']}，置信度 {e['confidence']:.2f}）{note}")

    s = result["subjective"]
    lines.append("\n【主观审美评价】（这是我自己的看法，不是检测事实）")
    lines.append(f"{s['stance_zh']} · {s['score']:.2f} 分 · 把握 {s['confidence']:.2f} · 审美版本 v{s['taste_version']}")
    for r in s["reasons"]:
        mark = "＋" if r["polarity"] == "positive" else "－"
        cites = []
        for c in r["evidence"][:2]:
            tag = "检测" if c["layer"] == "detected" else "推断"
            cites.append(f"{_zh(c['descriptor'])}{_ts(c['t_start'], c['t_end'])}[{tag}]")
        lines.append(f"{mark} {r['label']} {r['score']:.2f}" + (f"　依据：{'、'.join(cites)}" if cites else ""))
    if s.get("novelty") is not None:
        lines.append(f"新鲜感（相对我听过的音乐）：{s['novelty']:.2f}")

    if result.get("warnings"):
        lines.append("\n⚠️ " + "；".join(result["warnings"]))
    return "\n".join(lines)
