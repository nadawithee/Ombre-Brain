# ============================================================
# Module: music_cognition.brain_mcp.render — deterministic text rendering
# 模块：确定性文本渲染（不调 LLM，零费用）
#
# Output always keeps the three epistemic layers apart:
#   【实测】detected  /  【模型推断】inferred  /  【审美】aesthetic
# 输出始终把三层分开：实测 / 模型推断 / 审美。
# ============================================================

from __future__ import annotations

from typing import Iterable, Optional

SECTION_TITLES = {
    "detected": "【实测】确定性提取器测得，可复现",
    "inferred": "【模型推断】音频理解模型的判断，可能出错",
    "aesthetic_ai": "【审美·我的】主观评价，不是事实",
    "aesthetic_human": "【审美·她/他的】用户表达过的口味",
}


def fmt_ts(sec: Optional[float]) -> str:
    if sec is None:
        return "?"
    sec = max(0.0, float(sec))
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def fmt_evidence(evidence: list[dict], limit: int = 3) -> str:
    parts = []
    for e in evidence[:limit]:
        if e.get("start_sec") is None:
            if e.get("feature"):
                parts.append(f"{e['feature']}")
            continue
        span = fmt_ts(e["start_sec"])
        if e.get("end_sec") is not None:
            span += f"–{fmt_ts(e['end_sec'])}"
        if e.get("feature"):
            span += f" {e['feature']}"
        parts.append(span)
    if len(evidence) > limit:
        parts.append(f"+{len(evidence) - limit}")
    return ", ".join(parts)


def claim_line(c: dict, show_id: bool = False) -> str:
    bits = []
    if c.get("confidence") is not None:
        bits.append(f"置信{c['confidence']:.2f}")
    if c["kind"] != "aesthetic":
        bits.append(c["producer_name"])
    ev = fmt_evidence(c.get("evidence") or [])
    if ev:
        bits.append(f"证据 {ev}")
    flags = ""
    if c["kind"] == "inferred" and not c.get("has_timestamp"):
        flags += " ⚠无时间戳证据"
    if c.get("verification") == "contradicted":
        flags += " ✗与实测矛盾"
    elif c.get("verification") == "consistent":
        flags += " ✓与实测一致"
    prefix = f"#{c['claim_id']} " if show_id else ""
    meta = f"（{'；'.join(bits)}）" if bits else ""
    return f"- {prefix}{c['statement']}{meta}{flags}"


def split_claims(claims: Iterable[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {k: [] for k in SECTION_TITLES}
    for c in claims:
        if c["kind"] == "aesthetic":
            key = "aesthetic_human" if c["producer_kind"] == "human" else "aesthetic_ai"
        else:
            key = c["kind"]
        out[key].append(c)
    return out


def track_title(t: dict) -> str:
    name = t["title"] or "(未命名)"
    if t["artist"]:
        name += f" — {t['artist']}"
    if t["version_label"]:
        name += f"〔{t['version_label']}〕"
    return name


def render_profile(
    track: dict,
    claims: list[dict],
    listens: list[dict],
    per_section: int = 8,
    show_ids: bool = False,
    drop_contradicted: bool = False,
    listen_limit: int = 5,
) -> str:
    lines = [f"🎵 {track_title(track)}", f"track_id: {track['track_id']}"]
    if track.get("duration_sec"):
        lines[-1] += f" · 时长 {fmt_ts(track['duration_sec'])}"
    sections = split_claims(claims)
    for key, title in SECTION_TITLES.items():
        items = sections[key]
        if drop_contradicted:
            items = [c for c in items if c.get("verification") != "contradicted"]
        if not items:
            continue
        lines.append("")
        lines.append(title)
        for c in items[:per_section]:
            lines.append(claim_line(c, show_id=show_ids))
        if len(items) > per_section:
            lines.append(f"- …另 {len(items) - per_section} 条")
    if listens:
        lines.append("")
        lines.append(f"【聆听记录】共 {len(listens)} 次（显示最近 {min(len(listens), listen_limit)}）")
        for ev in listens[:listen_limit]:
            seg = ev["listened_at"][:16].replace("T", " ")
            extra = []
            if ev.get("source"):
                extra.append(ev["source"])
            if ev.get("listened_sec"):
                extra.append(f"听了{fmt_ts(ev['listened_sec'])}")
            head = f"- {seg}" + (f"（{'，'.join(extra)}）" if extra else "")
            if ev.get("user_reaction"):
                head += f"：{ev['user_reaction']}"
            elif ev.get("context"):
                head += f"：{ev['context']}"
            lines.append(head)
    return "\n".join(lines)


def render_brief(track: dict, claims: list[dict], listen_count: int) -> str:
    """One-paragraph summary for search results. 检索结果用的单段摘要。"""
    s = split_claims(claims)
    bits = [f"🎵 {track_title(track)} [{track['track_id']}]"]
    counts = []
    for key, label in (("detected", "实测"), ("inferred", "推断"), ("aesthetic_ai", "我的审美")):
        if s[key]:
            counts.append(f"{label}{len(s[key])}")
    if listen_count:
        counts.append(f"听过{listen_count}次")
    if counts:
        bits.append(" · ".join(counts))
    if s["aesthetic_ai"]:
        bits.append(f"我说过：{s['aesthetic_ai'][0]['statement'][:80]}")
    elif s["detected"]:
        bits.append(f"实测：{s['detected'][0]['statement'][:80]}")
    return "\n  ".join(bits)
