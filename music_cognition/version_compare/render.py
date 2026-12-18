"""
Human-readable rendering (Markdown, Telegram-friendly).
人类可读的渲染（Markdown，适合 Telegram 展示）。

The three layers are always shown in separate, labelled sections, so a
reader can never mistake an inference or opinion for a measurement.
"""

from __future__ import annotations

from .compare import fmt_time
from .schema import ComparisonReport, Finding

HEADERS = {
    "detected": "📏 实测结果（信号测量，可复现）",
    "inferred": "🤔 推断（规则或模型给出的解释，附证据与其他可能）",
    "subjective": "💭 主观评价（审美系统的观点，不是事实）",
}


def _conf(f: Finding) -> str:
    return "" if f.confidence is None else f" ·置信度 {f.confidence:.2f}"


def _name(info) -> str:
    return info.title or info.performer or info.recording_id[:8]


def render_markdown(report: ComparisonReport, max_inferred: int = 12) -> str:
    lines = [f"**版本比较**：参考《{_name(report.reference)}》 vs 对比《{_name(report.candidate)}》", ""]
    for layer in ("detected", "inferred", "subjective"):
        items = report.layer(layer)
        lines.append(f"**{HEADERS[layer]}**")
        if not items:
            lines.append("- （无）" if layer != "subjective" else "- （未调用审美系统）")
        shown = items if layer != "inferred" else sorted(
            items, key=lambda f: -(f.confidence or 0))[:max_inferred]
        for f in shown:
            src = "" if layer == "detected" else f" ·来源 {f.source}"
            ev = f" ·依据 {', '.join(f.evidence)}" if f.evidence and layer != "detected" else ""
            flag = f" ⚠️{','.join(f.flags)}" if f.flags else ""
            lines.append(f"- [{f.id}] {f.label}{_conf(f)}{src}{ev}{flag}")
            if layer == "inferred" and f.alternatives:
                lines.append(f"    - 其他可能：{'；'.join(f.alternatives)}")
        lines.append("")
    if report.segments:
        lines.append("**分段对照（参考时间 → 对比时间）**")
        for s in report.segments:
            tr = "—" if s["tempo_ratio"] is None else f"{s['tempo_ratio']:.2f}"
            lz = "—" if s["loudness_z_diff"] is None else f"{s['loudness_z_diff']:+.2f}"
            gap = " ·含结构差异" if s["contains_gap"] else ""
            lines.append(
                f"- {fmt_time(s['ref_start_s'])}–{fmt_time(s['ref_end_s'])} → "
                f"{fmt_time(s['cand_start_s'])}–{fmt_time(s['cand_end_s'])}：速度比 {tr}，相对力度 {lz}{gap}")
    return "\n".join(lines).rstrip() + "\n"
