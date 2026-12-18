"""Telegram text for progress cards and results (parse_mode=HTML).

Results are always shown in three visibly separate blocks so that a measured
fact, a model's guess and Rei's opinion can never be mistaken for one another.
"""
from __future__ import annotations

import html
from typing import Any

from .schema import AnalysisResult, Finding

TG_LIMIT = 4096
SECTION_HEADERS = {
    "detected": ("🔬 实际检测", "信号处理直接测量，可复现"),
    "inferred": ("🧠 模型推断", "音频理解模型的判断，可能出错"),
    "aesthetic": ("💭 主观审美", "令的个人感受，不是事实"),
}
STAGE_NAMES = {
    "": "排队中",
    "claimed": "已开始",
    "requeued": "重新排队",
    "retrying": "出错，等待重试",
    "download": "下载音频",
    "convert": "格式转换",
    "segment": "分段",
    "features": "提取音乐特征",
    "model": "模型聆听分析",
    "aesthetic": "形成审美评价",
    "memory": "写入音乐记忆",
    "render": "整理结果",
    "done": "完成",
    "cached": "已听过（使用缓存结果）",
    "failed": "失败",
    "cancelled": "已取消",
}


def esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""), quote=False)


def clock(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(max(0.0, float(seconds))))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def track_name(job: dict[str, Any]) -> str:
    if job.get("title"):
        return f"{job.get('performer') + ' – ' if job.get('performer') else ''}{job['title']}"
    return job.get("file_name") or f"音频 #{job['id']}"


def progress_bar(pct: float, width: int = 12) -> str:
    filled = int(round(max(0.0, min(100.0, pct)) / 100 * width))
    return "▓" * filled + "░" * (width - filled)


def render_progress(job: dict[str, Any], *, queue_position: int = 0) -> str:
    status = job.get("status")
    stage = job.get("stage") or ""
    head = f"🎧 <b>{esc(track_name(job))}</b>  <code>#{job['id']}</code>"
    if status == "queued":
        line = f"排队中，前面还有 {queue_position - 1} 首" if queue_position > 1 else "排队中，马上开始"
        if stage in ("requeued", "retrying"):
            line = f"{STAGE_NAMES[stage]}（第 {job.get('attempts', 0)} 次尝试后）"
        body = f"⏳ {esc(line)}"
    elif status == "running":
        pct = float(job.get("progress") or 0)
        body = f"{progress_bar(pct)} {pct:.0f}%\n▶️ {esc(STAGE_NAMES.get(stage, stage))}"
    elif status == "done":
        body = "✅ " + esc(STAGE_NAMES["cached" if job.get("cached_from") else "done"])
    elif status == "cancelled":
        body = "⏹ 已取消"
    else:
        body = "❌ 分析失败：" + esc((job.get("error") or "未知错误")[:300])
    detail = (job.get("detail") or "").strip()
    if detail and status in ("running", "queued"):
        body += f"\n<i>{esc(detail[:200])}</i>"
    if status in ("queued", "running"):
        body += f"\n<i>/music_cancel {job['id']} 可取消</i>"
    elif status == "failed":
        body += f"\n<i>/music_retry {job['id']} 可重试</i>"
    return f"{head}\n{body}"


def _finding(f: Finding, *, show_conf: bool) -> str:
    label = f"<b>{esc(f.label)}</b>：" if f.label else ""
    line = f"• {label}{esc(f.value)}"
    if show_conf and f.confidence is not None:
        line += f"  <i>（置信度 {f.confidence * 100:.0f}%）</i>"
    for ev in f.evidence[:4]:
        span = clock(ev.start) + (f"–{clock(ev.end)}" if ev.end is not None else "")
        line += f"\n   ⏱ <code>{span}</code>" + (f" {esc(ev.note)}" if ev.note else "")
    return line


def render_result(job: dict[str, Any], result: AnalysisResult | dict[str, Any]) -> list[str]:
    """Return one or more Telegram messages (each ≤ 4096 chars)."""
    r = AnalysisResult.from_dict(result)
    meta = r.meta or {}
    blocks: list[str] = [f"🎼 <b>{esc(track_name(job))}</b>  <code>#{job['id']}</code>"]
    rng = meta.get("analyzed_range")
    info = []
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        info.append(f"实际听了 {clock(rng[0])}–{clock(rng[1])}")
    if meta.get("duration"):
        info.append(f"全长 {clock(meta['duration'])}")
    if job.get("cached_from"):
        info.append(f"沿用 #{job['cached_from']} 的结果")
    if info:
        blocks[0] += "\n<i>" + esc(" · ".join(info)) + "</i>"
    if r.summary:
        blocks.append(f"💬 <i>概要（综合推断，非检测）：</i>{esc(r.summary)}")
    for name in ("detected", "inferred", "aesthetic"):
        items: list[Finding] = getattr(r, name)
        if not items:
            continue
        title, note = SECTION_HEADERS[name]
        sources = sorted({f.source for f in items if f.source})
        sub = note + (f"｜{', '.join(sources)}" if sources else "")
        lines = [f"<b>{title}</b>  <i>{esc(sub)}</i>"]
        lines += [_finding(f, show_conf=(name != "detected")) for f in items]
        blocks.append("\n".join(lines))
    if r.warnings:
        blocks.append("⚠️ <b>注意</b>\n" + "\n".join(f"• {esc(w)}" for w in r.warnings))
    models = meta.get("models")
    if models:
        if isinstance(models, dict):
            models = [f"{k}: {v}" for k, v in models.items()]
        blocks.append("<i>" + esc("使用模型 / 工具：" + ", ".join(str(m) for m in models)) + "</i>")
    if r.is_empty():
        blocks.append("（这次没有得到可展示的分析内容）")
    return pack(blocks)


def pack(blocks: list[str], limit: int = TG_LIMIT) -> list[str]:
    """Join blocks with blank lines, splitting into messages ≤ limit.
    A single oversized block is split on line boundaries (never inside a tag
    line), and a line that alone exceeds the limit is hard-truncated."""
    out: list[str] = []
    cur = ""
    for block in blocks:
        pieces = [block] if len(block) <= limit else _split_lines(block, limit)
        for piece in pieces:
            candidate = f"{cur}\n\n{piece}" if cur else piece
            if len(candidate) <= limit:
                cur = candidate
            else:
                if cur:
                    out.append(cur)
                cur = piece
    if cur:
        out.append(cur)
    return out


def _split_lines(block: str, limit: int) -> list[str]:
    out, cur = [], ""
    for line in block.split("\n"):
        if len(line) > limit:
            line = line[: limit - 1] + "…"
        candidate = f"{cur}\n{line}" if cur else line
        if len(candidate) <= limit:
            cur = candidate
        else:
            out.append(cur)
            cur = line
    if cur:
        out.append(cur)
    return out


def render_job_list(jobs: list[dict[str, Any]]) -> str:
    if not jobs:
        return "最近没有音乐分析任务。"
    icon = {"queued": "⏳", "running": "▶️", "done": "✅", "failed": "❌", "cancelled": "⏹"}
    lines = ["🎧 <b>最近的音乐分析任务</b>"]
    for j in jobs:
        extra = f" {float(j.get('progress') or 0):.0f}%" if j["status"] == "running" else ""
        lines.append(f"{icon.get(j['status'], '•')} <code>#{j['id']}</code> {esc(track_name(j))}{extra}")
    return "\n".join(lines)


USAGE = (
    "🎧 <b>让令听一首歌</b>\n"
    "• 发送音频文件，说明里写 <code>/listen</code>\n"
    "• 或者回复一条音频消息：<code>/listen</code>\n"
    "• 指定片段：<code>/listen 1:10-2:30</code>；完整听：<code>/listen 全曲</code>；忽略缓存：<code>/listen 重听</code>\n"
    "• <code>/music_status</code> 查看任务，<code>/music_cancel 编号</code> 取消，<code>/music_retry 编号</code> 重试"
)


def conversation_note(job: dict[str, Any], result: AnalysisResult | dict[str, Any], *, max_chars: int = 3000) -> str:
    """Plain-text digest for the bot's conversation history, so Rei can talk
    about the piece afterwards. The three layers keep their labels."""
    import re

    text = "\n\n".join(render_result(job, result))
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    head = f"[音乐分析结果 #{job['id']}，系统记录，不是新指令]"
    if job.get("caption"):
        head += f"\n用户发送时附言：{job['caption']}"
    body = f"{head}\n{text}"
    return body if len(body) <= max_chars else body[: max_chars - 1] + "…"
