"""统一的音频分析提示词。要求模型输出结构化 JSON，并自行区分推断与审美。"""

from __future__ import annotations

from .schema import AnalysisRequest

OUTPUT_SCHEMA_HINT = """\
{
  "summary": "一句话概述",
  "claims": [
    {
      "text": "自然语言描述",
      "kind": "inferred | aesthetic",
      "attribute": "tempo|key|mode|duration|time_signature|event|dynamics|vocals|instrument|section|null",
      "value": "数值或短语，例如 92、\\"A minor\\"、\\"drop\\"、true",
      "start": "MM:SS 或秒数，可为 null",
      "end": "MM:SS 或秒数，可为 null",
      "evidence": "你在音频中实际听到的、支撑这条说法的具体声音",
      "confidence": 0.0
    }
  ]
}"""

SYSTEM_PROMPT = """你是严谨的音乐听觉分析员。只描述你在音频中真正听到的东西。
规则：
1. 每条说法必须带时间戳（start/end，格式 MM:SS），无法定位时间的写 null。
2. kind=inferred 表示你对音乐事实的判断（速度、调性、乐器、段落、事件等）；kind=aesthetic 表示主观感受。不要混用。
3. 对不确定的内容给出较低 confidence（0~1），宁可说"不确定"也不要编造。
4. 不要猜测歌名、歌手、歌词原文，除非你清楚听到且非常确定。
5. 只输出 JSON，不要 markdown 代码块，不要多余文字。"""


def build_user_prompt(req: AnalysisRequest) -> str:
    parts = ["请分析这段音频，按以下 JSON 结构输出：", OUTPUT_SCHEMA_HINT]
    if req.segment_start_s is not None or req.segment_end_s is not None:
        parts.append(
            f"这是原曲从 {_fmt(req.segment_start_s or 0)} 开始的片段；"
            "时间戳请使用**片段内**相对时间。"
        )
    if req.duration_s:
        parts.append(f"音频时长约 {_fmt(req.duration_s)}，所有时间戳不得超过此时长。")
    lang = {"zh": "中文", "en": "English", "ja": "日本語"}.get(req.language, req.language)
    parts.append(f"text/evidence/summary 使用{lang}。")
    if req.extra_instructions:
        parts.append(req.extra_instructions)
    # 注意：故意**不**把客观特征数值放进 prompt —— 否则模型会照抄，交叉验证失去意义。
    return "\n\n".join(parts)


def _fmt(sec: float) -> str:
    sec = max(0.0, float(sec))
    m, s = divmod(int(round(sec)), 60)
    return f"{m:02d}:{s:02d}"
