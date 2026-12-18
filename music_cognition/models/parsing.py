"""
鲁棒解析模型输出。

音频分析"失败"的大量案例其实是解析失败：模型返回 ```json 代码块、尾逗号、
单引号、截断的 JSON、"1:23" 这种时间戳或 "约 120 BPM" 这种值。这里统一兜底。
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .errors import InvalidResponse
from .schema import VERIFIABLE_ATTRIBUTES, Claim, ClaimKind

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_TS_RE = re.compile(r"^\s*(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*$")
_SEC_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:s|sec|秒)?\s*$", re.I)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

_ATTR_ALIASES = {
    "bpm": "tempo", "速度": "tempo", "节奏": "tempo",
    "tonality": "key", "调": "key", "调性": "key",
    "scale": "mode", "调式": "mode",
    "length": "duration", "时长": "duration",
    "meter": "time_signature", "拍号": "time_signature",
    "vocal": "vocals", "voice": "vocals", "人声": "vocals",
    "instruments": "instrument", "乐器": "instrument",
    "structure": "section", "段落": "section",
    "moment": "event", "事件": "event",
    "dynamic": "dynamics", "力度": "dynamics", "energy": "dynamics",
}


def extract_json(text: str) -> Any:
    """从模型文本中提取第一个 JSON 对象/数组。失败抛 InvalidResponse。"""
    if text is None or not str(text).strip():
        raise InvalidResponse("empty model response")
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        for attempt in (cand, _balanced_slice(cand)):
            if not attempt:
                continue
            for fixer in (lambda s: s, _soft_fix):
                try:
                    return json.loads(fixer(attempt))
                except (json.JSONDecodeError, ValueError):
                    continue
        # 截断在字符串/转义中间：回退到最后一个完整对象再补齐
        salvaged = _salvage_truncated(cand)
        if salvaged is not None:
            return salvaged
    raise InvalidResponse(f"model output is not JSON: {text[:200]!r}")


def _balanced_slice(s: str) -> Optional[str]:
    """截取第一个配平的 {...} 或 [...]；若被截断则尝试补齐括号。"""
    start = next((i for i, ch in enumerate(s) if ch in "{["), None)
    if start is None:
        return None
    stack, in_str, esc = [], False, False
    for i in range(start, len(s)):
        ch = s[i]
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
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack:
                stack.pop()
            if not stack:
                return s[start:i + 1]
    # 截断：补齐
    body = s[start:]
    if in_str:
        body += '"'
    body = re.sub(r",\s*$", "", body.rstrip())
    return body + "".join(reversed(stack))


def _salvage_truncated(s: str, max_tries: int = 50) -> Any:
    if "{" not in s and "[" not in s:
        return None
    end = len(s)
    for _ in range(max_tries):
        end = s.rfind("}", 0, end)
        if end <= 0:
            return None
        sliced = _balanced_slice(s[: end + 1])
        if sliced:
            try:
                return json.loads(_soft_fix(sliced))
            except (json.JSONDecodeError, ValueError):
                pass
    return None


def _soft_fix(s: str) -> str:
    s = _TRAILING_COMMA_RE.sub(r"\1", s)
    s = s.replace("“", '"').replace("”", '"')
    s = re.sub(r"\bTrue\b", "true", s)
    s = re.sub(r"\bFalse\b", "false", s)
    s = re.sub(r"\bNone\b", "null", s)
    return s


def parse_timestamp(v: Any) -> Optional[float]:
    """'1:23' / '01:02:03' / '83' / '83s' / 83.0 → 秒。无法解析返回 None。"""
    if v is None or v == "" or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v >= 0 else None
    s = str(v).strip()
    if s.lower() in ("null", "none", "n/a", "-"):
        return None
    m = _TS_RE.match(s)
    if m:
        h = int(m.group(1) or 0)
        return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = _SEC_RE.match(s)
    if m:
        return float(m.group(1))
    return None


def parse_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if v is None:
        return None
    m = _NUM_RE.search(str(v))
    return float(m.group()) if m else None


def normalize_attribute(a: Any) -> Optional[str]:
    if not a or str(a).lower() in ("null", "none"):
        return None
    a = str(a).strip().lower().replace(" ", "_")
    a = _ATTR_ALIASES.get(a, a)
    return a if a in VERIFIABLE_ATTRIBUTES else a


def _clamp01(x: Any) -> Optional[float]:
    n = parse_number(x)
    if n is None:
        return None
    if n > 1.0 and n <= 100.0:   # 模型常给 85 表示 85%
        n = n / 100.0
    return max(0.0, min(1.0, n))


def parse_model_output(text: str) -> tuple[Optional[str], list[Claim], list[str]]:
    """返回 (summary, claims, warnings)。"""
    data = extract_json(text)
    warnings: list[str] = []
    if isinstance(data, list):
        data = {"claims": data}
    if not isinstance(data, dict):
        raise InvalidResponse("JSON root is not an object")
    raw_claims = data.get("claims") or data.get("observations") or data.get("analysis") or []
    if not isinstance(raw_claims, list):
        raise InvalidResponse("'claims' is not a list")
    claims: list[Claim] = []
    for i, rc in enumerate(raw_claims):
        if isinstance(rc, str):
            claims.append(Claim(text=rc))
            continue
        if not isinstance(rc, dict):
            warnings.append(f"claim[{i}] ignored: not an object")
            continue
        kind_raw = str(rc.get("kind") or rc.get("type") or "inferred").lower()
        kind = ClaimKind.AESTHETIC if kind_raw.startswith(("aesth", "subj", "审美", "主观")) else ClaimKind.INFERRED
        start = parse_timestamp(rc.get("start", rc.get("start_s", rc.get("time"))))
        end = parse_timestamp(rc.get("end", rc.get("end_s")))
        if start is not None and end is not None and end < start:
            warnings.append(f"claim[{i}] end<start, swapped")
            start, end = end, start
        text = rc.get("text") or rc.get("description") or rc.get("claim") or ""
        if not text:
            warnings.append(f"claim[{i}] ignored: no text")
            continue
        claims.append(Claim(
            text=str(text),
            kind=kind,
            attribute=normalize_attribute(rc.get("attribute")),
            value=rc.get("value"),
            start_s=start,
            end_s=end,
            evidence=rc.get("evidence"),
            model_confidence=_clamp01(rc.get("confidence")),
        ))
    summary = data.get("summary")
    return (str(summary) if summary else None), claims, warnings
