"""
把 music_cognition.native_analysis（第 3 项）的结果送进本层的幻觉检测与置信度评估。

第 3 项自带一个轻量校验器（时间戳越界、静默/BPM/人声冲突、歌词泄漏）。本层用完整的
ObjectiveFeatures（调性、能量曲线、段落、乐器概率等）再做一轮更深的交叉验证。
只依赖 ``AnalysisResult.to_dict()`` 的 JSON 形状，不 import native_analysis，两边可以独立演进。
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from .confidence import ConfidenceScorer
from .hallucination import FALL_EVENTS, LOUD_EVENTS, QUIET_EVENTS, RISE_EVENTS, HallucinationDetector
from .schema import Claim, ClaimKind, ObjectiveFeatures, VerifiedClaim

_CATEGORY_TO_ATTR = {
    "vocals": "vocals", "instrumentation": "instrument", "dynamics": "dynamics",
    "structure": "section", "rhythm": None, "harmony": None,
}
_NO_VOCAL = ("无人声", "没有人声", "纯音乐", "器乐", "instrumental", "no vocal", "without vocals")
_BPM = re.compile(r"\d{2,3}(?:\.\d+)?\s*(?:bpm|BPM)")
_KEY = re.compile(r"(?<![A-Za-z])[A-G]\s*[#♯b♭]?\s*(?:(?i:major|minor)|m(?![a-z])|大调|小调)")


def _event_word(text: str) -> Optional[str]:
    low = text.lower()
    for group in (LOUD_EVENTS, QUIET_EVENTS, RISE_EVENTS, FALL_EVENTS):
        for w in sorted(group, key=len, reverse=True):
            if w in low:
                return w
    return None


def claim_from_evidence(ev: dict) -> Claim:
    text = str(ev.get("observation", ""))
    cat = str(ev.get("category", "other")).lower()
    attr = _CATEGORY_TO_ATTR.get(cat)
    value: Any = None
    if cat == "rhythm" and _BPM.search(text):
        attr = "tempo"
    elif cat == "harmony" and _KEY.search(text):
        attr = "key"
    elif cat == "vocals":
        value = not any(w in text.lower() for w in _NO_VOCAL)
    elif cat == "dynamics":
        w = _event_word(text)
        if w in LOUD_EVENTS or w in QUIET_EVENTS:
            attr, value = "event", w
        elif w in RISE_EVENTS:
            value = "crescendo"
        elif w in FALL_EVENTS:
            value = "decrescendo"
        else:
            attr = None
    elif cat == "structure":
        w = _event_word(text)
        if w:
            attr, value = "event", w
    start, end = ev.get("start"), ev.get("end")
    return Claim(
        text=text, kind=ClaimKind.INFERRED, attribute=attr, value=value,
        start_s=float(start) if start is not None else None,
        end_s=float(end) if end is not None else None,
        evidence=text, model_confidence=ev.get("model_confidence"),
    )


def verify_native_result(
    result: dict | Iterable[dict],
    features: Optional[ObjectiveFeatures],
    *,
    reliability_prior: float = 0.65,
    detector: Optional[HallucinationDetector] = None,
    scorer: Optional[ConfidenceScorer] = None,
) -> tuple[list[VerifiedClaim], float]:
    """
    result: native_analysis 的 ``AnalysisResult.to_dict()``，或其中的 evidence 列表。
    返回 (逐条校验结果, 幻觉率)。上游校验器已拒绝（flags 含 "rejected"）的条目会被跳过。
    """
    evs = result.get("evidence", []) if isinstance(result, dict) else list(result)
    claims = [claim_from_evidence(e) for e in evs if "rejected" not in (e.get("flags") or [])]
    det = detector or HallucinationDetector()
    sc = scorer or ConfidenceScorer()
    verified = sc.score_all(det.verify(claims, features), reliability_prior)
    # 与上游校准值合并：被客观特征证实时取较高者，否则取较保守者
    from .schema import Verdict
    for vc, ev in zip(verified, [e for e in evs if "rejected" not in (e.get("flags") or [])]):
        upstream = ev.get("confidence")
        if upstream is None or vc.confidence is None:
            continue
        pick = max if vc.verdict == Verdict.SUPPORTED else min
        vc.confidence = round(pick(vc.confidence, float(upstream)), 4)
    rate, _ = sc.hallucination_rate(verified)
    return verified, rate
