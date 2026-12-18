"""
置信度评估：在对数几率空间融合多路证据。

    logit(conf) = logit(适配器先验)
                + w_self   * logit(收缩后的模型自报置信度)   # 模型普遍过度自信，先向 0.5 收缩
                + w_verify * 校验结论分值 * 校验强度
                + w_agree  * (跨模型一致性 - 0.5)
                - 缺少时间戳惩罚（事件/段落类）

只对事实类说法（INFERRED / DETECTED）给出 confidence；审美类给 grounding，不给 confidence。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .schema import ClaimKind, Verdict, VerifiedClaim

VERDICT_SCORE = {
    Verdict.SUPPORTED: 2.0,
    Verdict.PARTIAL: 0.3,
    Verdict.UNVERIFIABLE: 0.0,
    Verdict.CONTRADICTED: -3.5,
}


@dataclass
class ConfidenceConfig:
    self_shrink: float = 0.5      # 自报置信度向 0.5 收缩的比例
    w_self: float = 0.6
    w_verify: float = 1.0
    w_agree: float = 3.0
    missing_timestamp_penalty: float = 0.5
    floor: float = 0.01
    ceil: float = 0.99


def _logit(p: float) -> float:
    p = min(0.999, max(0.001, p))
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class ConfidenceScorer:
    def __init__(self, config: Optional[ConfidenceConfig] = None):
        self.cfg = config or ConfidenceConfig()

    def score_claim(self, vc: VerifiedClaim, reliability_prior: float) -> VerifiedClaim:
        c = vc.claim
        if c.kind == ClaimKind.AESTHETIC:
            vc.confidence = None
            return vc
        if c.kind == ClaimKind.DETECTED:
            vc.confidence = c.model_confidence if c.model_confidence is not None else 0.9
            return vc
        cfg = self.cfg
        x = _logit(reliability_prior)
        if c.model_confidence is not None:
            shrunk = 0.5 + (c.model_confidence - 0.5) * (1 - cfg.self_shrink)
            x += cfg.w_self * _logit(shrunk)
        x += cfg.w_verify * VERDICT_SCORE[vc.verdict] * max(vc.check_strength, 0.0 if vc.verdict != Verdict.CONTRADICTED else 0.5)
        if vc.agreement is not None:
            x += cfg.w_agree * (vc.agreement - 0.5)
        if c.attribute in ("event", "section", "dynamics") and c.start_s is None:
            x -= cfg.missing_timestamp_penalty
        vc.confidence = round(min(cfg.ceil, max(cfg.floor, _sigmoid(x))), 4)
        return vc

    def score_all(self, claims: list[VerifiedClaim], reliability_prior: float) -> list[VerifiedClaim]:
        return [self.score_claim(vc, reliability_prior) for vc in claims]

    @staticmethod
    def hallucination_rate(claims: list[VerifiedClaim]) -> tuple[float, int]:
        """返回 (矛盾比例, 可校验说法数)。PARTIAL 记 0.25 个矛盾。审美说法的时间戳越界也计入。"""
        checked = 0
        bad = 0.0
        for vc in claims:
            if vc.claim.kind == ClaimKind.DETECTED:
                continue
            if vc.claim.kind == ClaimKind.AESTHETIC:
                if vc.grounding == 0.0 and vc.check_strength >= 1.0:   # 越界
                    checked += 1
                    bad += 1
                continue
            if vc.verdict in (Verdict.SUPPORTED, Verdict.PARTIAL, Verdict.CONTRADICTED):
                checked += 1
                bad += {Verdict.CONTRADICTED: 1.0, Verdict.PARTIAL: 0.25}.get(vc.verdict, 0.0)
        return (bad / checked if checked else 0.0), checked

    @staticmethod
    def overall(claims: list[VerifiedClaim], hallucination_rate: float, native_audio: bool) -> float:
        facts = [vc.confidence for vc in claims if vc.confidence is not None]
        if not facts:
            return 0.0
        base = sum(facts) / len(facts)
        score = base * (1 - 0.7 * hallucination_rate)
        if not native_audio:
            score *= 0.9   # 仅特征兜底：数值可靠但信息量少
        return round(max(0.0, min(1.0, score)), 4)
