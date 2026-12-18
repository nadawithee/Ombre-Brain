"""
模型路由与自动降级。

降级链按配置顺序尝试，例如 gemini → openai_compat → features_only。每个适配器：
  1. 资格检查（跳过不记失败）：未配置 / 付费未允许 / 熔断打开 / 当日预算耗尽 / 音频超长或过大
  2. 可重试错误（限流、超时、5xx、非 JSON）指数退避重试，尊重 Retry-After
  3. 不可重试错误（额度耗尽、参数错误、模型下线、格式不支持）立即降级
  4. 成功后做幻觉检测；幻觉率超阈值 → 质量降级到下一个适配器（保留结果作候选）
全部失败时：若有候选，返回幻觉率最低的那个并附警告；否则抛 AllAdaptersFailed。
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

from .adapters.base import AudioModelAdapter, CostTier
from .agreement import apply_agreement
from .confidence import ConfidenceScorer
from .errors import AdapterError, AllAdaptersFailed, NotConfigured, UnsupportedInput
from .hallucination import HallucinationDetector
from .schema import AnalysisRequest, AttemptRecord, ModelAnalysis, VerifiedAnalysis

log = logging.getLogger("music_cognition.models")


@dataclass
class RouterConfig:
    allow_paid: bool = False                 # 默认禁止付费适配器 —— 不产生第三方费用
    max_retries: int = 2                     # 每个适配器的额外重试次数
    backoff_base_s: float = 1.0
    backoff_max_s: float = 30.0
    breaker_threshold: int = 3               # 连续失败 N 次打开熔断
    breaker_cooldown_s: float = 300.0
    max_hallucination_rate: float = 0.5      # 超过即质量降级
    min_checked_for_quality: int = 2         # 可校验说法少于此数时不做质量降级
    deadline_s: float = 600.0                # 整个路由的总时限
    daily_budget: dict[str, int] = field(default_factory=dict)   # {"gemini": 200}
    budget_state_path: Optional[str] = None  # 预算计数持久化（JSON），None = 仅内存
    cross_check: bool = False                # 用下一个可用的原生音频适配器做一致性参照（额外一次调用）


class CircuitBreaker:
    def __init__(self, threshold: int, cooldown_s: float, clock: Callable[[], float]):
        self.threshold, self.cooldown, self.clock = threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: Optional[float] = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if self.clock() - self.opened_at >= self.cooldown:
            return True   # half-open：放行一次试探
        return False

    def record_success(self) -> None:
        self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self.clock()


class DailyBudget:
    def __init__(self, limits: dict[str, int], path: Optional[str], today: Callable[[], str]):
        self.limits, self.path, self.today = limits, path, today
        self.state: dict = {"date": today(), "counts": {}}
        if path and Path(path).is_file():
            try:
                self.state = json.loads(Path(path).read_text("utf-8"))
            except (OSError, json.JSONDecodeError):
                pass

    def _roll(self) -> None:
        if self.state.get("date") != self.today():
            self.state = {"date": self.today(), "counts": {}}

    def allow(self, name: str) -> bool:
        self._roll()
        lim = self.limits.get(name)
        return lim is None or self.state["counts"].get(name, 0) < lim

    def spend(self, name: str) -> None:
        self._roll()
        self.state["counts"][name] = self.state["counts"].get(name, 0) + 1
        if self.path:
            tmp = Path(self.path).with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state), "utf-8")
            os.replace(tmp, self.path)


class ModelRouter:
    def __init__(
        self,
        adapters: list[AudioModelAdapter],
        *,
        config: Optional[RouterConfig] = None,
        detector: Optional[HallucinationDetector] = None,
        scorer: Optional[ConfidenceScorer] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        today: Callable[[], str] = lambda: _dt.date.today().isoformat(),
    ):
        if not adapters:
            raise ValueError("at least one adapter required")
        self.adapters = adapters
        self.cfg = config or RouterConfig()
        self.detector = detector or HallucinationDetector()
        self.scorer = scorer or ConfidenceScorer()
        self.clock, self.sleep = clock, sleep
        self.breakers = {a.name: CircuitBreaker(self.cfg.breaker_threshold, self.cfg.breaker_cooldown_s, clock)
                         for a in adapters}
        self.budget = DailyBudget(self.cfg.daily_budget, self.cfg.budget_state_path, today)

    # ------------------------------------------------------------------
    def _skip_reason(self, a: AudioModelAdapter, req: AnalysisRequest) -> Optional[str]:
        caps = a.capabilities
        if not a.is_configured():
            return "not_configured"
        if caps.cost_tier == CostTier.PAID and not self.cfg.allow_paid:
            return "paid_disabled"
        if not self.breakers[a.name].allow():
            return "circuit_open"
        if not self.budget.allow(a.name):
            return "daily_budget_exhausted"
        if req.segment_start_s is not None and req.segment_end_s is not None:
            dur = req.segment_end_s - req.segment_start_s   # 只分析片段时按片段长度判断
        else:
            dur = req.duration_s or (req.features.duration_s if req.features else None)
        if caps.max_duration_s and dur and dur > caps.max_duration_s:
            return f"audio_too_long({dur:.0f}s>{caps.max_duration_s:.0f}s)"
        if caps.max_bytes and caps.native_audio:
            try:
                if os.path.getsize(req.audio_path) > caps.max_bytes:
                    return "audio_too_large"
            except OSError:
                pass
        if not caps.native_audio and req.features is None:
            return "no_features"
        return None

    async def _call_with_retries(self, a: AudioModelAdapter, req: AnalysisRequest,
                                 attempts: list[AttemptRecord], deadline: float) -> Optional[ModelAnalysis]:
        breaker = self.breakers[a.name]
        for i in range(self.cfg.max_retries + 1):
            if self.clock() > deadline:
                attempts.append(AttemptRecord(a.name, False, "router deadline exceeded", "Deadline"))
                return None
            t0 = self.clock()
            try:
                if a.capabilities.cost_tier != CostTier.LOCAL:
                    self.budget.spend(a.name)
                result = await a.analyze(req)
                breaker.record_success()
                attempts.append(AttemptRecord(a.name, True, latency_s=self.clock() - t0))
                return result
            except AdapterError as e:
                attempts.append(AttemptRecord(a.name, False, str(e)[:300], type(e).__name__, self.clock() - t0))
                log.warning("adapter %s failed (%s): %s", a.name, type(e).__name__, e)
                if isinstance(e, (NotConfigured, UnsupportedInput)):
                    return None   # 输入/配置问题，不算服务故障
                breaker.record_failure()
                if not e.retriable or i == self.cfg.max_retries or not breaker.allow():
                    return None
                delay = e.retry_after_s if e.retry_after_s is not None else min(
                    self.cfg.backoff_max_s, self.cfg.backoff_base_s * (2 ** i)) * (0.8 + 0.4 * random.random())
                if self.clock() + delay > deadline:
                    return None
                await self.sleep(delay)
            except Exception as e:  # 适配器 bug 不应拖垮整个路由
                breaker.record_failure()
                attempts.append(AttemptRecord(a.name, False, repr(e)[:300], "UnexpectedError", self.clock() - t0))
                log.exception("adapter %s crashed", a.name)
                return None
        return None

    def _verify(self, a: AudioModelAdapter, ma: ModelAnalysis, req: AnalysisRequest,
                attempts, degraded: bool) -> VerifiedAnalysis:
        verified = self.detector.verify(ma.claims, req.features)
        return self._finish(a, ma, verified, req, attempts, degraded)

    def _finish(self, a, ma, verified, req, attempts, degraded) -> VerifiedAnalysis:
        self.scorer.score_all(verified, a.reliability_prior)
        rate, _ = self.scorer.hallucination_rate(verified)
        return VerifiedAnalysis(
            provider=ma.provider, model=ma.model, claims=verified,
            hallucination_rate=rate,
            overall_confidence=self.scorer.overall(verified, rate, a.capabilities.native_audio),
            degraded=degraded, attempts=list(attempts), summary=ma.summary,
            warnings=list(ma.warnings), features=req.features,
        )

    # ------------------------------------------------------------------
    async def analyze(self, req: AnalysisRequest) -> VerifiedAnalysis:
        attempts: list[AttemptRecord] = []
        deadline = self.clock() + self.cfg.deadline_s
        candidates: list[tuple[VerifiedAnalysis, AudioModelAdapter, ModelAnalysis]] = []
        first_eligible: Optional[str] = None

        for idx, a in enumerate(self.adapters):
            reason = self._skip_reason(a, req)
            if reason:
                attempts.append(AttemptRecord(a.name, False, reason, "Skipped"))
                continue
            first_eligible = first_eligible or a.name
            ma = await self._call_with_retries(a, req, attempts, deadline)
            if ma is None:
                continue
            degraded = a.name != self.adapters[0].name
            va = self._verify(a, ma, req, attempts, degraded)
            rate, checked = self.scorer.hallucination_rate(va.claims)
            if (rate > self.cfg.max_hallucination_rate and checked >= self.cfg.min_checked_for_quality
                    and idx < len(self.adapters) - 1):
                attempts[-1].rejected_for_quality = True
                log.warning("adapter %s rejected: hallucination rate %.0f%% over %d checks", a.name, rate * 100, checked)
                candidates.append((va, a, ma))
                continue
            if self.cfg.cross_check and a.capabilities.native_audio:
                va = await self._cross_check(va, a, ma, req, attempts, deadline, idx)
            va.attempts = list(attempts)
            return va

        if candidates:
            va, a, ma = min(candidates, key=lambda t: t[0].hallucination_rate)
            va.attempts = list(attempts)
            va.warnings.append(
                f"all adapters exceeded hallucination threshold; returning least-bad ({a.name}, "
                f"{va.hallucination_rate:.0%})")
            return va
        raise AllAdaptersFailed(attempts)

    async def _cross_check(self, va, a, ma, req, attempts, deadline, idx) -> VerifiedAnalysis:
        for ref in self.adapters[idx + 1:]:
            if not ref.capabilities.native_audio or self._skip_reason(ref, req):
                continue
            ref_ma = await self._call_with_retries(ref, req, attempts, deadline)
            if ref_ma is None:
                continue
            verified = apply_agreement(self.detector.verify(ma.claims, req.features), ref_ma.claims)
            out = self._finish(a, ma, verified, req, attempts, va.degraded)
            out.warnings.append(f"cross-checked against {ref.name}")
            return out
        return va

    async def aclose(self) -> None:
        for a in self.adapters:
            await a.aclose()
