"""脚本化的假适配器：测试与离线开发用，绝不访问网络。"""

from __future__ import annotations

from typing import Iterable, Union

from ..parsing import parse_model_output
from ..schema import AnalysisRequest, ModelAnalysis
from .base import AudioModelAdapter, Capabilities, CostTier

Step = Union[str, dict, BaseException, ModelAnalysis]


class MockAudioAdapter(AudioModelAdapter):
    """
    ``script`` 中的每一项依次作为一次 analyze 的结果：
      * str          → 当作模型原始文本，走真实解析流程
      * dict         → json.dumps 后同上
      * Exception    → 抛出
      * ModelAnalysis→ 原样返回
    脚本用完后重复最后一项。
    """

    def __init__(self, name: str = "mock", script: Iterable[Step] = (), *,
                 cost_tier: CostTier = CostTier.LOCAL, max_duration_s=None,
                 reliability_prior: float = 0.6, configured: bool = True):
        self.name = name
        self.model = f"{name}-model"
        self.script = list(script)
        self.calls = 0
        self.requests: list[AnalysisRequest] = []
        self.reliability_prior = reliability_prior
        self._configured = configured
        self._caps = Capabilities(max_duration_s=max_duration_s, cost_tier=cost_tier)

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def is_configured(self) -> bool:
        return self._configured

    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis:
        self.requests.append(request)
        step = self.script[min(self.calls, len(self.script) - 1)] if self.script else {"claims": []}
        self.calls += 1
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, ModelAnalysis):
            return step
        if isinstance(step, dict):
            import json
            step = json.dumps(step, ensure_ascii=False)
        summary, claims, warns = parse_model_output(step)
        return ModelAnalysis(provider=self.name, model=self.model, claims=claims,
                             summary=summary, raw_text=step, warnings=warns)
