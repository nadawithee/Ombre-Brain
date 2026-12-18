"""音频理解模型适配器基类。新增模型只需实现 ``analyze``，并把输出交给 ``parsing.parse_model_output``。"""

from __future__ import annotations

import abc
import enum
from dataclasses import dataclass
from typing import Optional

from ..schema import AnalysisRequest, ModelAnalysis


class CostTier(str, enum.Enum):
    LOCAL = "local"          # 本地计算，无外部调用
    FREE = "free"            # 免费额度内（可能被限流）
    PAID = "paid"            # 产生费用 —— 默认禁用


@dataclass(frozen=True)
class Capabilities:
    max_duration_s: Optional[float] = None    # None = 不限
    max_bytes: Optional[int] = None
    supports_timestamps: bool = True
    native_audio: bool = True                 # False = 不真正"听"音频（如 features_only）
    cost_tier: CostTier = CostTier.FREE
    supported_mime: tuple[str, ...] = (
        "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/flac",
        "audio/ogg", "audio/aac", "audio/aiff", "audio/mp4",
    )


class AudioModelAdapter(abc.ABC):
    name: str = "base"
    model: str = ""
    # 先验可靠度：用于置信度融合（可由离线评测更新）
    reliability_prior: float = 0.6

    @property
    @abc.abstractmethod
    def capabilities(self) -> Capabilities: ...

    def is_configured(self) -> bool:
        return True

    @abc.abstractmethod
    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis: ...

    async def aclose(self) -> None:  # pragma: no cover - 默认无资源
        return None
