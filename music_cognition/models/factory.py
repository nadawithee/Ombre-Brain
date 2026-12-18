"""
从环境变量构建默认路由器。

    MUSIC_MODEL_CHAIN      逗号分隔的降级链，默认 "gemini,openai_compat,features_only"
    MUSIC_ALLOW_PAID       1 = 允许 cost_tier=paid 的适配器（默认 0，不产生费用）
    GEMINI_API_KEY         Gemini key（缺失则自动跳过 gemini）
    MUSIC_GEMINI_MODEL     默认 gemini-2.5-flash
    MUSIC_GEMINI_TIER      free | paid（若该 key 绑定了计费项目，请设为 paid）
    MUSIC_OAI_BASE_URL / MUSIC_OAI_API_KEY / MUSIC_OAI_MODEL / MUSIC_OAI_TIER
    MUSIC_DAILY_BUDGET     例如 "gemini=200,openai_compat=50"
    MUSIC_BUDGET_STATE     预算计数文件路径（可选）
    MUSIC_MAX_HALLUCINATION 默认 0.5
    MUSIC_CROSS_CHECK      1 = 用第二个模型做一致性校验（多一次调用）
"""

from __future__ import annotations

import os
from typing import Optional

from .adapters.base import AudioModelAdapter, CostTier
from .adapters.features_only import FeaturesOnlyAdapter
from .adapters.gemini import GeminiAudioAdapter
from .adapters.openai_compat import OpenAICompatAudioAdapter
from .router import ModelRouter, RouterConfig


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _budget(s: str) -> dict[str, int]:
    out = {}
    for part in filter(None, (p.strip() for p in s.split(","))):
        k, _, v = part.partition("=")
        if v.strip().isdigit():
            out[k.strip()] = int(v)
    return out


def build_adapter(name: str) -> AudioModelAdapter:
    if name == "gemini":
        return GeminiAudioAdapter(cost_tier=CostTier(os.environ.get("MUSIC_GEMINI_TIER", "free")))
    if name == "openai_compat":
        return OpenAICompatAudioAdapter(cost_tier=CostTier(os.environ.get("MUSIC_OAI_TIER", "paid")))
    if name == "features_only":
        return FeaturesOnlyAdapter()
    raise ValueError(f"unknown adapter '{name}'")


def build_router(env_chain: Optional[str] = None) -> ModelRouter:
    chain = env_chain or os.environ.get("MUSIC_MODEL_CHAIN", "gemini,openai_compat,features_only")
    adapters = [build_adapter(n.strip()) for n in chain.split(",") if n.strip()]
    cfg = RouterConfig(
        allow_paid=_flag("MUSIC_ALLOW_PAID"),
        daily_budget=_budget(os.environ.get("MUSIC_DAILY_BUDGET", "")),
        budget_state_path=os.environ.get("MUSIC_BUDGET_STATE") or None,
        max_hallucination_rate=float(os.environ.get("MUSIC_MAX_HALLUCINATION", "0.5")),
        cross_check=_flag("MUSIC_CROSS_CHECK"),
    )
    return ModelRouter(adapters, config=cfg)
