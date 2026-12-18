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
    MUSIC_ADAPTER_MODULES  逗号分隔的模块名；构建前先 import，让外部 provider 自行注册
                           例如 "music_cognition.native_analysis.provider"

外部 provider 注册（例如第 3 项的 agy / Gemini 听歌模块）：

    from music_cognition.models import register_adapter
    register_adapter("agy", lambda: AntigravityAdapter(...))
    # 之后 MUSIC_MODEL_CHAIN="agy,gemini,features_only" 即可
"""

from __future__ import annotations

import importlib
import os
from typing import Callable, Optional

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


AdapterFactory = Callable[[], AudioModelAdapter]
_REGISTRY: dict[str, AdapterFactory] = {}


def register_adapter(name: str, factory: AdapterFactory, *, replace: bool = False) -> None:
    """
    注册一个 provider。factory 是无参可调用对象，返回 AudioModelAdapter 实例（构建路由器时才调用，
    所以可以在 factory 里读环境变量）。重名时默认报错，replace=True 覆盖。
    """
    if not name or "," in name:
        raise ValueError(f"invalid adapter name {name!r}")
    if name in _REGISTRY and not replace:
        raise ValueError(f"adapter '{name}' already registered (pass replace=True to override)")
    _REGISTRY[name] = factory


def unregister_adapter(name: str) -> None:
    _REGISTRY.pop(name, None)


def registered_adapters() -> list[str]:
    return sorted(_REGISTRY)


def load_adapter_modules(spec: Optional[str] = None) -> None:
    """import MUSIC_ADAPTER_MODULES 中列出的模块，让它们在 import 时调用 register_adapter。"""
    for mod in filter(None, (m.strip() for m in (spec if spec is not None else
                                                os.environ.get("MUSIC_ADAPTER_MODULES", "")).split(","))):
        importlib.import_module(mod)


def build_adapter(name: str) -> AudioModelAdapter:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown adapter '{name}' (registered: {', '.join(registered_adapters())})") from None
    adapter = factory()
    if not isinstance(adapter, AudioModelAdapter):
        raise TypeError(f"factory for '{name}' returned {type(adapter).__name__}, not AudioModelAdapter")
    if adapter.name != name:
        adapter.name = name   # 链里的名字就是熔断、预算、日志使用的名字
    return adapter


register_adapter("gemini", lambda: GeminiAudioAdapter(cost_tier=CostTier(os.environ.get("MUSIC_GEMINI_TIER", "free"))))
register_adapter("openai_compat", lambda: OpenAICompatAudioAdapter(cost_tier=CostTier(os.environ.get("MUSIC_OAI_TIER", "paid"))))
register_adapter("features_only", FeaturesOnlyAdapter)


def build_router(env_chain: Optional[str] = None) -> ModelRouter:
    load_adapter_modules()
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
