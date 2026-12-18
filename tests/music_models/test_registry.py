import asyncio
import sys
import types

import pytest

from music_cognition.models import (
    AnalysisRequest, AudioModelAdapter, Capabilities, CostTier, ModelAnalysis, RateLimited,
    build_router, parse_model_output, register_adapter, registered_adapters, unregister_adapter,
)
from music_cognition.models.factory import build_adapter

from .helpers import GOOD


class SongIdProvider(AudioModelAdapter):
    """模拟第 3 项的 agy 听歌 provider：按网易云 song_id 听，不需要本地文件。"""

    name = "agy"
    model = "agy-cli"
    reliability_prior = 0.7

    def __init__(self, script=None):
        self.script = list(script or [GOOD])
        self.seen = []

    @property
    def capabilities(self):
        return Capabilities(max_duration_s=120, cost_tier=CostTier.FREE)

    async def analyze(self, req):
        self.seen.append(req.source_ids.get("netease_id"))
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        import json
        summary, claims, warns = parse_model_output(json.dumps(step, ensure_ascii=False))
        return ModelAnalysis(self.name, self.model, claims, summary, warnings=warns)


TEST_NAMES = ("agy_test", "agy_test2", "bad_test")


@pytest.fixture
def clean_registry():
    from music_cognition.models import factory
    saved = dict(factory._REGISTRY)
    for n in TEST_NAMES:
        unregister_adapter(n)
    yield
    factory._REGISTRY.clear()
    factory._REGISTRY.update(saved)   # 恢复其它模块（如 native_analysis 的 agy）的注册


def test_builtins_registered():
    assert {"gemini", "openai_compat", "features_only"} <= set(registered_adapters())


def test_register_and_use_in_chain(clean_registry, features, monkeypatch):
    p = SongIdProvider()
    register_adapter("agy_test", lambda: p)
    monkeypatch.setenv("MUSIC_MODEL_CHAIN", "agy_test,gemini,features_only")
    r = build_router()
    whole = asyncio.run(r.analyze(AnalysisRequest("", features=features, source_ids={"netease_id": "186016"})))
    assert whole.provider == "features_only"           # 200 s > provider 上限 120 s → 跳过
    assert whole.attempts[0].error.startswith("audio_too_long")
    seg = AnalysisRequest("", features=features, source_ids={"netease_id": "186016"},
                          segment_start_s=0, segment_end_s=120)
    out = asyncio.run(r.analyze(seg))
    assert out.provider == "agy_test" and p.seen == ["186016"]
    assert out.hallucination_rate == 0.0


def test_external_provider_falls_back(clean_registry, features, monkeypatch):
    register_adapter("agy_test", lambda: SongIdProvider([RateLimited("busy", retry_after_s=0)] * 5))
    r = build_router("agy_test,features_only")
    r.cfg.max_retries = 1
    out = asyncio.run(r.analyze(AnalysisRequest("", features=features)))
    assert out.provider == "features_only" and out.degraded


def test_duplicate_and_invalid_names(clean_registry):
    register_adapter("agy_test", SongIdProvider)
    with pytest.raises(ValueError):
        register_adapter("agy_test", SongIdProvider)
    register_adapter("agy_test", SongIdProvider, replace=True)
    for bad in ("", "a,b"):
        with pytest.raises(ValueError):
            register_adapter(bad, SongIdProvider)
    with pytest.raises(ValueError, match="registered"):
        build_adapter("nope")


def test_factory_must_return_adapter(clean_registry):
    register_adapter("bad_test", lambda: object())
    with pytest.raises(TypeError):
        build_adapter("bad_test")


def test_chain_name_overrides_adapter_name(clean_registry):
    register_adapter("agy_test2", SongIdProvider)
    assert build_adapter("agy_test2").name == "agy_test2"


def test_modules_self_register_via_env(clean_registry, monkeypatch, tmp_path):
    (tmp_path / "fake_agy_provider.py").write_text(
        "from music_cognition.models import register_adapter, FeaturesOnlyAdapter\n"
        "register_adapter('agy_test', FeaturesOnlyAdapter, replace=True)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MUSIC_ADAPTER_MODULES", "fake_agy_provider")
    r = build_router("agy_test,features_only")
    assert [a.name for a in r.adapters] == ["agy_test", "features_only"]
    sys.modules.pop("fake_agy_provider", None)
