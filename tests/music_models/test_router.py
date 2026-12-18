import asyncio
import json

import pytest

from music_cognition.models.adapters.base import CostTier
from music_cognition.models.adapters.features_only import FeaturesOnlyAdapter
from music_cognition.models.adapters.mock import MockAudioAdapter
from music_cognition.models.errors import (
    AllAdaptersFailed, ContentBlocked, InvalidResponse, PermanentError, QuotaExceeded, RateLimited,
    UnsupportedInput, Unavailable,
)
from music_cognition.models.router import ModelRouter, RouterConfig
from music_cognition.models.schema import AnalysisRequest, ClaimKind, Verdict

from .helpers import GOOD, HALLUCINATED, FakeClock


def make(adapters, **cfg):
    clk = FakeClock()
    r = ModelRouter(adapters, config=RouterConfig(**cfg), clock=clk, sleep=clk.sleep, today=lambda: "2026-12-18")
    return r, clk


def run(router, req):
    return asyncio.run(router.analyze(req))


@pytest.fixture
def req(audio_file, features):
    return AnalysisRequest(str(audio_file), features=features, duration_s=features.duration_s)


def test_primary_success_not_degraded(req):
    a = MockAudioAdapter("primary", [GOOD])
    r, _ = make([a, FeaturesOnlyAdapter()])
    out = run(r, req)
    assert out.provider == "primary" and not out.degraded
    assert out.hallucination_rate == 0.0
    assert out.overall_confidence > 0.7
    assert len(out.by_kind(ClaimKind.AESTHETIC)) == 1
    assert {vc.verdict for vc in out.by_kind(ClaimKind.INFERRED)} == {Verdict.SUPPORTED}


def test_retry_on_rate_limit_respects_retry_after(req):
    a = MockAudioAdapter("primary", [RateLimited("429", retry_after_s=7), GOOD])
    r, clk = make([a])
    out = run(r, req)
    assert out.provider == "primary" and a.calls == 2
    assert clk.sleeps == [7]
    assert [x.ok for x in out.attempts] == [False, True]


def test_exponential_backoff_then_fallback(req):
    a = MockAudioAdapter("primary", [Unavailable("503")])
    r, clk = make([a, FeaturesOnlyAdapter()], max_retries=2, backoff_base_s=1, breaker_threshold=10)
    out = run(r, req)
    assert a.calls == 3
    assert len(clk.sleeps) == 2 and clk.sleeps[1] > clk.sleeps[0]
    assert out.provider == "features_only" and out.degraded
    assert "degraded_to_features_only" in out.warnings


@pytest.mark.parametrize("exc", [QuotaExceeded("quota"), PermanentError("404 model"), ContentBlocked("SAFETY"),
                                 UnsupportedInput("m4a")])
def test_non_retriable_errors_fall_back_immediately(req, exc):
    a = MockAudioAdapter("primary", [exc])
    b = MockAudioAdapter("secondary", [GOOD])
    r, clk = make([a, b])
    out = run(r, req)
    assert a.calls == 1 and out.provider == "secondary" and clk.sleeps == []


def test_invalid_json_retried_once_then_success(req):
    a = MockAudioAdapter("primary", ["抱歉，我无法分析", GOOD])
    r, _ = make([a])
    out = run(r, req)
    assert a.calls == 2 and out.provider == "primary"
    assert out.attempts[0].error_type == "InvalidResponse"


def test_paid_adapters_skipped_by_default(req):
    paid = MockAudioAdapter("paid", [GOOD], cost_tier=CostTier.PAID)
    r, _ = make([paid, FeaturesOnlyAdapter()])
    out = run(r, req)
    assert paid.calls == 0 and out.provider == "features_only"
    assert out.attempts[0].error == "paid_disabled"
    r2, _ = make([paid, FeaturesOnlyAdapter()], allow_paid=True)
    assert run(r2, req).provider == "paid"


def test_unconfigured_skipped(req):
    a = MockAudioAdapter("nokey", [GOOD], configured=False)
    r, _ = make([a, FeaturesOnlyAdapter()])
    out = run(r, req)
    assert a.calls == 0 and out.attempts[0].error == "not_configured"


def test_too_long_audio_skipped(req):
    a = MockAudioAdapter("short", [GOOD], max_duration_s=60)
    r, _ = make([a, FeaturesOnlyAdapter()])
    out = run(r, req)
    assert a.calls == 0 and out.attempts[0].error.startswith("audio_too_long")


def test_quality_downgrade_on_hallucination(req):
    bad = MockAudioAdapter("bad", [HALLUCINATED])
    good = MockAudioAdapter("good", [GOOD])
    r, _ = make([bad, good])
    out = run(r, req)
    assert out.provider == "good" and out.degraded
    assert out.attempts[0].rejected_for_quality


def test_all_hallucinating_returns_least_bad_with_warning(req):
    bad = MockAudioAdapter("bad", [HALLUCINATED])
    half = MockAudioAdapter("half", [{"claims": [HALLUCINATED["claims"][0], GOOD["claims"][0], GOOD["claims"][1],
                                                 HALLUCINATED["claims"][1], HALLUCINATED["claims"][2]]}])
    worse = MockAudioAdapter("worse", [HALLUCINATED])
    r, _ = make([bad, half, worse])
    out = run(r, req)
    # 最后一个适配器不做质量降级，直接返回
    assert out.provider == "worse"
    r2, _ = make([bad, half, FeaturesOnlyAdapter()], max_hallucination_rate=0.1)
    out2 = run(r2, req)
    assert out2.provider == "features_only"


def test_least_bad_when_last_adapter_fails(req):
    bad = MockAudioAdapter("bad", [HALLUCINATED])
    dead = MockAudioAdapter("dead", [PermanentError("x")])
    r, _ = make([bad, dead])
    out = run(r, req)
    assert out.provider == "bad"
    assert any("least-bad" in w for w in out.warnings)
    assert out.hallucination_rate > 0.5


def test_all_failed_raises(audio_file):
    a = MockAudioAdapter("a", [PermanentError("x")])
    r, _ = make([a, FeaturesOnlyAdapter()])
    with pytest.raises(AllAdaptersFailed) as ei:
        run(r, AnalysisRequest(str(audio_file)))   # 无特征 → features_only 也被跳过
    assert {x.adapter for x in ei.value.attempts} == {"a", "features_only"}


def test_circuit_breaker_opens_and_recovers(req):
    a = MockAudioAdapter("flaky", [Unavailable("503")])
    r, clk = make([a, FeaturesOnlyAdapter()], max_retries=0, breaker_threshold=2, breaker_cooldown_s=100)
    run(r, req); run(r, req)
    assert a.calls == 2
    out = run(r, req)
    assert a.calls == 2 and out.attempts[0].error == "circuit_open"
    clk.t += 101
    a.script = [GOOD]
    out = run(r, req)
    assert out.provider == "flaky" and r.breakers["flaky"].failures == 0


def test_daily_budget_persisted(req, tmp_path):
    path = tmp_path / "budget.json"
    a = MockAudioAdapter("gem", [GOOD], cost_tier=CostTier.FREE)
    r, _ = make([a, FeaturesOnlyAdapter()], daily_budget={"gem": 2}, budget_state_path=str(path))
    assert [run(r, req).provider for _ in range(3)] == ["gem", "gem", "features_only"]
    assert json.loads(path.read_text())["counts"]["gem"] == 2
    # 新进程读取持久化计数
    r2, _ = make([a, FeaturesOnlyAdapter()], daily_budget={"gem": 2}, budget_state_path=str(path))
    assert run(r2, req).provider == "features_only"
    # 跨天重置
    r3 = ModelRouter([a], config=RouterConfig(daily_budget={"gem": 2}, budget_state_path=str(path)),
                     today=lambda: "2026-12-19")
    assert run(r3, req).provider == "gem"


def test_unexpected_exception_contained(req):
    a = MockAudioAdapter("buggy", [ZeroDivisionError("bug")])
    r, _ = make([a, FeaturesOnlyAdapter()])
    out = run(r, req)
    assert out.provider == "features_only" and out.attempts[0].error_type == "UnexpectedError"


def test_deadline(req):
    a = MockAudioAdapter("slow", [RateLimited("429", retry_after_s=1000)])
    r, clk = make([a, FeaturesOnlyAdapter()], deadline_s=60)
    out = run(r, req)
    assert clk.sleeps == [] and out.provider == "features_only"


def test_cross_check_adds_agreement(req):
    a = MockAudioAdapter("a", [GOOD])
    b = MockAudioAdapter("b", [GOOD])
    r, _ = make([a, b], cross_check=True)
    out = run(r, req)
    assert b.calls == 1 and out.provider == "a"
    assert all(vc.agreement == 1.0 for vc in out.by_kind(ClaimKind.INFERRED))
    assert any("cross-checked" in w for w in out.warnings)


def test_to_dict_separates_layers(req):
    r, _ = make([MockAudioAdapter("a", [GOOD])])
    d = run(r, req).to_dict()
    assert d["schema"] == "ombre.music.model_analysis/v1"
    assert d["detected"]["tempo_bpm"] == 120
    assert all(c["claim"]["kind"] == "inferred" for c in d["inferred"])
    assert all(c["confidence"] is None and c["grounding"] is not None for c in d["aesthetic"])
    json.dumps(d, ensure_ascii=False)   # 可序列化


def test_trusted_filters_for_memory(req):
    r, _ = make([MockAudioAdapter("a", [{"claims": GOOD["claims"] + HALLUCINATED["claims"][:1]}])])
    out = run(r, req)
    trusted = out.trusted(0.6)
    assert trusted and all(vc.verdict != Verdict.CONTRADICTED for vc in trusted)
    assert all(vc.claim.kind != ClaimKind.AESTHETIC for vc in trusted)
