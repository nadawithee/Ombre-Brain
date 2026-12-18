# Tests for music_cognition.aesthetics (module 4: independent music aesthetics).
# Pure stdlib + sqlite; no network, no audio deps, no API key.

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from music_cognition.aesthetics import AestheticEngine, EngineConfig, Layer, Observation, format_judgment_text
from music_cognition.aesthetics.adapters import from_model_analysis, from_signal_features
from music_cognition.aesthetics.descriptors import CANONICAL_DESCRIPTORS, ObservationError
from music_cognition.aesthetics import tools


def det(d, v, src="librosa", **kw):
    return Observation(descriptor=d, value=v, layer=Layer.DETECTED, source=src, **kw)


def inf(d, v, src="model-a", conf=0.7, **kw):
    return Observation(descriptor=d, value=v, layer=Layer.INFERRED, source=src, confidence=conf, **kw)


def full_track(rng, center=0.5, spread=0.3):
    return [det(d, min(1, max(0, rng.uniform(center - spread, center + spread)))) for d in CANONICAL_DESCRIPTORS]


@pytest.fixture
def eng(tmp_path):
    e = AestheticEngine(tmp_path / "a.db")
    yield e
    e.close()


# ---------------------------------------------------------------- evidence
def test_observation_validation():
    with pytest.raises(ObservationError):
        Observation(descriptor="nope", value=0.5, layer="detected", source="x")
    with pytest.raises(ObservationError):
        Observation(descriptor="energy", value=1.5, layer="detected", source="x")
    with pytest.raises(ObservationError):
        Observation(descriptor="energy", value=0.5, layer="subjective", source="x")
    with pytest.raises(ObservationError):
        Observation(descriptor="energy", value=0.5, layer="detected", source="")


def test_signal_adapter_maps_and_reports_unknown():
    obs, ignored = from_signal_features(
        {"spectral_centroid_hz": 5000, "dynamic_range_db": 2, "weird_key": 3, "energy": 0.4},
        source="librosa", segments=[{"t_start": 10, "t_end": 20, "features": {"onset_rate": 8}}])
    by = {(o.descriptor, o.t_start): o for o in obs}
    assert by[("timbral_brightness", None)].value == pytest.approx(1.0)
    assert by[("dynamic_range", None)].value == pytest.approx(0.0)
    assert by[("energy", None)].value == 0.4
    assert by[("rhythmic_density", 10)].t_end == 20
    assert all(o.layer is Layer.DETECTED for o in obs)
    assert ignored == ["weird_key"]


def test_model_adapter_rejects_bad_items_without_raising():
    obs, errors = from_model_analysis(
        [{"descriptor": "tension_arc", "value": 0.8, "confidence": 0.9, "t_start": 30, "t_end": 60},
         {"descriptor": "tension_arc", "value": 7},
         {"value": 0.3},
         {"descriptor": "made_up", "value": 0.3}], source="m")
    assert len(obs) == 1 and obs[0].layer is Layer.INFERRED
    assert len(errors) == 3


# ---------------------------------------------------------------- layering
def test_output_separates_three_layers(eng):
    eng.ingest("t1", [det("energy", 0.6), det("dynamic_range", 0.5),
                      inf("tension_arc", 0.8, t_start=60, t_end=90, note="build")], title="T")
    r = eng.evaluate("t1")
    assert {e["descriptor"] for e in r["layers"]["detected"]} == {"energy", "dynamic_range"}
    assert [e["descriptor"] for e in r["layers"]["inferred"]] == ["tension_arc"]
    assert r["subjective"]["label"] == "主观审美评价"
    assert 0 <= r["subjective"]["score"] <= 1
    text = format_judgment_text(r)
    assert text.index("【实际检测】") < text.index("【模型推断】") < text.index("【主观审美评价】")
    assert "1:00–1:30" in text


def test_reasons_cite_timestamped_evidence(eng):
    eng.ingest("t", [inf("tension_arc", 0.95, conf=0.9, t_start=120, t_end=150),
                     inf("structural_contrast", 0.9, conf=0.9)])
    r = eng.evaluate("t")
    cites = [c for reason in r["subjective"]["reasons"] for c in reason["evidence"]]
    assert any(c["t_start"] == 120 and c["layer"] == "inferred" for c in cites)


def test_conflict_lowers_model_trust_and_confidence(eng):
    for i in range(4):
        eng.ingest(f"c{i}", [det("energy", 0.1), inf("energy", 0.9, src="liar")])
    assert eng.store.get_source_trust()["liar"] < 0.5
    r = eng.evaluate("c0")
    assert r["warnings"]
    eng.ingest("ok", [det("energy", 0.5), inf("energy", 0.55, src="honest")])
    assert eng.store.get_source_trust()["honest"] > 0.6


def test_missing_evidence_lowers_confidence(eng):
    rng = random.Random(1)
    eng.ingest("full", full_track(rng))
    eng.ingest("thin", [det("energy", 0.5)])
    assert eng.evaluate("full")["subjective"]["confidence"] > eng.evaluate("thin")["subjective"]["confidence"]


def test_evaluate_without_observations_raises(eng):
    with pytest.raises(ValueError):
        eng.evaluate("nothing")


# ------------------------------------------------------- independence
def test_evaluate_is_blind_to_user_feedback(tmp_path):
    rng = random.Random(2)
    obs = full_track(rng)
    a = AestheticEngine(tmp_path / "a.db")
    b = AestheticEngine(tmp_path / "b.db")
    for e in (a, b):
        e.ingest("x", obs)
    b.record_feedback("x", 0.0, "hate it")
    b.record_feedback("x", 0.0)
    ra, rb = a.evaluate("x", record_exposure=False), b.evaluate("x", record_exposure=False)
    assert ra["subjective"]["score"] == rb["subjective"]["score"]


def test_user_influence_is_bounded_per_cycle_and_lifetime(tmp_path):
    cfg = EngineConfig(user_drift_budget=0.1, min_feedback=5)
    e = AestheticEngine(tmp_path / "u.db", cfg)
    rng = random.Random(3)
    for cycle in range(10):
        for i in range(8):
            tid = f"{cycle}-{i}"
            e.ingest(tid, full_track(rng))
            r = e.evaluate(tid)
            # adversarial user: always rates the opposite of the engine
            e.record_feedback(tid, 1.0 - r["subjective"]["score"])
        rep = e.reflect()
        for ch in rep["changes"].values():
            assert abs(ch["user"]) <= cfg.user_max_step + 1e-9
            assert abs(ch["to"] - ch["from"]) <= cfg.max_step + 1e-9
    assert e.store.get_params()["user_drift_used"] <= cfg.user_drift_budget + 1e-9
    for v in e.store.get_values().values():
        lo, hi = cfg.weight_band
        assert v["prior_weight"] * lo - 1e-9 <= v["weight"] <= v["prior_weight"] * hi + 1e-9


def test_echo_guard_pauses_user_channel_when_engine_just_agrees(tmp_path):
    e = AestheticEngine(tmp_path / "echo.db")
    rng = random.Random(4)
    for i in range(10):
        e.ingest(f"e{i}", full_track(rng))
        r = e.evaluate(f"e{i}")
        e.record_feedback(f"e{i}", r["subjective"]["score"])  # perfect agreement
    rep = e.reflect()
    assert rep["user"]["echo_guard"] is True
    assert all(c["user"] == 0 for c in rep["changes"].values())


def test_feedback_is_consumed_once(eng):
    rng = random.Random(5)
    for i in range(6):
        eng.ingest(f"f{i}", full_track(rng))
        eng.evaluate(f"f{i}")
        eng.record_feedback(f"f{i}", rng.random())
    assert eng.reflect()["user"]["feedback_used"] == 6
    assert eng.reflect()["user"]["feedback_used"] == 0


# ------------------------------------------------------------ evolution
def test_habituation_moves_complexity_optimum_with_listening(eng):
    start = eng.store.get_params()["optimal_complexity"]
    for i in range(40):
        eng.ingest(f"h{i}", [det("harmonic_complexity", 0.9), det("rhythmic_density", 0.9),
                             det("structural_contrast", 0.9), det("repetition", 0.1),
                             det("timbral_richness", 0.9)])
        eng.evaluate(f"h{i}")
    after = eng.store.get_params()["optimal_complexity"]
    assert after > start + 0.1
    assert after <= eng.cfg.complexity_bounds[1]


def test_novelty_drops_for_familiar_music(eng):
    same = [det(d, 0.5) for d in CANONICAL_DESCRIPTORS]
    eng.ingest("first", same)
    eng.evaluate("first")
    for i in range(5):
        eng.ingest(f"clone{i}", same)
        eng.evaluate(f"clone{i}")
    eng.ingest("alien", [det(d, 0.98) for d in CANONICAL_DESCRIPTORS])
    eng.ingest("clone_last", same)
    assert eng.evaluate("alien")["subjective"]["novelty"] > eng.evaluate("clone_last")["subjective"]["novelty"]


def test_self_consistency_reflection_changes_weights_and_versions(eng):
    rng = random.Random(6)
    for i in range(20):
        eng.ingest(f"s{i}", full_track(rng, spread=0.5))
        eng.evaluate(f"s{i}")
    v0 = eng.store.current_version()
    rep = eng.reflect("test")
    assert rep["version"] == v0 + 1
    assert any(abs(c["self"]) > 0 for c in rep["changes"].values())
    assert any(abs(c["to"] - c["from"]) > 0 for c in rep["changes"].values())


def test_rollback_restores_weights(eng):
    before = eng.store.get_values()
    rng = random.Random(7)
    for i in range(20):
        eng.ingest(f"r{i}", full_track(rng, spread=0.5))
        eng.evaluate(f"r{i}")
    eng.reflect()
    eng.rollback(1)
    after = eng.store.get_values()
    for k in before:
        assert after[k]["weight"] == pytest.approx(before[k]["weight"])


# ------------------------------------------------- model independence
def test_swapping_model_keeps_taste_and_history(tmp_path):
    path = tmp_path / "swap.db"
    e = AestheticEngine(path)
    rng = random.Random(8)
    for i in range(10):
        e.ingest(f"m{i}", full_track(rng) + [inf("valence", 0.4, src="old-model")])
        e.evaluate(f"m{i}")
    e.reflect()
    profile_before = e.taste_profile()
    e.close()

    e2 = AestheticEngine(path)  # "new deployment" with a different model
    assert e2.taste_profile()["values"] == profile_before["values"]
    e2.ingest("m0", [inf("valence", 0.42, src="new-model", source_version="2")])
    r = e2.evaluate("m0")
    sources = {x["source"] for x in r["layers"]["inferred"]}
    assert sources == {"old-model", "new-model"}
    e2.close()


# ---------------------------------------------------------------- tools API
def test_tools_roundtrip(tmp_path):
    db = str(tmp_path / "tools.db")
    res = tools.ingest_analysis({
        "track_id": "tg:1", "title": "Song", "artist": "A",
        "signal": {"source": "librosa", "features": {"dynamic_range_db": 12, "foo": 1}},
        "model": {"source": "m", "items": [{"descriptor": "valence", "value": 0.6, "confidence": 0.8},
                                           {"descriptor": "bad"}]},
    }, db_path=db)
    assert res["stored"] == 2 and res["signal_ignored_keys"] == ["foo"] and len(res["model_rejected_items"]) == 1
    out = tools.evaluate_track("tg:1", as_text=True, db_path=db)
    assert "【主观审美评价】" in out["text"]
    assert tools.submit_feedback("tg:1", 0.9, db_path=db)["feedback_id"] == 1
    assert tools.taste_profile(db_path=db)["feedback_total"] == 1
