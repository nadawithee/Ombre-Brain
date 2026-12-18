import json

from music_cognition.models.__main__ import main
from music_cognition.models.adapters.base import CostTier
from music_cognition.models.factory import build_router
from music_cognition.models.schema import AnalysisRequest, ObjectiveFeatures


def test_default_chain_without_keys_degrades_to_features(audio_file, features, monkeypatch):
    r = build_router()
    assert [a.name for a in r.adapters] == ["gemini", "openai_compat", "features_only"]
    assert r.cfg.allow_paid is False


def test_env_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("MUSIC_MODEL_CHAIN", "gemini,features_only")
    monkeypatch.setenv("MUSIC_GEMINI_TIER", "paid")
    monkeypatch.setenv("MUSIC_DAILY_BUDGET", "gemini=5, bad=x")
    monkeypatch.setenv("MUSIC_CROSS_CHECK", "1")
    r = build_router()
    assert [a.name for a in r.adapters] == ["gemini", "features_only"]
    assert r.adapters[0].capabilities.cost_tier == CostTier.PAID
    assert r.cfg.daily_budget == {"gemini": 5} and r.cfg.cross_check


def test_cli_end_to_end(audio_file, features, tmp_path, capsys):
    fpath = tmp_path / "f.json"
    fpath.write_text(json.dumps({"schema": "ombre.music.features/v1", "features": features.to_dict()}))
    assert main(["--audio", str(audio_file), "--features", str(fpath)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["provider"] == "features_only" and out["degraded"] is True
    assert out["inferred"] == [] and out["aesthetic"] == []
    skipped = {a["adapter"]: a["error"] for a in out["attempts"]}
    assert skipped["gemini"] == "not_configured" and skipped["openai_compat"] == "not_configured"


def test_features_from_dict_aliases_and_nested():
    f = ObjectiveFeatures.from_dict({"schema": "ombre.music.features/v1", "features": {
        "duration": 180, "bpm": 100, "key": {"key": "F#", "scale": "minor", "strength": 0.7},
        "energy": {"values": [0.1, 0.2], "hop_s": 0.5}, "unknown_field": 1}})
    assert (f.duration_s, f.tempo_bpm, f.key, f.mode, f.key_confidence) == (180, 100, "F#", "minor", 0.7)
    assert f.rms == [0.1, 0.2] and f.rms_hop_s == 0.5
    assert f.source == "ombre.music.features/v1"
    assert ObjectiveFeatures.from_dict({}).tempo_bpm is None


def test_request_from_asset():
    class Asset:
        path = "/tmp/a.wav"
        mime_type = "audio/wav"
        duration_s = 12.0
        asset_id = "sha"
    r = AnalysisRequest.from_asset(Asset())
    assert (r.audio_path, r.duration_s, r.request_id) == ("/tmp/a.wav", 12.0, "sha")
    r2 = AnalysisRequest.from_asset({"local_path": "/x.mp3", "duration": 3})
    assert r2.audio_path == "/x.mp3" and r2.duration_s == 3
