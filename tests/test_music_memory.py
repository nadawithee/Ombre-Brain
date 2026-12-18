# ============================================================
# Tests for music_cognition.memory (no network, no API key, no model)
# 音乐指纹 / 相似检索 / 长期记忆 测试（离线、无模型）
# ============================================================

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from music_cognition.memory import (
    AnalysisPacket, FingerprintIndex, MusicMemoryStore, RecordingMeta,
    analyze_samples, fingerprint_samples,
)
from music_cognition.memory.__main__ import main as cli_main
from music_cognition.memory.audio_io import CANONICAL_SR as SR, write_wav

# ------------------------------------------------------------------
# synthetic "songs": random note sequences with harmonics + percussive noise
# ------------------------------------------------------------------


def make_song(seed: int, seconds: float = 60.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * seconds)
    x = np.zeros(n, np.float32)
    pos = 0
    while pos < n:
        dur = int(SR * rng.choice([0.125, 0.25, 0.5]))
        tt = np.arange(dur) / SR
        for _ in range(int(rng.integers(1, 4))):
            f = 440 * 2 ** ((int(rng.integers(45, 85)) - 69) / 12)
            tone = sum(np.sin(2 * np.pi * f * k * tt) / k for k in (1, 2, 3)) * np.exp(-tt * 4)
            m = max(0, min(dur, n - pos))
            x[pos:pos + m] += tone[:m].astype(np.float32) * 0.2
        if rng.random() < 0.5:
            nl = min(int(SR * 0.05), n - pos)
            x[pos:pos + nl] += rng.normal(0, 0.2, nl).astype(np.float32) * np.linspace(1, 0, nl, dtype=np.float32)
        pos += dur
    return (x / np.abs(x).max() * 0.8).astype(np.float32)


def degrade(x: np.ndarray, gain=0.5, noise=0.04, seed=7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (x * gain + rng.normal(0, noise, x.size)).astype(np.float32)


@pytest.fixture(scope="module")
def songs():
    return {i: make_song(i, 60) for i in range(6)}


@pytest.fixture
def store(tmp_path):
    s = MusicMemoryStore(tmp_path / "mm")
    yield s
    s.close()


# ------------------------------------------------------------------
# fingerprint index
# ------------------------------------------------------------------

def test_excerpt_identified_with_offset(songs, tmp_path):
    idx = FingerprintIndex(tmp_path / "fp.db")
    for i, s in songs.items():
        idx.add(f"r{i}", fingerprint_samples(s), len(s) / SR)
    q = degrade(songs[3][SR * 20:SR * 30])
    m = idx.match(fingerprint_samples(q))
    assert m and m[0].recording_uuid == "r3"
    assert abs(m[0].offset_s - 20.0) < 0.1
    assert m[0].confidence > 0.8
    assert m[0].kind == "detected"


def test_unknown_audio_not_matched(songs, tmp_path):
    idx = FingerprintIndex(tmp_path / "fp.db")
    for i, s in songs.items():
        idx.add(f"r{i}", fingerprint_samples(s), len(s) / SR)
    assert idx.match(fingerprint_samples(make_song(999, 10))) == []
    assert idx.match(fingerprint_samples(np.zeros(SR * 5, np.float32))) == []


def test_fp_db_refuses_other_algorithm(tmp_path):
    FingerprintIndex(tmp_path / "fp.db").close()
    with pytest.raises(ValueError):
        FingerprintIndex(tmp_path / "fp.db", algo="landmark-v2")


def test_packet_json_roundtrip(songs):
    p = analyze_samples(songs[0][:SR * 15])
    q = AnalysisPacket.from_dict(json.loads(json.dumps(p.to_dict())))
    assert q.pcm_sha256 == p.pcm_sha256
    assert np.array_equal(q.fingerprint.hashes, p.fingerprint.hashes)
    assert np.array_equal(q.fingerprint.offsets, p.fingerprint.offsets)
    assert np.allclose(q.descriptor_vector, p.descriptor_vector)


# ------------------------------------------------------------------
# ingest / dedupe / links
# ------------------------------------------------------------------

def test_ingest_dedupe_and_linking(store, songs):
    a = store.ingest_packet(analyze_samples(songs[0]), RecordingMeta(title="Song A", artist="X"))
    assert a.status == "new"

    dup = store.ingest_packet(analyze_samples(songs[0]))
    assert dup.status == "duplicate_audio" and dup.recording_id == a.recording_id

    reenc = store.ingest_packet(analyze_samples(degrade(songs[0], gain=0.7, noise=0.02)))
    assert reenc.status == "same_recording" and reenc.recording_id == a.recording_id

    ex = store.ingest_packet(analyze_samples(songs[0][SR * 10:SR * 25]), RecordingMeta(source="telegram"))
    assert ex.status == "new_linked"
    assert ex.links[0]["relation"] == "excerpt" and ex.links[0]["recording_id"] == a.recording_id
    assert abs(ex.links[0]["offset_s"] - 10.0) < 0.1

    ident = store.identify(fingerprint_samples(degrade(songs[0][SR * 40:SR * 50])))
    assert ident[0]["recording_id"] == a.recording_id and ident[0]["title"] == "Song A"


def test_detected_observations_on_ingest(store, songs):
    r = store.ingest_packet(analyze_samples(songs[1]))
    obs = store.observations(r.recording_id)
    assert obs and all(o["kind"] == "detected" for o in obs)
    assert {"duration", "dynamics", "timbre"} <= {o["aspect"] for o in obs}


def test_delete_removes_fingerprint(store, songs):
    r = store.ingest_packet(analyze_samples(songs[2]))
    store.delete_recording(r.recording_id)
    assert store.identify(fingerprint_samples(songs[2][SR * 5:SR * 15])) == []


# ------------------------------------------------------------------
# observations: detected / inferred / aesthetic stay separate
# ------------------------------------------------------------------

def test_observation_kinds_enforced(store, songs):
    rid = store.ingest_packet(analyze_samples(songs[3])).recording_id
    with pytest.raises(ValueError):
        store.add_observation(rid, "fact", "x", "y", source="t")
    with pytest.raises(ValueError):
        store.add_observation(rid, "inferred", "emotion", "melancholic", source="some-model")
    store.add_observation(rid, "inferred", "structure", "chorus enters", source="gemini-x",
                          confidence=0.6, t_start=42.0, t_end=58.5)
    store.add_observation(rid, "aesthetic", "overall", "the bridge feels earned", source="ombre-taste")
    rec = store.recall(rid)
    assert {o["aspect"] for o in rec["observations"]["inferred"]} == {"structure"}
    assert rec["observations"]["inferred"][0]["t_start"] == 42.0
    assert len(rec["observations"]["aesthetic"]) == 1
    payload = store.ombre_payload(rid)["content"]
    assert "[检测]" in payload and "[推断] @42s" in payload and "[审美]" in payload


def test_supersede_observation(store, songs):
    rid = store.ingest_packet(analyze_samples(songs[4])).recording_id
    old = store.add_observation(rid, "inferred", "key", "A minor", source="m1", confidence=0.5)
    store.add_observation(rid, "inferred", "key", "C major", source="m2", confidence=0.8, supersedes=old)
    keys = [o["content"] for o in store.observations(rid, "inferred")]
    assert keys == ["C major"]
    assert len(store.observations(rid, "inferred", include_superseded=True)) == 2


# ------------------------------------------------------------------
# similarity & model swap
# ------------------------------------------------------------------

def test_objective_similarity_prefers_same_material(store, songs):
    ids = [store.ingest_packet(analyze_samples(songs[i])).recording_id for i in range(4)]
    # a heavily degraded full copy (too noisy for fingerprint merge) of song 0
    variant = store.ingest_packet(analyze_samples(degrade(songs[0], gain=0.9, noise=0.002)),
                                  merge_same_recording=False).recording_id
    hits = store.similar(variant, k=3)
    assert hits[0]["recording_id"] == ids[0]


def test_model_space_swap_keeps_memories(store, songs):
    ids = [store.ingest_packet(analyze_samples(songs[i])).recording_id for i in range(3)]
    mem = store.add_memory("first heard on a rainy night", recording_id=ids[0], salience=0.8)
    store.add_observation(ids[0], "aesthetic", "overall", "loved the restraint", source="taste-v1")

    store.vectors.register_space("model:old-v1", 4, normalize="l2")
    for i, rid in enumerate(ids):
        store.vectors.put(rid, "model:old-v1", np.eye(4)[i] + 0.1)
    # swap model: new space, different dim; nothing else rebuilt
    store.vectors.register_space("model:new-v2", 8, normalize="l2")
    for i, rid in enumerate(ids):
        store.vectors.put(rid, "model:new-v2", np.r_[np.eye(4)[i], np.zeros(4)] + 0.1)

    with pytest.raises(ValueError):
        store.vectors.put(ids[0], "model:new-v2", np.zeros(4))   # dim mismatch is rejected

    rec = store.recall(ids[0])
    assert rec["memories"][0]["id"] == mem
    assert rec["observations"]["aesthetic"][0]["content"] == "loved the restraint"
    hits = store.similar(ids[0], spaces={"model:new-v2": 1.0})
    assert hits and hits[0]["kind"] == "inferred"
    assert store.similar(ids[0], spaces={"objective:builtin-v1": 1.0})[0]["kind"] == "detected"
    assert store.identify(fingerprint_samples(songs[1][SR * 5:SR * 15]))[0]["recording_id"] == ids[1]


# ------------------------------------------------------------------
# long-term memory
# ------------------------------------------------------------------

def test_memory_decay_and_recall_strengthening(store, songs):
    rid = store.ingest_packet(analyze_samples(songs[5])).recording_id
    old = (datetime.now(timezone.utc) - timedelta(days=90)).isoformat(timespec="seconds")
    m_old = store.add_memory("old", recording_id=rid, salience=0.8, created_at=old)
    m_new = store.add_memory("new", recording_id=rid, salience=0.8)
    m_pin = store.add_memory("pinned", recording_id=rid, salience=0.8, pinned=True, created_at=old)
    s = {m["id"]: m["strength"] for m in store.memories(recording_id=rid)}
    assert s[m_new] > s[m_old]
    assert s[m_pin] >= 0.8

    before = s[m_old]
    store.recall(rid)                                     # recall touches memories
    after = {m["id"]: m for m in store.memories(recording_id=rid)}
    assert after[m_old]["recall_count"] == 1 and after[m_old]["strength"] > before
    assert store.top_memories(1)[0]["id"] in (m_pin, m_new, m_old)


def test_listening_events_and_versions(store, songs):
    a = store.ingest_packet(analyze_samples(songs[0]), RecordingMeta(title="Prelude", performer="P1",
                                                                     work_title="Prelude in C", composer="JSB"))
    b = store.ingest_packet(analyze_samples(songs[1]), RecordingMeta(title="Prelude", performer="P2",
                                                                     work_title="Prelude in C", composer="JSB"))
    store.add_listening_event(a.recording_id, listener="user", channel="telegram")
    store.add_listening_event(a.recording_id, listener="ai", channel="telegram", segment=(0, 120))
    store.add_memory("the work itself", work_id=store.get_recording(a.recording_id)["work_id"])
    rec = store.recall(a.recording_id)
    assert rec["listening"]["count"] == 2 and rec["listening"]["by_listener"] == {"user": 1, "ai": 1}
    assert [v["id"] for v in rec["versions"]] == [b.recording_id]
    assert any(m["summary"] == "the work itself" for m in rec["memories"])
    with pytest.raises(ValueError):
        store.add_memory("orphan")


# ------------------------------------------------------------------
# CLI: worker analyze -> VPS ingest -> identify (through a WAV file)
# ------------------------------------------------------------------

def test_cli_end_to_end(tmp_path, songs, capsys):
    wav = tmp_path / "a.wav"
    write_wav(wav, songs[2][:SR * 30])
    pk = tmp_path / "a.json"
    data = str(tmp_path / "data")
    assert cli_main(["analyze", str(wav), "-o", str(pk)]) == 0
    assert cli_main(["--data", data, "ingest", str(pk), "--title", "Clip", "--listener", "user"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "new"
    clip = tmp_path / "q.wav"
    write_wav(clip, degrade(songs[2][SR * 12:SR * 22]))
    assert cli_main(["--data", data, "identify", str(clip)]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits[0]["title"] == "Clip" and abs(hits[0]["offset_s"] - 12.0) < 0.2


# ------------------------------------------------------------------
# Ombre Brain bridge (AnalysisIngest v1.0, docs/music/BRAIN_MCP.md)
# ------------------------------------------------------------------

def test_brain_ingest_payload(store, songs):
    from music_cognition.memory.brain_bridge import to_analysis_ingest
    full = store.ingest_packet(analyze_samples(songs[0]), RecordingMeta(title="Full", artist="X",
                                                                         source="netease", source_ref="186016"))
    store.ingest_packet(analyze_samples(songs[1]), RecordingMeta(title="Other"))
    ex = store.ingest_packet(analyze_samples(songs[0][SR * 5:SR * 20]), RecordingMeta(source="telegram",
                                                                                       source_ref="AgADx"))
    store.add_observation(ex.recording_id, "inferred", "mood", "calm", source="some-model", confidence=0.5)

    p = to_analysis_ingest(store, ex.recording_id)
    assert p["schema_version"] == "1.0" and p["producer"]["kind"] == "extractor"
    assert p["track"]["identifiers"]["telegram_file_unique_id"] == "AgADx"
    assert {c["kind"] for c in p["claims"]} == {"detected"}          # never re-pushes others' inferences
    exc = [c for c in p["claims"] if c["attribute"] == "excerpt_of"]
    assert exc and exc[0]["value"]["identifiers"]["netease"] == "186016"
    assert to_analysis_ingest(store, ex.recording_id)["analysis_id"] == p["analysis_id"]   # idempotent id
    json.dumps(p)

    try:    # validate against the brain_mcp contract when that module is present
        from music_cognition.brain_mcp.schema import AnalysisIngest
    except ImportError:
        return
    AnalysisIngest.model_validate(p)
