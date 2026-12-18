"""
Tests for music_cognition.version_compare (no network, no API key, numpy only).
版本比较模块测试：合成音频，已知真值。
"""

import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vc_synth import SR, piece, render  # noqa: E402

from music_cognition.version_compare import (  # noqa: E402
    FEATURE_VERSION, compare_files, compare_many, extract_features, render_markdown,
    validate_claims,
)
from music_cognition.version_compare.align import dtw, find_gaps, Alignment  # noqa: E402
from music_cognition.version_compare.store import VersionStore  # noqa: E402


@pytest.fixture(scope="module")
def score():
    return piece()


@pytest.fixture(scope="module")
def ref_audio(score):
    return render(score)


def kinds(report, layer=None):
    return [f.kind for f in report.findings if layer is None or f.layer == layer]


def value(report, kind):
    return report.by_kind(kind).value


# ---------------------------------------------------------------- features

def test_features_tuning_and_tempo(ref_audio):
    tr = extract_features(ref_audio)
    assert abs(tr.tuning_cents) < 5
    assert tr.tuning_strength > 0.5
    assert abs(tr.tempo_bpm - 120) < 3 or abs(tr.tempo_bpm - 60) < 2 or abs(tr.tempo_bpm - 240) < 5
    assert tr.chroma.shape[1] == 12
    assert tr.n_frames == math.ceil(tr.duration_s * tr.frame_rate)


def test_features_detect_detuned_reference(score):
    tr = extract_features(render(score, a4=442.0))
    assert abs(tr.tuning_cents - 1200 * math.log2(442 / 440)) < 4


def test_feature_cache_roundtrip(ref_audio):
    tr = extract_features(ref_audio)
    back = type(tr).from_bytes(tr.to_bytes())
    assert np.allclose(back.chroma, tr.chroma)
    assert back.tuning_cents == pytest.approx(tr.tuning_cents)
    assert back.feature_version == FEATURE_VERSION


# ---------------------------------------------------------------- alignment

def test_dtw_identity_is_diagonal():
    rng = np.random.default_rng(0)
    x = rng.random((40, 12)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    cost = np.clip(1 - x @ x.T, 0, 2)
    ri, cj, total = dtw(cost)
    assert np.array_equal(ri, cj)
    assert total == pytest.approx(0.0, abs=1e-4)


def test_dtw_lazy_rows_match_full_matrix():
    rng = np.random.default_rng(1)
    a = rng.random((30, 12)).astype(np.float32)
    b = rng.random((45, 12)).astype(np.float32)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    full = dtw(np.clip(1 - a @ b.T, 0, 2))
    lazy = dtw((a, b))
    assert np.array_equal(full[0], lazy[0]) and np.array_equal(full[1], lazy[1])


def test_find_gaps_on_synthetic_path():
    # 0..19 diagonal, then ref advances 30 frames alone, then diagonal again
    r = list(range(20)) + list(range(20, 50)) + list(range(50, 70))
    c = list(range(20)) + [19] * 30 + list(range(20, 40))
    al = Alignment(np.array(r), np.array(c), np.zeros(len(r), np.float32), 10.0, 0.0)
    gaps = find_gaps(al, min_len_s=2.0)
    assert len(gaps) == 1 and gaps[0].side == "ref_only"
    assert 18 <= gaps[0].ref_start <= 20 and 48 <= gaps[0].ref_end <= 51


# ---------------------------------------------------------------- end-to-end

def test_same_performance_has_no_differences(score, ref_audio):
    rep = compare_files(ref_audio, render(score, seed=11))
    assert value(rep, "tempo.global_ratio")["ratio"] == pytest.approx(1.0, abs=0.02)
    assert value(rep, "pitch.transposition")["semitones"] == 0
    assert not [k for k in kinds(rep) if k.startswith("structure.")]
    assert kinds(rep, "inferred") == []          # nothing to explain
    assert value(rep, "alignment.quality")["quality"] > 0.9


def test_slower_performance(score, ref_audio):
    rep = compare_files(ref_audio, render(score, bpm=100, seed=2))
    assert value(rep, "tempo.global_ratio")["ratio"] == pytest.approx(100 / 120, abs=0.02)
    inf = rep.by_kind("tempo.overall")
    assert inf is not None and "更慢" in inf.label
    assert rep.get(inf.evidence[0]).kind == "tempo.global_ratio"
    expl = rep.by_kind("duration.explanation")
    assert expl is not None and "速度差异" in expl.label


def test_omitted_section_is_located(score, ref_audio):
    # section 2 (16 s – 24 s of the reference) is skipped
    rep = compare_files(ref_audio, render(score, sections=[0, 1, 3], seed=3))
    gaps = [f for f in rep.layer("detected") if f.kind == "structure.ref_only"]
    assert len(gaps) == 1
    g = gaps[0]
    assert g.span.ref_start_s == pytest.approx(16.0, abs=1.0)
    assert g.span.ref_end_s == pytest.approx(24.0, abs=1.0)
    assert g.span.cand_start_s == pytest.approx(16.0, abs=1.0)
    assert value(rep, "tempo.global_ratio")["ratio"] == pytest.approx(1.0, abs=0.03)
    assert "结构差异" in rep.by_kind("duration.explanation").label
    assert rep.by_kind("structure.interpretation") is not None


def test_added_section_is_located(score, ref_audio):
    rep = compare_files(ref_audio, render(score, sections=[0, 1, 1, 2, 3], seed=4))
    added = [f for f in rep.layer("detected") if f.kind == "structure.cand_only"]
    assert len(added) == 1
    assert value(rep, "duration")["diff_s"] == pytest.approx(8.0, abs=0.5)
    assert added[0].value["length_s"] == pytest.approx(8.0, abs=1.5)


def test_transposition(score, ref_audio):
    rep = compare_files(ref_audio, render(score, transpose=2, seed=4))
    assert value(rep, "pitch.transposition")["semitones"] == 2
    assert rep.by_kind("pitch.transposed") is not None
    assert value(rep, "tempo.global_ratio")["ratio"] == pytest.approx(1.0, abs=0.02)


def test_baroque_pitch_is_flagged_as_ambiguous(score, ref_audio):
    rep = compare_files(ref_audio, render(score, a4=415.3, seed=5))
    assert value(rep, "pitch.transposition")["total_offset_cents"] == pytest.approx(-100, abs=10)
    inf = rep.by_kind("pitch.historical_or_transposed")
    assert inf is not None and "415" in inf.label


def test_tape_speed_change_detected(score, ref_audio):
    # whole recording sped up 6 %: tempo +6 % and pitch +~100 cents together
    ratio = 2 ** (1 / 12)
    sped = render(score, bpm=120 * ratio, a4=440 * ratio, seed=8)
    rep = compare_files(ref_audio, sped)
    assert rep.by_kind("transfer.speed_change") is not None


def test_level_is_not_called_dynamics(score):
    quiet = render(score, gain=0.3, noise=0.0)
    loud = render(score, gain=0.9, noise=0.0, seed=6)
    rep = compare_files(quiet, loud)
    assert value(rep, "level.median_db")["diff_db"] == pytest.approx(20 * math.log10(3), abs=1.0)
    inf = rep.by_kind("level.production")
    assert inf is not None and "母带" in inf.label
    assert value(rep, "dynamics.range")["diff_db"] == pytest.approx(0, abs=1.0)


def test_brightness(score):
    dark = render(score, noise=0.0)
    bright = render(score, brightness=2.5, noise=0.0, seed=7)
    rep = compare_files(dark, bright)
    assert value(rep, "timbre.centroid")["ratio"] > 1.15
    assert "更明亮" in rep.by_kind("timbre.brightness").label


def test_unrelated_music_lowers_confidence(score, ref_audio):
    other = render(piece(seed=99), transpose=5, seed=12)
    rep = compare_files(ref_audio, other)
    q = value(rep, "alignment.quality")["quality"]
    same = compare_files(ref_audio, render(score, seed=13))
    assert q < value(same, "alignment.quality")["quality"]


# ---------------------------------------------------------------- layering

def test_every_inference_cites_detected_evidence(score, ref_audio):
    rep = compare_files(ref_audio, render(score, bpm=100, sections=[0, 1, 3], transpose=1, seed=14))
    detected = {f.id for f in rep.layer("detected")}
    assert rep.layer("inferred")
    for f in rep.layer("inferred"):
        assert f.evidence, f.label
        assert set(f.evidence) <= detected, (f.id, f.evidence)
        assert "no_evidence" not in f.flags
    assert rep.layer("subjective") == []        # never produced without a judge
    d = rep.to_dict()
    assert set(d) >= {"detected", "inferred", "subjective"}
    json.dumps(d, default=float)


def test_markdown_separates_layers(score, ref_audio):
    md = render_markdown(compare_files(ref_audio, render(score, bpm=100, seed=2)))
    i_det, i_inf, i_sub = md.index("实测结果"), md.index("推断"), md.index("主观评价")
    assert i_det < i_inf < i_sub


# ---------------------------------------------------------------- model + judge plug-ins

class FakeModel:
    source_id = "model:fake/1"

    def __init__(self, claims):
        self.claims = claims

    def infer(self, ref_path, cand_path, detected_summary):
        assert detected_summary["detected"]
        return self.claims


class FakeJudge:
    source_id = "judge:fake-aesthetic/1"

    def judge(self, report_dict):
        return [{"statement": "对比版本的放慢让结尾更有呼吸感", "preference": "cand",
                 "confidence": 0.4, "based_on": [report_dict["detected"][2]["id"], "XX"]}]


def test_model_claims_are_checked_against_measurements(score, ref_audio):
    model = FakeModel([
        {"dimension": "tempo", "direction": "faster", "statement": "B 更快", "confidence": 0.9,
         "ref_start_s": 1, "ref_end_s": 5},
        {"dimension": "tempo", "direction": "slower", "statement": "B 更慢", "confidence": 0.9,
         "ref_start_s": 1, "ref_end_s": 5},
        {"dimension": "timbre", "statement": "钢琴音色", "confidence": 0.8, "ref_start_s": 999},
        {"dimension": "other", "statement": "演奏者很投入", "confidence": 0.9, "cand_start_s": 3},
    ])
    rep = compare_files(ref_audio, render(score, bpm=100, seed=2), provider=model)
    m = [f for f in rep.layer("inferred") if f.source == "model:fake/1"]
    assert len(m) == 4
    wrong, right, bad_ts, vague = m
    assert "contradicts_measurement" in wrong.flags and wrong.confidence <= 0.15
    assert not right.flags and right.confidence == pytest.approx(0.9)
    assert right.evidence == [rep.by_kind("tempo.global_ratio").id]
    assert "timestamp_out_of_range" in bad_ts.flags
    assert "unverifiable_by_measurement" in vague.flags and vague.confidence <= 0.6


def test_judge_is_attributed_and_separate(score, ref_audio):
    rep = compare_files(ref_audio, render(score, bpm=100, seed=2), judge=FakeJudge())
    subj = rep.layer("subjective")
    assert len(subj) == 1
    s = subj[0]
    assert s.source == "judge:fake-aesthetic/1"
    assert s.evidence and "XX" not in s.evidence       # unknown ids dropped


# ---------------------------------------------------------------- storage

def test_store_roundtrip_and_model_swap(tmp_path, score, ref_audio):
    store = VersionStore(tmp_path / "vc.sqlite")
    cand = render(score, bpm=100, seed=2)
    rep = compare_files(ref_audio, cand, store=store, work_id="work:test",
                        provider=FakeModel([{"dimension": "tempo", "direction": "slower",
                                             "statement": "慢", "confidence": 0.7}]))
    cid = rep.params["comparison_id"]
    assert len(store.findings(cid, "detected")) == len(rep.layer("detected"))
    assert len(store.recordings_of_work("work:test")) == 2

    # swap the model: only its rows change
    n_det = len(store.findings(cid, "detected"))
    new = validate_claims(rep, [{"dimension": "tempo", "direction": "slower",
                                 "statement": "新模型：慢", "confidence": 0.8}], "model:fake/2")
    store.replace_source(cid, "model:fake/1", [])
    store.replace_source(cid, "model:fake/2", new)
    rows = store.findings(cid, "inferred")
    assert {r["source"] for r in rows} == {"rules/v1", "model:fake/2"}
    assert len(store.findings(cid, "detected")) == n_det

    # features are cached and reused (no audio needed second time)
    ft = store.get_features(rep.reference.recording_id, FEATURE_VERSION)
    assert ft is not None
    rep2 = compare_files(ft, store.get_features(rep.candidate.recording_id, FEATURE_VERSION))
    assert value(rep2, "tempo.global_ratio")["ratio"] == pytest.approx(
        value(rep, "tempo.global_ratio")["ratio"], abs=1e-6)
    with pytest.raises(ValueError):
        store.replace_source(cid, "x", rep.layer("detected"))
    store.close()


# ---------------------------------------------------------------- multi + io + cli

def test_compare_many(score, ref_audio):
    multi = compare_many([ref_audio, render(score, bpm=100, seed=2), render(score, transpose=-3, seed=3)])
    rows = multi.summary_table()
    assert [r["role"] for r in rows] == ["reference", "candidate", "candidate"]
    assert rows[1]["tempo_ratio"] == pytest.approx(100 / 120, abs=0.02)
    assert rows[2]["transposition"] == -3


def _write_wav(path, y):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())


def test_cli_on_wav_files(tmp_path, score, ref_audio):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_wav(a, ref_audio)
    _write_wav(b, render(score, bpm=100, seed=2))
    out = tmp_path / "r.json"
    root = Path(__file__).resolve().parent.parent
    res = subprocess.run([sys.executable, "-m", "music_cognition.version_compare", str(a), str(b),
                          "--json", str(out), "--db", str(tmp_path / "vc.sqlite")],
                         cwd=root, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "实测结果" in res.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["reference"]["title"] == "a"
    assert any(f["kind"] == "tempo.global_ratio" for f in data["detected"])


# ---------------------------------------------------------------- Ombre Brain ingest contract

def test_brain_ingest_payloads(score, ref_audio):
    from music_cognition.version_compare.brain_ingest import to_brain_ingest
    rep = compare_files(ref_audio, render(score, bpm=100, seed=2),
                        provider=FakeModel([{"dimension": "tempo", "direction": "faster",
                                             "statement": "B 更快", "confidence": 0.9}]),
                        judge=FakeJudge())
    payloads = to_brain_ingest(rep, work_key="bach|goldberg aria",
                               ref_label="Ref 1955", cand_label="Cand 1981",
                               cand_identifiers={"netease": "186016"})
    kinds_by_producer = {p["producer"]["kind"]: {c["kind"] for c in p["claims"]} for p in payloads}
    assert kinds_by_producer["extractor"] == {"detected"}
    assert kinds_by_producer["model"] == {"inferred"}
    assert kinds_by_producer["aesthetic"] == {"aesthetic"}
    assert len([p for p in payloads if p["producer"]["kind"] == "model"]) == 2   # rules + fake model
    for p in payloads:
        assert p["track"]["work_key"] == "bach|goldberg aria"
        assert p["track"]["version_label"] == "Cand 1981"
        assert p["track"]["identifiers"]["netease"] == "186016"
    model = next(p for p in payloads if p["producer"]["name"] == "fake")
    assert model["claims"][0]["verification"] == "contradicted"

    schema = pytest.importorskip("music_cognition.brain_mcp.schema")
    for p in payloads:
        schema.AnalysisIngest.model_validate(p)
