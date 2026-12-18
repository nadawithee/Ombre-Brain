"""Tests for objective feature extraction, using synthetic audio with known answers."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from music_cognition.features import (  # noqa: E402
    PROVENANCE, SCHEMA_ID, FeatureConfig, extract_features, run_isolated,
)
from music_cognition.features import essentia_backend, loudness  # noqa: E402
from music_cognition.features.extractor import (  # noqa: E402
    AudioLoadError, compare_keys, compare_tempi,
)
from music_cognition.features.librosa_backend import estimate_key  # noqa: E402
from music_cognition.features.worker import FeatureWorkerError  # noqa: E402

SR = 22050
NO_ESS = FeatureConfig(use_essentia="no", compute_hpss=False)


def _midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def _write(path, y, sr=SR):
    sf.write(str(path), np.asarray(y, dtype=np.float32).T if np.ndim(y) == 2 else y, sr)
    return str(path)


def _click_track(bpm, seconds, sr=SR):
    y = np.zeros(int(sr * seconds), dtype=np.float32)
    n = int(0.02 * sr)
    env = np.exp(-np.arange(n) / (0.003 * sr))
    rng = np.random.default_rng(1)
    for t in np.arange(0, seconds, 60.0 / bpm):
        s = int(t * sr)
        e = min(s + n, len(y))
        y[s:e] += (0.8 * rng.standard_normal(n) * env)[: e - s]
    return y


def _scale_melody(tonic_midi, minor, seconds, sr=SR):
    """Diatonic scale + tonic triad drone: unambiguous key."""
    steps = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]
    third = 3 if minor else 4
    t = np.arange(int(sr * seconds)) / sr
    y = 0.15 * (np.sin(2 * np.pi * _midi(tonic_midi - 12) * t)
                + 0.6 * np.sin(2 * np.pi * _midi(tonic_midi - 12 + third) * t)
                + 0.6 * np.sin(2 * np.pi * _midi(tonic_midi - 12 + 7) * t))
    note = 0.25
    seq = steps + [12] + steps[::-1] + [0, 7, 0, third, 7, 0]
    for i, s in enumerate(range(0, len(t), int(note * sr))):
        f = _midi(tonic_midi + seq[i % len(seq)])
        e = min(s + int(note * sr), len(t))
        seg = t[s:e] - t[s]
        y[s:e] += 0.2 * np.sin(2 * np.pi * f * seg) * np.exp(-seg * 3)
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def songs(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    click = _click_track(120, 20)
    a_minor = _scale_melody(69, True, 20)
    mix = 0.6 * a_minor + 0.4 * click
    gap = mix.copy()
    gap[int(8 * SR):int(10 * SR)] = 0.0
    return {
        "click120": _write(d / "click120.wav", click),
        "click90": _write(d / "click90.wav", _click_track(90, 20)),
        "a_minor": _write(d / "a_minor.wav", a_minor),
        "d_major": _write(d / "d_major.wav", _scale_melody(62, False, 20)),
        "gap": _write(d / "gap.wav", gap),
        "stereo": _write(d / "stereo.wav", np.stack([mix, mix])),
        "silent": _write(d / "silent.wav", np.zeros(SR * 3, dtype=np.float32)),
        "corrupt": str(_corrupt(d / "corrupt.wav")),
    }


def _corrupt(p):
    p.write_bytes(b"RIFF\x00\x00\x00\x00WAVEnot really audio")
    return p


# ---------------------------------------------------------------- report shape

def test_report_is_tagged_as_detected_and_json_serialisable(songs):
    r = extract_features(songs["gap"], NO_ESS).to_dict()
    assert r["schema"] == SCHEMA_ID
    assert r["provenance"] == PROVENANCE == "detected"
    assert r["provenance_label"] == "实际检测结果"
    json.dumps(r, ensure_ascii=False)
    for name in ("tempo", "key", "integrated_loudness", "spectral_centroid_mean",
                 "mfcc_mean", "chroma_mean", "onset_rate", "tuning_offset"):
        assert name in r["global"], name
        assert {"value", "unit", "method"} <= set(r["global"][name])
    assert len(r["source"]["sha256"]) == 64
    assert r["extractors"]["essentia"] is None


def test_json_schema_file_matches_report(songs):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "music_cognition/features/feature_report.schema.json").read_text("utf-8"))
    jsonschema.validate(extract_features(songs["gap"], NO_ESS).to_dict(), schema)


# ---------------------------------------------------------------- rhythm

@pytest.mark.parametrize("name,bpm", [("click120", 120), ("click90", 90)])
def test_tempo_librosa(songs, name, bpm):
    t = extract_features(songs[name], NO_ESS).global_features["tempo"]
    assert compare_tempi(t.value, bpm) == "same", t.value
    assert t.confidence > 0.5


def test_beats_are_evenly_spaced(songs):
    r = extract_features(songs["click120"], NO_ESS)
    ibi = np.diff(r.beats)
    assert len(r.beats) > 30
    assert abs(np.median(ibi) - 0.5) < 0.02
    assert r.global_features["beat_regularity"].value > 0.9


# ---------------------------------------------------------------- tonality

@pytest.mark.parametrize("name,key", [("a_minor", "A minor"), ("d_major", "D major")])
def test_key_librosa(songs, name, key):
    k = extract_features(songs[name], NO_ESS).global_features["key"]
    assert k.value == key, k.alternatives
    assert 0.0 <= k.confidence <= 1.0


def test_estimate_key_on_pure_profile():
    from music_cognition.features.librosa_backend import _MAJOR
    tonic, mode, conf, top3 = estimate_key(np.roll(_MAJOR, 7))
    assert (tonic, mode) == ("G", "major")
    assert conf > 0.9 and len(top3) == 3


def test_tuning_near_a440(songs):
    cents = extract_features(songs["a_minor"], NO_ESS).global_features["tuning_offset"].value
    assert abs(cents) <= 10


# ---------------------------------------------------------------- loudness

def test_loudness_reference_sine():
    # EBU: 997 Hz sine at -20 dBFS peak in both stereo channels reads -20.0 LUFS (+-0.1).
    for sr in (22050, 44100, 48000):
        t = np.arange(sr * 10) / sr
        x = 0.1 * np.sin(2 * np.pi * 997 * t)
        assert abs(loudness.integrated_loudness(np.stack([x, x]), sr) + 20.0) < 0.1


def test_loudness_k_weighting_matches_bs1770_table():
    (b, a), _ = loudness._k_weighting(48000)
    assert np.allclose(b, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-6)
    assert np.allclose(a, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-6)


def test_silence_has_no_loudness_and_warns(songs):
    r = extract_features(songs["silent"], NO_ESS)
    assert r.global_features["integrated_loudness"].value is None
    assert any("silent" in w for w in r.warnings)


def test_stereo_is_3db_louder_than_one_channel(songs):
    mono = extract_features(songs["gap"], NO_ESS).global_features["integrated_loudness"].value
    stereo = extract_features(songs["stereo"], NO_ESS).global_features["integrated_loudness"].value
    assert abs((stereo - mono) - 3.01) < 0.1


# ---------------------------------------------------------------- timestamped evidence

def test_silence_event_and_timeline(songs):
    r = extract_features(songs["gap"], NO_ESS)
    sil = [e for e in r.events if e.type == "silence"]
    assert any(abs(e.start - 8.0) < 0.15 and abs(e.end - 10.0) < 0.15 for e in sil), sil
    frames = r.timeline["frames"]
    assert r.timeline["window_s"] == 1.0
    assert len(frames) == 20
    quiet = frames[8]
    assert quiet["t"] == 8.0 and quiet["rms_db"] < -60
    assert quiet["loudness_lufs"] is None or quiet["loudness_lufs"] < -50
    assert quiet["dominant_pitch_class"] is None
    assert frames[3]["loudness_lufs"] is not None


def test_sections_cover_whole_file(songs):
    r = extract_features(songs["gap"], FeatureConfig(use_essentia="no", section_every_s=5))
    s = r.sections
    assert s[0].start == 0.0 and abs(s[-1].end - 20.0) < 0.05
    assert all(a.end == b.start for a, b in zip(s, s[1:]))
    assert 2 <= len(s) <= 12


# ---------------------------------------------------------------- windows / limits / errors

def test_offset_and_duration(songs):
    r = extract_features(songs["gap"], FeatureConfig(use_essentia="no", compute_hpss=False,
                                                     offset_s=5, duration_s=6))
    assert r.source["offset_s"] == 5
    assert abs(r.source["analyzed_duration_s"] - 6.0) < 0.01


def test_max_duration_truncates_with_warning(songs):
    r = extract_features(songs["gap"], FeatureConfig(use_essentia="no", compute_hpss=False,
                                                     max_duration_s=7))
    assert r.source["truncated"] is True
    assert abs(r.source["analyzed_duration_s"] - 7.0) < 0.01
    assert any("truncated" in w for w in r.warnings)


def test_corrupt_and_missing_files_raise(songs, tmp_path):
    with pytest.raises(AudioLoadError):
        extract_features(songs["corrupt"], NO_ESS)
    with pytest.raises(AudioLoadError):
        extract_features(str(tmp_path / "nope.wav"), NO_ESS)


def test_summary_lines_label_provenance(songs):
    lines = extract_features(songs["gap"], NO_ESS).summary_lines()
    assert lines[0].startswith("[实际检测结果]")
    assert any(l.startswith("速度") for l in lines)


# ---------------------------------------------------------------- cross-check helpers

def test_compare_tempi():
    assert compare_tempi(120, 121) == "same"
    assert compare_tempi(120, 60.5) == "octave"
    assert compare_tempi(90, 135) == "dotted"
    assert compare_tempi(120, 100) == "different"


def test_compare_keys():
    assert compare_keys("C major", "C major") == "same"
    assert compare_keys("C major", "A minor") == "relative"
    assert compare_keys("A minor", "C major") == "relative"
    assert compare_keys("C# major", "Db major") == "same"
    assert compare_keys("C major", "C minor") == "parallel"
    assert compare_keys("C major", "G major") == "fifth"
    assert compare_keys("C major", "F# major") == "different"


# ---------------------------------------------------------------- essentia (optional)

needs_essentia = pytest.mark.skipif(not essentia_backend.available(), reason="essentia not installed")


@needs_essentia
def test_essentia_cross_check(songs):
    r = extract_features(songs["click120"], FeatureConfig(use_essentia="yes", compute_hpss=False))
    assert r.extractors["essentia"]
    assert r.cross_checks["tempo"]["agreement"] in ("same", "octave")
    assert "tempo_librosa" in r.global_features  # prefer=essentia keeps the librosa value too
    assert "danceability" in r.global_features


@needs_essentia
def test_essentia_key(songs):
    r = extract_features(songs["a_minor"], FeatureConfig(use_essentia="yes", compute_hpss=False))
    assert r.cross_checks["key"]["agreement"] in ("same", "relative")


# ---------------------------------------------------------------- process isolation + CLI

def test_run_isolated_ok(songs):
    d = run_isolated(songs["click120"], FeatureConfig(use_essentia="no", compute_hpss=False), timeout_s=180)
    assert d["provenance"] == "detected"


def test_run_isolated_decode_error(songs):
    with pytest.raises(FeatureWorkerError) as ei:
        run_isolated(songs["corrupt"], NO_ESS, timeout_s=120)
    assert ei.value.kind == "decode"


def test_cli_summary(songs):
    out = subprocess.run([sys.executable, "-m", "music_cognition.features", "analyze",
                          songs["click120"], "--no-essentia", "--no-hpss", "--summary"],
                         capture_output=True, text=True, cwd=ROOT, timeout=180)
    assert out.returncode == 0, out.stderr
    assert "实际检测结果" in out.stdout


# ---------------------------------------------------------------- whale-listen style note analysis

def _note(pitch, start, end, vel=80):
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return {"pitch": pitch, "note_name": f"{names[pitch % 12]}{pitch // 12 - 1}", "start": start,
            "end": end, "duration": round(end - start, 3), "velocity": vel}


def test_analyze_notes_structure():
    from music_cognition.features.notes import analyze_notes, shift_notes
    notes = [_note(60, 0.0, 0.5), _note(64, 0.01, 0.5), _note(67, 0.02, 0.5),
             _note(62, 2.0, 2.4), _note(57, 12.0, 13.0, 40)]
    a = analyze_notes(notes, 15.0)
    assert a["total_notes"] == 5
    assert a["pitch_range"] == {"low": "A3", "low_midi": 57, "high": "G4", "high_midi": 67}
    assert a["chords"]["count"] == 1 and a["chords"]["items"][0]["notes"] == ["C4", "E4", "G4"]
    assert [w["notes"] for w in a["density"]["windows"]] == [4, 1]
    assert a["gaps"][0] == {"start": 2.4, "end": 12.0, "duration": 9.6}
    assert abs(sum(a["pitch_class_histogram"].values()) - 1.0) < 1e-3
    assert a["velocity"]["min"] == 40
    shifted = shift_notes(notes, 30.0)
    assert shifted[0]["start"] == 30.0 and notes[0]["start"] == 0.0
    b = analyze_notes(shifted, 15.0, start_s=30.0)
    assert b["density"]["windows"][0]["start"] == 30.0
    assert analyze_notes([], 10.0)["total_notes"] == 0


def test_missing_basic_pitch_is_a_warning_not_a_failure(songs):
    cfg = FeatureConfig(use_essentia="no", compute_hpss=False, transcribe_notes=True,
                        basic_pitch_python="/nonexistent/python")
    r = extract_features(songs["click120"], cfg)
    assert r.notes is None
    assert any("note transcription skipped" in w for w in r.warnings)


def _bp_python():
    import os
    from music_cognition.features import notes
    py = os.environ.get("BASIC_PITCH_PYTHON")
    return py if notes.available(py) else None


@pytest.mark.skipif(_bp_python() is None, reason="basic-pitch not installed (set BASIC_PITCH_PYTHON)")
def test_basic_pitch_transcription_with_offset(songs):
    cfg = FeatureConfig(use_essentia="no", compute_hpss=False, transcribe_notes=True,
                        basic_pitch_python=_bp_python(), offset_s=4, duration_s=8)
    r = extract_features(songs["a_minor"], cfg).to_dict()
    n = r["notes"]
    assert n["provenance"] == "detected" and n["analysis"]["total_notes"] > 5
    assert min(x["start"] for x in n["notes"]) >= 4.0 - 0.05
    assert max(x["end"] for x in n["notes"]) <= 12.0 + 0.1
    assert r["cross_checks"]["key_vs_notes"]["agreement"] in ("same", "relative")


def test_spectrogram_png(songs, tmp_path):
    pytest.importorskip("PIL")
    out = tmp_path / "s.png"
    r = extract_features(songs["gap"], FeatureConfig(use_essentia="no", compute_hpss=False,
                                                     spectrogram_png=str(out), offset_s=2))
    assert out.exists() and out.stat().st_size > 1000
    art = r.artifacts[0]
    assert art["kind"] == "log_spectrogram_png" and art["start_s"] == 2


# ---------------------------------------------------------------- Ombre Brain ingest payload

def test_ingest_payload_contract(songs):
    from music_cognition.features import to_ingest_payload
    r = extract_features(songs["gap"], NO_ESS)
    p = to_ingest_payload(r, {"title": "test", "identifiers": {"netease": "186016"}})
    assert p["schema_version"] == "1.0"
    assert p["producer"]["kind"] == "extractor"
    assert p["track"]["identifiers"] == {"netease": "186016", "sha256": r.source["sha256"]}
    assert all(c["kind"] == "detected" for c in p["claims"])
    attrs = {c["attribute"] for c in p["claims"]}
    assert {"tempo_bpm", "key", "loudness_lufs", "dynamic_range_db", "silence"} <= attrs
    sil = next(c for c in p["claims"] if c["attribute"] == "silence")
    assert sil["evidence"][0]["start_sec"] == pytest.approx(8.0, abs=0.15)
    assert all(0 <= c.get("confidence", 0) <= 1 for c in p["claims"])
    assert p["features"]["tempo"] == r.global_features["tempo"].value
    json.dumps(p, ensure_ascii=False)
    # Same file + window -> same idempotency key.
    assert to_ingest_payload(r)["analysis_id"] == p["analysis_id"]


def test_ingest_payload_validates_against_brain_schema(songs):
    schema = pytest.importorskip("music_cognition.brain_mcp.schema")
    from music_cognition.features import to_ingest_payload
    r = extract_features(songs["gap"], FeatureConfig(use_essentia="no", compute_hpss=False,
                                                     offset_s=1, duration_s=15))
    p = to_ingest_payload(r, {"title": "test"})
    assert p["segment"] == {"start_sec": 1.0, "end_sec": 16.0}
    schema.AnalysisIngest.model_validate(p)


def test_extract_from_asset_duck_typing(songs):
    from types import SimpleNamespace
    from music_cognition.features import extract_features_from_asset
    r = extract_features_from_asset(SimpleNamespace(wav_path=songs["click120"], id="abc"), NO_ESS)
    assert r.source["asset_id"] == "abc"
    with pytest.raises(TypeError):
        extract_features_from_asset(SimpleNamespace(), NO_ESS)


def test_mp3_input_matches_wav(songs, tmp_path):
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    mp3 = tmp_path / "gap.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", songs["gap"], "-b:a", "192k", str(mp3)],
                   check=True, timeout=60)
    cfg = FeatureConfig(use_essentia="no", compute_hpss=False, offset_s=2, duration_s=10)
    a = extract_features(str(mp3), cfg).global_features
    b = extract_features(songs["gap"], cfg).global_features
    assert abs(a["integrated_loudness"].value - b["integrated_loudness"].value) < 0.5
    assert a["key"].value == b["key"].value


def test_resampled_44k_stereo_loads_at_analysis_rate(tmp_path):
    sr0 = 44100
    t = np.arange(sr0 * 6) / sr0
    x = (0.1 * np.sin(2 * np.pi * 997 * t)).astype(np.float32)
    p = _write(tmp_path / "s44.wav", np.stack([x, x]), sr0)
    r = extract_features(p, FeatureConfig(use_essentia="no", compute_hpss=False, offset_s=1, duration_s=4))
    assert r.source["analysis_sample_rate"] == SR and r.source["channels"] == 2
    assert abs(r.source["analyzed_duration_s"] - 4.0) < 0.01
    assert abs(r.global_features["integrated_loudness"].value + 20.0) < 0.15
