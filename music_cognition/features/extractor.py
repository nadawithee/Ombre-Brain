"""Orchestrates loading, both backends, cross-checks, and the final report."""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from typing import Optional

import numpy as np

from . import essentia_backend, librosa_backend, loudness, notes as notes_mod
from .config import FeatureConfig
from .schema import ENGINE_VERSION, FeatureReport, Measurement

_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#",
               "Cb": "B", "Fb": "E", "E#": "F", "B#": "C"}


class AudioLoadError(RuntimeError):
    """The file could not be decoded (corrupt, unsupported codec, empty)."""


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_audio(path: str, cfg: FeatureConfig) -> tuple[np.ndarray, int, dict]:
    """Load (channels, n) float32 at ``cfg.sample_rate``, honouring offset/duration caps."""
    import librosa

    if not os.path.isfile(path):
        raise AudioLoadError(f"file not found: {path}")
    duration = cfg.duration_s
    truncated = False
    try:
        total = float(librosa.get_duration(path=path))
    except Exception:
        total = None
    if cfg.max_duration_s is not None:
        if duration is None or duration > cfg.max_duration_s:
            remaining = None if total is None else max(0.0, total - cfg.offset_s)
            if remaining is None or remaining > cfg.max_duration_s:
                duration = cfg.max_duration_s
                truncated = True
    y = None
    try:
        y, sr = _load_streaming(path, cfg.sample_rate, cfg.offset_s, duration)
    except Exception:
        y = None  # format libsndfile can't seek/decode: fall back to librosa/audioread
    if y is None:
        try:
            y, sr = librosa.load(path, sr=cfg.sample_rate, mono=False,
                                 offset=cfg.offset_s, duration=duration, dtype=np.float32)
        except Exception as exc:
            raise AudioLoadError(f"cannot decode {path}: {exc}") from exc
    y = np.atleast_2d(y)
    if y.shape[-1] == 0:
        raise AudioLoadError(f"no audio samples in {path} (offset {cfg.offset_s}s)")
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    info = {
        "file_duration_s": None if total is None else round(total, 3),
        "offset_s": cfg.offset_s,
        "analyzed_duration_s": round(y.shape[-1] / sr, 3),
        "truncated": truncated,
        "channels": int(y.shape[0]),
        "analysis_sample_rate": sr,
    }
    return y, sr, info


def _load_streaming(path: str, sr: int, offset_s: float, duration_s: Optional[float],
                    block_s: float = 10.0) -> tuple[np.ndarray, int]:
    """Decode with libsndfile and resample with soxr block by block.

    Peak memory is the output array plus one block, instead of the whole file
    at its native rate plus a resampling copy (~250 MB saved on a 5 min
    44.1 kHz stereo file).
    """
    import soundfile as sf
    import soxr

    with sf.SoundFile(path) as f:
        sr0, ch = f.samplerate, f.channels
        start = int(round((offset_s or 0.0) * sr0))
        if start >= f.frames:
            return np.zeros((ch, 0), np.float32), sr
        f.seek(start)
        frames = f.frames - start
        if duration_s is not None:
            frames = min(frames, int(round(duration_s * sr0)))
        rs = soxr.ResampleStream(sr0, sr, ch, dtype="float32", quality="HQ") if sr0 != sr else None
        out, remaining = [], frames
        while remaining > 0:
            blk = f.read(min(remaining, int(block_s * sr0)), dtype="float32", always_2d=True)
            if len(blk) == 0:
                break
            remaining -= len(blk)
            out.append(rs.resample_chunk(blk, last=remaining <= 0) if rs else blk)
        if rs is not None and remaining > 0:
            out.append(rs.resample_chunk(np.zeros((0, ch), np.float32), last=True))
    y = np.concatenate(out, axis=0) if out else np.zeros((0, ch), np.float32)
    return np.ascontiguousarray(y.T), sr


def _normalize_key(k: str) -> tuple[str, str]:
    tonic, _, mode = k.partition(" ")
    return _ENHARMONIC.get(tonic, tonic), mode


def compare_keys(a: str, b: str) -> str:
    """same | relative | parallel | fifth | different."""
    pcs = librosa_backend.PITCH_CLASSES
    ta, ma = _normalize_key(a)
    tb, mb = _normalize_key(b)
    if ta not in pcs or tb not in pcs:
        return "different"
    ia, ib = pcs.index(ta), pcs.index(tb)
    if ia == ib and ma == mb:
        return "same"
    if ia == ib:
        return "parallel"
    if ma != mb:
        major, minor = (ia, ib) if ma == "major" else (ib, ia)
        if (major - 3) % 12 == minor:
            return "relative"
    if ma == mb and (ia - ib) % 12 in (5, 7):
        return "fifth"
    return "different"


def compare_tempi(a: float, b: float, tol: float = 0.04) -> str:
    """same | octave (x2 / x0.5) | triple (x3 / x1/3) | different."""
    if not a or not b:
        return "different"
    r = a / b
    for ratio, name in ((1.0, "same"), (2.0, "octave"), (0.5, "octave"),
                        (3.0, "triple"), (1 / 3, "triple"), (1.5, "dotted"), (2 / 3, "dotted")):
        if abs(r / ratio - 1.0) <= tol:
            return name
    return "different"


def _want_essentia(cfg: FeatureConfig) -> bool:
    if cfg.use_essentia == "no":
        return False
    ok = essentia_backend.available()
    if cfg.use_essentia == "yes" and not ok:
        raise RuntimeError("use_essentia='yes' but essentia is not importable")
    return ok


def extract_features(path: str, cfg: Optional[FeatureConfig] = None) -> FeatureReport:
    """Analyse one audio file and return a :class:`FeatureReport`."""
    cfg = cfg or FeatureConfig()
    import librosa

    t0 = time.monotonic()
    y, sr, info = load_audio(path, cfg)
    source = {"path": os.path.abspath(path), "sha256": file_sha256(path), **info}
    use_ess = _want_essentia(cfg)
    report = FeatureReport(
        source=source,
        params=cfg.to_dict(),
        extractors={"engine": ENGINE_VERSION, "librosa": librosa.__version__,
                    "numpy": np.__version__,
                    "essentia": essentia_backend.version() if use_ess else None},
    )
    if info["truncated"]:
        report.warnings.append(
            f"audio truncated to max_duration_s={cfg.max_duration_s}s; analyse later parts with offset_s")

    # Loudness on the original channels (BS.1770 sums channel powers).
    il = loudness.integrated_loudness(y, sr)
    lra = loudness.loudness_range(y, sr)
    g = report.global_features
    g["integrated_loudness"] = Measurement(None if il is None else round(il, 2), "LUFS",
                                           "ITU-R BS.1770-4 gated, computed at analysis sample rate")
    if lra is not None:
        g["loudness_range"] = Measurement(round(lra, 2), "LU", "EBU Tech 3342 (3 s short-term)")
    if il is None:
        report.warnings.append("signal is (near) silent: integrated loudness undefined")
    win_lufs = loudness.windowed_loudness(y, sr, cfg.timeline_window_s)

    y_mono = np.mean(y, axis=0) if y.shape[0] > 1 else y[0]
    del y

    lib = librosa_backend.extract(y_mono, sr, cfg)
    report.warnings.extend(lib["warnings"])
    g.update(lib["global"])
    report.events.extend(lib["events"])
    report.sections = lib["sections"]
    report.timeline = lib["timeline"]
    for row in report.timeline.get("frames", []):
        i = int(round(row["t"] / cfg.timeline_window_s))
        row["loudness_lufs"] = round(float(win_lufs[i]), 2) if i < len(win_lufs) and win_lufs[i] > -70 else None
    if cfg.include_event_lists:
        report.beats = lib["beats"]
        report.onsets = lib["onsets"]

    if use_ess:
        try:
            ess = essentia_backend.extract(y_mono, sr)
        except Exception as exc:  # keep librosa result if Essentia crashes
            ess = {"global": {}, "beats": [], "warnings": [f"essentia: failed entirely: {exc}"]}
        report.warnings.extend(ess["warnings"])
        eg = ess["global"]
        if "danceability" in eg:
            g["danceability"] = eg["danceability"]
        lt, et = lib["global"].get("tempo"), eg.get("tempo")
        if lt and et:
            agreement = compare_tempi(lt.value, et.value)
            report.cross_checks["tempo"] = {"librosa": lt.value, "essentia": et.value,
                                            "agreement": agreement}
            if agreement == "different":
                report.warnings.append(
                    f"tempo backends disagree: librosa {lt.value} vs essentia {et.value} bpm")
        lk, ek = lib["global"].get("key"), eg.get("key")
        if lk and ek:
            ek = Measurement(" ".join(_normalize_key(ek.value)), ek.unit, ek.method,
                             ek.confidence, ek.alternatives, ek.notes)
            eg["key"] = ek
            agreement = compare_keys(lk.value, ek.value)
            report.cross_checks["key"] = {"librosa": lk.value, "essentia": ek.value,
                                          "agreement": agreement}
            if agreement == "different":
                report.warnings.append(f"key backends disagree: librosa {lk.value} vs essentia {ek.value}")
        if cfg.prefer == "essentia":
            for name in ("tempo", "key"):
                if name in eg:
                    g[f"{name}_librosa"] = g[name]
                    g[name] = eg[name]
            if et and cfg.include_event_lists and ess["beats"]:
                report.beats = ess["beats"]
        else:
            for name in ("tempo", "key"):
                if name in eg:
                    g[f"{name}_essentia"] = eg[name]

    # Reduce confidence when the two backends disagree.
    for name in ("tempo", "key"):
        cc = report.cross_checks.get(name)
        m = g.get(name)
        if cc and m and m.confidence is not None:
            factor = {"same": 1.0, "octave": 0.8, "relative": 0.8, "fifth": 0.7,
                      "parallel": 0.7, "dotted": 0.6, "triple": 0.6}.get(cc["agreement"], 0.4)
            m.confidence = round(min(1.0, m.confidence * factor + (0.1 if factor == 1.0 else 0.0)), 3)

    offset = float(cfg.offset_s or 0.0)
    if cfg.spectrogram_png:
        _spectrogram(report, y_mono, sr, cfg, offset)
    if cfg.transcribe_notes:
        _transcribe(report, y_mono, sr, cfg, offset, lib["global"].get("key"))

    report.elapsed_s = round(time.monotonic() - t0, 3)
    return report


def _spectrogram(report, y_mono, sr, cfg, offset):
    from . import spectrogram
    if not spectrogram.available():
        report.warnings.append("spectrogram skipped: Pillow not installed")
        return
    try:
        report.artifacts.append(spectrogram.render(y_mono, sr, cfg.spectrogram_png,
                                                   time_offset_s=offset))
    except Exception as exc:
        report.warnings.append(f"spectrogram failed: {exc}")


def _transcribe(report, y_mono, sr, cfg, offset, chroma_key):
    """basic-pitch on exactly the analysed window, times shifted to file time."""
    import soundfile as sf

    fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="mc_notes_")
    os.close(fd)
    try:
        sf.write(tmp, y_mono, sr, subtype="FLOAT")
        raw = notes_mod.transcribe(tmp, cfg.basic_pitch_python, cfg.transcription_timeout_s)
    except notes_mod.TranscriptionUnavailable as exc:
        report.warnings.append(f"note transcription skipped: {exc}")
        return
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    notes = notes_mod.shift_notes(raw.get("notes", []), offset)
    duration = len(y_mono) / sr
    analysis = notes_mod.analyze_notes(notes, duration, start_s=offset,
                                       density_window_s=cfg.notes_density_window_s,
                                       contour_window_s=cfg.notes_contour_window_s)
    report.notes = {
        "provenance": "detected",
        "detector": "neural note transcription",
        "model": raw.get("model"),
        "basic_pitch": raw.get("basic_pitch"),
        "caveat": "model-based transcription: expect spurious notes on dense mixes, drums and vocals",
        "notes": notes,
        "analysis": analysis,
    }
    report.extractors["basic_pitch"] = raw.get("basic_pitch")
    hist = analysis.get("pitch_class_histogram")
    if chroma_key is not None and hist and sum(hist.values()) > 0:
        tonic, mode, conf, _ = librosa_backend.estimate_key(np.array(list(hist.values())))
        nk = f"{tonic} {mode}"
        report.cross_checks["key_vs_notes"] = {
            "chroma": chroma_key.value, "notes": nk, "notes_confidence": round(conf, 3),
            "agreement": compare_keys(chroma_key.value, nk)}
