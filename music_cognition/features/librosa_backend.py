"""librosa-based objective features (always available)."""

from __future__ import annotations

import string

import numpy as np

from .config import FeatureConfig
from .schema import Event, Measurement, Section

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _r(x, digits=3):
    return None if x is None else round(float(x), digits)


def estimate_key(chroma_mean: np.ndarray) -> tuple[str, str, float, list]:
    """Krumhansl-Schmuckler key estimation.

    Returns (tonic, mode, confidence, top3). ``confidence`` blends the winning
    correlation with its margin over the runner-up, in [0, 1].
    """
    scores = []
    for i in range(12):
        for mode, prof in (("major", _MAJOR), ("minor", _MINOR)):
            r = np.corrcoef(chroma_mean, np.roll(prof, i))[0, 1]
            scores.append((0.0 if np.isnan(r) else float(r), PITCH_CLASSES[i], mode))
    scores.sort(reverse=True)
    best, second = scores[0][0], scores[1][0]
    margin = max(0.0, best - second)
    conf = float(np.clip(max(best, 0.0) * 0.5 + min(margin / 0.15, 1.0) * 0.5, 0.0, 1.0))
    top3 = [{"key": f"{t} {m}", "correlation": round(s, 3)} for s, t, m in scores[:3]]
    return scores[0][1], scores[0][2], conf, top3


def _octave_alternatives(bpm: float) -> list:
    return [round(bpm / 2, 2), round(bpm * 2, 2)]


def extract(y_mono: np.ndarray, sr: int, cfg: FeatureConfig) -> dict:
    """Compute librosa features. Returns a dict of parts for the extractor."""
    import librosa

    hop, n_fft = cfg.hop_length, cfg.n_fft
    g: dict[str, Measurement] = {}
    events: list[Event] = []
    warnings: list[str] = []
    duration = len(y_mono) / sr

    # --- spectrogram reused by several features
    S = np.abs(librosa.stft(y_mono, n_fft=n_fft, hop_length=hop))
    n_frames = S.shape[1]

    # --- level / dynamics (sample domain)
    peak = float(np.max(np.abs(y_mono))) if y_mono.size else 0.0
    rms = librosa.feature.rms(S=S, frame_length=n_fft)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)
    g["peak_dbfs"] = Measurement(_r(20 * np.log10(max(peak, 1e-10)), 2), "dBFS",
                                 "sample peak of mono downmix (not true-peak)")
    active = rms_db[rms_db > -60.0]
    if active.size:
        g["dynamic_range"] = Measurement(
            _r(np.percentile(active, 95) - np.percentile(active, 10), 2), "dB",
            "p95 - p10 of frame RMS (frames above -60 dBFS)")
        rms_mean = float(np.sqrt(np.mean(y_mono.astype(np.float64) ** 2)))
        g["crest_factor"] = Measurement(
            _r(20 * np.log10(max(peak, 1e-10) / max(rms_mean, 1e-10)), 2), "dB",
            "peak / overall RMS")

    # --- spectral shape
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y_mono, frame_length=n_fft, hop_length=hop)[0]
    voiced = rms_db > -60.0
    if not voiced.any():
        voiced = np.ones_like(rms_db, dtype=bool)

    def stat(name, arr, unit, method):
        a = arr[: len(voiced)][voiced[: len(arr)]]
        g[f"{name}_mean"] = Measurement(_r(np.mean(a), 3), unit, method + " (mean over non-silent frames)")
        g[f"{name}_std"] = Measurement(_r(np.std(a), 3), unit, method + " (std over non-silent frames)")

    stat("spectral_centroid", centroid, "Hz", "librosa.feature.spectral_centroid")
    stat("spectral_bandwidth", bandwidth, "Hz", "librosa.feature.spectral_bandwidth")
    stat("spectral_rolloff", rolloff, "Hz", "librosa.feature.spectral_rolloff p=0.85")
    stat("spectral_flatness", flatness, "ratio", "librosa.feature.spectral_flatness")
    stat("zero_crossing_rate", zcr, "ratio", "librosa.feature.zero_crossing_rate")
    g["spectral_contrast_mean"] = Measurement(
        [round(float(v), 3) for v in contrast[:, voiced[: contrast.shape[1]]].mean(axis=1)],
        "dB per band", "librosa.feature.spectral_contrast (7 bands, low->high)")

    # --- timbre summary (MFCC) for similarity / fingerprint modules
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)
    g["mfcc_mean"] = Measurement([round(float(v), 3) for v in mfcc.mean(axis=1)], "coef",
                                 "librosa.feature.mfcc n=13 mean")
    g["mfcc_std"] = Measurement([round(float(v), 3) for v in mfcc.std(axis=1)], "coef",
                                "librosa.feature.mfcc n=13 std")
    del mel

    # --- tuning + chroma + key
    tuning = float(librosa.estimate_tuning(S=S, sr=sr, n_fft=n_fft))
    g["tuning_offset"] = Measurement(_r(tuning * 100, 1), "cents",
                                     "librosa.estimate_tuning, relative to A4=440 Hz")
    g["reference_pitch"] = Measurement(_r(440.0 * 2 ** (tuning / 12), 2), "Hz",
                                       "A4 implied by tuning offset")
    chroma = librosa.feature.chroma_cqt(y=y_mono, sr=sr, hop_length=hop, tuning=tuning)
    chroma_mean = chroma[:, voiced[: chroma.shape[1]]].mean(axis=1) if chroma.shape[1] else np.zeros(12)
    g["chroma_mean"] = Measurement([round(float(v), 4) for v in chroma_mean], "energy",
                                   "librosa.feature.chroma_cqt mean, order C..B")
    tonic, mode, kconf, top3 = estimate_key(chroma_mean)
    g["key"] = Measurement(f"{tonic} {mode}", "", "Krumhansl-Schmuckler on chroma_cqt (librosa)",
                           confidence=_r(kconf, 3), alternatives=top3)

    # --- onsets / rhythm
    onset_env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S, ref=np.max), sr=sr)
    onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, hop_length=hop)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop)
    g["onset_rate"] = Measurement(_r(len(onset_times) / max(duration, 1e-6), 3), "onsets/s",
                                  "librosa.onset.onset_detect count / duration")

    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    tconf = None
    if len(beat_times) >= 4:
        ibi = np.diff(beat_times)
        cv = float(np.std(ibi) / max(np.mean(ibi), 1e-6))
        tconf = float(np.clip(1.0 - cv * 4.0, 0.0, 1.0))
        g["beat_regularity"] = Measurement(_r(1.0 - min(cv, 1.0), 3), "ratio",
                                           "1 - coefficient of variation of inter-beat intervals")
    else:
        warnings.append("librosa: fewer than 4 beats found; tempo unreliable")
        tconf = 0.0
    g["tempo"] = Measurement(_r(tempo, 2), "bpm", "librosa.beat.beat_track",
                             confidence=_r(tconf, 3), alternatives=_octave_alternatives(tempo),
                             notes="alternatives are half/double tempo (octave ambiguity)")

    # Tempo drift across the piece (local tempo via tempogram).
    if duration >= 20:
        try:
            local = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=hop,
                                          aggregate=None)
            local = local[local > 0]
            if local.size:
                g["tempo_variation"] = Measurement(
                    _r(np.percentile(local, 90) - np.percentile(local, 10), 2), "bpm",
                    "p90 - p10 of local tempogram tempo")
        except Exception as exc:  # pragma: no cover - defensive
            warnings.append(f"librosa: tempo_variation failed: {exc}")

    # --- harmonic / percussive split
    if cfg.compute_hpss:
        eh, ep = _hpss_energies(S)
        if eh + ep > 0:
            g["harmonic_ratio"] = Measurement(_r(eh / (eh + ep), 3), "ratio",
                                              "librosa.decompose.hpss energy share of harmonic part")

    # --- silence events
    intervals = librosa.effects.split(y_mono, top_db=cfg.silence_top_db,
                                      frame_length=n_fft, hop_length=hop)
    prev_end = 0
    gaps = []
    for s, e in intervals:
        gaps.append((prev_end, s))
        prev_end = e
    gaps.append((prev_end, len(y_mono)))
    for s, e in gaps:
        if (e - s) / sr >= cfg.min_silence_s:
            events.append(Event("silence", _r(s / sr, 2), _r(e / sr, 2),
                                detail=f"below -{cfg.silence_top_db:.0f} dB relative to peak"))

    # --- loudest moment
    if n_frames:
        k = int(np.argmax(rms_db))
        events.append(Event("loudest_frame", _r(librosa.frames_to_time(k, sr=sr, hop_length=hop), 2),
                            value=_r(rms_db[k], 2), unit="dBFS RMS"))

    # --- sections
    sections = _sections(y_mono, sr, cfg, chroma, mfcc, rms_db, centroid, duration, warnings)
    for a, b in zip(sections, sections[1:]):
        events.append(Event("section_boundary", _r(b.start, 2), detail=f"{a.label}->{b.label}"))

    # --- timeline frames (per window)
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    timeline = _timeline(frame_times, rms_db, centroid, onset_env, chroma, onset_times,
                         cfg.timeline_window_s, duration)

    return {
        "global": g,
        "events": events,
        "sections": sections,
        "beats": [round(float(t), 3) for t in beat_times],
        "onsets": [round(float(t), 3) for t in onset_times],
        "timeline": timeline,
        "warnings": warnings,
    }


def _hpss_energies(S: np.ndarray, block: int = 1500, kernel: int = 31) -> tuple[float, float]:
    """Harmonic / percussive energy of ``librosa.decompose.hpss(S)``, computed
    over time blocks (with kernel-wide overlap, so the result is the same) to
    keep peak memory to a few blocks instead of several full spectrograms."""
    import librosa

    pad = kernel // 2 + 1
    n = S.shape[1]
    eh = ep = 0.0
    for a in range(0, n, block):
        b = min(a + block, n)
        lo, hi = max(0, a - pad), min(n, b + pad)
        H, P = librosa.decompose.hpss(S[:, lo:hi], kernel_size=kernel)
        eh += float(np.sum(H[:, a - lo:b - lo].astype(np.float64) ** 2))
        ep += float(np.sum(P[:, a - lo:b - lo].astype(np.float64) ** 2))
        del H, P
    return eh, ep


def _sections(y, sr, cfg, chroma, mfcc, rms_db, centroid, duration, warnings):
    import librosa

    n = min(chroma.shape[1], mfcc.shape[1])
    if n < 8 or duration < cfg.section_every_s:
        return [Section(0.0, _r(duration, 2), "A",
                        _r(np.mean(rms_db), 2), _r(np.mean(centroid), 1))]
    feats = np.vstack([
        librosa.util.normalize(chroma[:, :n], axis=0),
        librosa.util.normalize(mfcc[1:, :n], axis=0),
    ])
    # Smooth over ~2 s so boundaries reflect sections, not notes.
    width = max(1, int(round(2.0 * sr / cfg.hop_length)))
    feats = librosa.decompose.nn_filter(feats, aggregate=np.median, width=min(width, n - 1) or 1) \
        if n > width * 2 else feats
    k = int(np.clip(round(duration / cfg.section_every_s), cfg.min_sections, cfg.max_sections))
    k = min(k, n)
    try:
        bounds = librosa.segment.agglomerative(feats, k)
    except Exception as exc:
        warnings.append(f"librosa: section segmentation failed: {exc}")
        bounds = np.array([0])
    bounds = sorted(set(int(b) for b in bounds) | {0})
    times = librosa.frames_to_time(bounds, sr=sr, hop_length=cfg.hop_length).tolist() + [duration]

    # Label sections by feature similarity (A, B, A', ...).
    means = []
    for i in range(len(bounds)):
        a, b = bounds[i], bounds[i + 1] if i + 1 < len(bounds) else n
        means.append(feats[:, a:max(b, a + 1)].mean(axis=1))
    labels: list[str] = []
    protos: list[np.ndarray] = []
    for m in means:
        best, best_sim = None, 0.0
        for j, p in enumerate(protos):
            sim = float(np.dot(m, p) / (np.linalg.norm(m) * np.linalg.norm(p) + 1e-9))
            if sim > best_sim:
                best, best_sim = j, sim
        if best is not None and best_sim >= 0.97:
            labels.append(string.ascii_uppercase[best % 26])
        else:
            protos.append(m)
            labels.append(string.ascii_uppercase[(len(protos) - 1) % 26])

    out = []
    hop_t = cfg.hop_length / sr
    for i, lab in enumerate(labels):
        s, e = times[i], times[i + 1]
        fa, fb = int(s / hop_t), max(int(e / hop_t), int(s / hop_t) + 1)
        out.append(Section(_r(s, 2), _r(e, 2), lab,
                           _r(np.mean(rms_db[fa:fb]), 2), _r(np.mean(centroid[fa:fb]), 1)))
    return out


def _timeline(frame_times, rms_db, centroid, onset_env, chroma, onset_times, win, duration):
    n_win = int(np.ceil(duration / win)) if duration > 0 else 0
    idx = np.minimum((frame_times // win).astype(int), max(n_win - 1, 0))
    onset_idx = np.minimum((np.asarray(onset_times) // win).astype(int), max(n_win - 1, 0))
    onset_counts = np.bincount(onset_idx, minlength=n_win) if len(onset_times) else np.zeros(n_win)
    rows = []
    for w in range(n_win):
        m = idx == w
        if not m.any():
            continue
        level = float(np.mean(rms_db[m]))
        cm = chroma[:, m[: chroma.shape[1]]].mean(axis=1) if chroma.shape[1] else None
        if level <= -60.0:
            cm = None  # no meaningful pitch content in a silent window
        rows.append({
            "t": round(w * win, 3),
            "rms_db": _r(level, 2),
            "centroid_hz": _r(np.mean(centroid[m]), 1),
            "onset_strength": _r(np.mean(onset_env[m[: len(onset_env)]]), 3),
            "onsets": int(onset_counts[w]),
            "dominant_pitch_class": PITCH_CLASSES[int(np.argmax(cm))] if cm is not None and cm.sum() > 0 else None,
        })
    return {"window_s": win, "frames": rows}
