"""
Objective feature extraction for version comparison (pure numpy).
版本比较用的客观特征提取（仅依赖 numpy）。

Why not librosa? The comparison engine must run inside a small worker
container and in CI without native deps. Everything here is a well-known
DSP measurement; if the feature-extraction module (thread 2) is available,
``FeatureTrack`` can be filled from its output instead — the comparison code
only consumes the arrays below.

Produced per recording:
  chroma       (T, 12)  tuning-corrected pitch-class energy at ``frame_rate`` fps
  rms_db       (T,)     frame loudness in dBFS (recording level, NOT musical dynamics)
  centroid_hz  (T,)     spectral centroid, a brightness proxy
  flux         (T,)     spectral flux (onset strength), pooled
  onset_env    (N,)     spectral flux at analysis rate (~43 fps)
  tuning_cents          deviation of the recording's reference pitch from A4=440 Hz
  tempo_bpm             global tempo estimate (octave errors possible)
  onset_times           detected note/attack onsets in seconds

The extraction streams the STFT in chunks, so peak memory is roughly
``chunk_frames * n_fft * 8`` bytes on top of the decoded audio.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .schema import FEATURE_VERSION

EPS = 1e-10


@dataclass
class FeatureParams:
    sr: int = 22050
    n_fft: int = 4096
    hop: int = 512
    frame_rate: float = 10.0          # pooled rate used for alignment/comparison
    fmin: float = 55.0
    fmax: float = 4200.0
    peak_floor_db: float = -60.0      # ignore spectral peaks this far below the frame max
    chunk_frames: int = 256


@dataclass
class FeatureTrack:
    duration_s: float
    frame_rate: float
    chroma: np.ndarray
    rms_db: np.ndarray
    centroid_hz: np.ndarray
    flux: np.ndarray
    onset_env: np.ndarray
    onset_rate: float
    onset_times: np.ndarray
    tuning_cents: float
    tuning_strength: float
    tempo_bpm: float
    tempo_confidence: float
    feature_version: str = FEATURE_VERSION
    params: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.chroma.shape[0])

    def times(self) -> np.ndarray:
        return np.arange(self.n_frames) / self.frame_rate

    def active_mask(self, floor_db: float = 45.0) -> np.ndarray:
        """Frames that are not near-silence (relative to the track's loud part)."""
        ref = np.percentile(self.rms_db, 95)
        return self.rms_db > ref - floor_db

    # ---- caching: features are model-independent, store them once --------
    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        meta = {
            k: getattr(self, k)
            for k in ("duration_s", "frame_rate", "onset_rate", "tuning_cents",
                      "tuning_strength", "tempo_bpm", "tempo_confidence",
                      "feature_version", "params")
        }
        np.savez_compressed(
            buf, chroma=self.chroma, rms_db=self.rms_db, centroid_hz=self.centroid_hz,
            flux=self.flux, onset_env=self.onset_env, onset_times=self.onset_times,
            meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8),
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> "FeatureTrack":
        z = np.load(io.BytesIO(data), allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode())
        return cls(
            chroma=z["chroma"], rms_db=z["rms_db"], centroid_hz=z["centroid_hz"],
            flux=z["flux"], onset_env=z["onset_env"], onset_times=z["onset_times"], **meta,
        )


# ---------------------------------------------------------------------------
# STFT pass
# ---------------------------------------------------------------------------

def _frames(y_pad: np.ndarray, start: int, count: int, n_fft: int, hop: int) -> np.ndarray:
    idx = start * hop
    seg = y_pad[idx: idx + (count - 1) * hop + n_fft]
    shape = (count, n_fft)
    strides = (seg.strides[0] * hop, seg.strides[0])
    return np.lib.stride_tricks.as_strided(seg, shape=shape, strides=strides)


def _stft_pass(y: np.ndarray, p: FeatureParams):
    n_fft, hop, sr = p.n_fft, p.hop, p.sr
    pad = n_fft // 2
    y_pad = np.pad(y.astype(np.float32, copy=False), (pad, pad))
    n_frames = 1 + len(y) // hop
    window = np.hanning(n_fft).astype(np.float32)
    win_rms = float(np.sqrt(np.mean(window ** 2)))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr).astype(np.float32)
    k_lo = max(2, int(np.ceil(p.fmin * n_fft / sr)))
    k_hi = min(len(freqs) - 2, int(p.fmax * n_fft / sr))

    rms = np.empty(n_frames, np.float32)
    centroid = np.empty(n_frames, np.float32)
    flux = np.empty(n_frames, np.float32)
    hist120 = np.zeros((n_frames, 120), np.float32)
    tuning_vec = 0.0 + 0.0j
    tuning_w = 0.0
    prev_log: Optional[np.ndarray] = None

    for start in range(0, n_frames, p.chunk_frames):
        count = min(p.chunk_frames, n_frames - start)
        fr = _frames(y_pad, start, count, n_fft, hop) * window
        rms[start:start + count] = np.sqrt(np.mean(fr ** 2, axis=1)) / win_rms
        mag = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
        msum = mag.sum(axis=1)
        centroid[start:start + count] = np.where(
            msum > EPS, (mag * freqs).sum(axis=1) / np.maximum(msum, EPS), np.nan)

        logm = np.log1p(100.0 * mag)
        prev = logm[:1] if prev_log is None else prev_log
        diff = np.diff(np.vstack([prev, logm]), axis=0)
        flux[start:start + count] = np.maximum(diff, 0.0).mean(axis=1)
        prev_log = logm[-1:]

        # --- spectral peaks -> fine pitch histogram + tuning --------------
        band = mag[:, k_lo - 1: k_hi + 2]
        a, b, c = band[:, :-2], band[:, 1:-1], band[:, 2:]
        frame_max = band.max(axis=1, keepdims=True)
        floor = frame_max * (10.0 ** (p.peak_floor_db / 20.0))
        is_peak = (b > a) & (b >= c) & (b > floor) & (b > 1e-6)
        fi, ki = np.nonzero(is_peak)
        if fi.size:
            la = np.log(a[fi, ki] + EPS)
            lb = np.log(b[fi, ki] + EPS)
            lc = np.log(c[fi, ki] + EPS)
            denom = la - 2 * lb + lc
            delta = np.where(np.abs(denom) > EPS, 0.5 * (la - lc) / np.where(denom == 0, 1, denom), 0.0)
            delta = np.clip(delta, -0.5, 0.5)
            f = (ki + k_lo + delta) * sr / n_fft
            midi_c = 100.0 * (69.0 + 12.0 * np.log2(np.maximum(f, 1.0) / 440.0))  # cents
            w = b[fi, ki].astype(np.float64)
            tuning_vec += np.sum(w * np.exp(2j * np.pi * midi_c / 100.0))
            tuning_w += float(w.sum())
            bins = np.round(midi_c / 10.0).astype(np.int64) % 120
            np.add.at(hist120, (fi + start, bins), w.astype(np.float32))

    tuning_cents = float(np.angle(tuning_vec) / (2 * np.pi) * 100.0) if tuning_w > 0 else 0.0
    tuning_strength = float(abs(tuning_vec) / tuning_w) if tuning_w > 0 else 0.0
    return rms, centroid, flux, hist120, tuning_cents, tuning_strength


def fold_chroma(hist120: np.ndarray, tuning_cents: float) -> np.ndarray:
    """Fold a 10-cent pitch histogram into 12 tuning-centred pitch classes (C=0)."""
    shift = int(np.round(tuning_cents / 10.0))
    h = np.roll(hist120, -shift + 5, axis=1)          # bin 0 now starts at C-50c
    return h.reshape(h.shape[0], 12, 10).sum(axis=2)


def _pool(values: np.ndarray, groups: np.ndarray, n_out: int, weights=None) -> np.ndarray:
    if values.ndim == 1:
        v = np.nan_to_num(values.astype(np.float64))
        w = np.ones_like(v) if weights is None else weights
        num = np.bincount(groups, weights=v * w, minlength=n_out)
        den = np.bincount(groups, weights=w, minlength=n_out)
        return (num / np.maximum(den, EPS)).astype(np.float32)
    out = np.zeros((n_out, values.shape[1]), np.float64)
    np.add.at(out, groups, values)
    return out.astype(np.float32)


def estimate_tempo(onset_env: np.ndarray, rate: float,
                   bpm_min: float = 30, bpm_max: float = 240) -> tuple[float, float]:
    """Autocorrelation tempo with a log-normal prior around 110 BPM."""
    x = onset_env.astype(np.float64) - onset_env.mean()
    if len(x) < 8 or np.allclose(x, 0):
        return 0.0, 0.0
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    spec = np.fft.rfft(x, n)
    ac = np.fft.irfft(spec * np.conj(spec), n)[: len(x)]
    ac /= max(ac[0], EPS)
    lag_min = max(1, int(np.floor(60.0 * rate / bpm_max)))
    lag_max = min(len(ac) - 2, int(np.ceil(60.0 * rate / bpm_min)))
    if lag_max <= lag_min:
        return 0.0, 0.0
    lags = np.arange(lag_min, lag_max + 1)
    bpm = 60.0 * rate / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 110.0) / 1.0) ** 2)
    score = ac[lags] * prior
    i = int(np.argmax(score))
    lag = lags[i]
    # parabolic refinement on the raw autocorrelation
    y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
    d = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / d if abs(d) > EPS else 0.0
    best_bpm = 60.0 * rate / (lag + float(np.clip(off, -0.5, 0.5)))
    conf = float(np.clip(ac[lag], 0.0, 1.0))
    return float(best_bpm), conf


def pick_onsets(env: np.ndarray, rate: float, min_gap_s: float = 0.05) -> np.ndarray:
    if len(env) < 3:
        return np.zeros(0)
    w = max(1, int(0.25 * rate))
    kernel = np.ones(2 * w + 1) / (2 * w + 1)
    local_mean = np.convolve(env, kernel, mode="same")
    thresh = local_mean + 0.5 * env.std()
    is_max = (env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > thresh[1:-1])
    idx = np.nonzero(is_max)[0] + 1
    out, last = [], -1e9
    gap = min_gap_s * rate
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.asarray(out, dtype=np.float64) / rate


def extract_features(y: np.ndarray, params: Optional[FeatureParams] = None) -> FeatureTrack:
    p = params or FeatureParams()
    if y.ndim != 1:
        raise ValueError("expected mono audio")
    rms, centroid, flux, hist120, tuning, tuning_strength = _stft_pass(y, p)
    rate = p.sr / p.hop
    duration = len(y) / p.sr

    n_out = max(1, int(np.ceil(duration * p.frame_rate)))
    groups = np.minimum((np.arange(len(rms)) / rate * p.frame_rate).astype(np.int64), n_out - 1)
    power = _pool(rms.astype(np.float64) ** 2, groups, n_out)
    rms_db = (10.0 * np.log10(power + EPS)).astype(np.float32)
    rms_db = np.maximum(rms_db, -100.0)
    cent = _pool(centroid, groups, n_out, weights=(rms.astype(np.float64) ** 2) * ~np.isnan(centroid))
    flux_p = _pool(flux, groups, n_out)
    chroma = _pool(fold_chroma(hist120, tuning), groups, n_out)

    tempo, tempo_conf = estimate_tempo(flux, rate)
    onsets = pick_onsets(flux, rate)
    return FeatureTrack(
        duration_s=float(duration), frame_rate=float(p.frame_rate), chroma=chroma,
        rms_db=rms_db, centroid_hz=cent, flux=flux_p, onset_env=flux.astype(np.float32),
        onset_rate=float(rate), onset_times=onsets, tuning_cents=tuning,
        tuning_strength=tuning_strength, tempo_bpm=tempo, tempo_confidence=tempo_conf,
        params={"sr": p.sr, "n_fft": p.n_fft, "hop": p.hop, "frame_rate": p.frame_rate},
    )
