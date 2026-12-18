# ============================================================
# music_memory.fingerprint — landmark fingerprints + objective descriptor
# 音频指纹（频谱峰值对 landmark）与客观描述子
#
# Pure numpy. No model, no network, no API cost. The output depends only on
# the audio signal and the algorithm version, so it never needs to be rebuilt
# when an audio-understanding model is swapped.
# 纯 numpy 实现，仅取决于音频信号与算法版本；更换理解模型无需重建。
#
# This is the compute-heavy half. Run it on a worker (or locally) and ship
# the resulting ``AnalysisPacket`` JSON to the lightweight VPS store.
# 这是计算密集部分：在 worker 上运行，把 AnalysisPacket JSON 发给 VPS 存储。
# ============================================================

from __future__ import annotations

import base64
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audio_io import CANONICAL_SR, pcm_sha256

FP_ALGO = "landmark-v1"
DESCRIPTOR_SPACE = "objective:builtin-v1"

N_FFT = 1024
HOP = 256  # ≈ 23.2 ms per frame at 11025 Hz
FRAME_SECONDS = HOP / CANONICAL_SR

# Peak / pair parameters (part of FP_ALGO: changing them requires a new algo id)
# 参数属于算法版本的一部分：修改它们必须换新的 FP_ALGO 名称
PEAK_FREQ_RADIUS = 12      # bins
PEAK_TIME_RADIUS = 6       # frames
PEAKS_PER_SECOND = 12
FAN_OUT = 6
PAIR_DT_MIN, PAIR_DT_MAX = 1, 63   # frames (6 bits)
PAIR_DF_MAX = 96                   # bins
DYNAMIC_RANGE_DB = 60.0

DESCRIPTOR_NAMES: list[str] = (
    [
        "centroid_mean", "centroid_std", "bandwidth_mean",
        "rolloff_mean", "rolloff_std", "flatness_mean",
        "rms_db_mean", "rms_db_std", "dynamic_range_db",
        "flux_mean", "flux_std", "onset_rate",
        "tempo_bpm_norm",
    ]
    + [f"chroma_{p}" for p in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")]
    + ["band_low", "band_mid", "band_high"]
)


# ------------------------------------------------------------------
# Data containers / 数据容器
# ------------------------------------------------------------------

def _pack(arr: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(arr, dtype="<u4").tobytes(), 6)).decode()


def _unpack(s: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(s)), dtype="<u4").copy()


@dataclass
class Fingerprint:
    """Landmark hashes with their anchor frame. 指纹哈希及锚点帧号。"""
    hashes: np.ndarray            # uint32, 24 significant bits
    offsets: np.ndarray           # uint32 frame index of anchor peak
    algo: str = FP_ALGO
    frame_seconds: float = FRAME_SECONDS

    def __len__(self) -> int:
        return int(self.hashes.size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algo": self.algo,
            "frame_seconds": self.frame_seconds,
            "count": len(self),
            "hashes": _pack(self.hashes),
            "offsets": _pack(self.offsets),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Fingerprint":
        return cls(
            hashes=_unpack(d["hashes"]),
            offsets=_unpack(d["offsets"]),
            algo=d.get("algo", FP_ALGO),
            frame_seconds=float(d.get("frame_seconds", FRAME_SECONDS)),
        )


@dataclass
class AnalysisPacket:
    """
    Everything the VPS needs to remember a recording, produced offline.
    worker 产出的完整分析包：VPS 只需写库，不做重计算。
    """
    pcm_sha256: str
    duration_s: float
    fingerprint: Fingerprint
    descriptor: dict[str, float]
    descriptor_space: str = DESCRIPTOR_SPACE
    file_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def descriptor_vector(self) -> np.ndarray:
        return np.array([self.descriptor[k] for k in DESCRIPTOR_NAMES], dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "music_memory.analysis_packet/1",
            "pcm_sha256": self.pcm_sha256,
            "file_sha256": self.file_sha256,
            "duration_s": self.duration_s,
            "fingerprint": self.fingerprint.to_dict(),
            "descriptor_space": self.descriptor_space,
            "descriptor": self.descriptor,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnalysisPacket":
        if d.get("schema") != "music_memory.analysis_packet/1":
            raise ValueError(f"unsupported packet schema: {d.get('schema')!r}")
        return cls(
            pcm_sha256=d["pcm_sha256"],
            file_sha256=d.get("file_sha256"),
            duration_s=float(d["duration_s"]),
            fingerprint=Fingerprint.from_dict(d["fingerprint"]),
            descriptor={k: float(v) for k, v in d["descriptor"].items()},
            descriptor_space=d.get("descriptor_space", DESCRIPTOR_SPACE),
            extra=d.get("extra") or {},
        )


# ------------------------------------------------------------------
# Spectrogram / 频谱
# ------------------------------------------------------------------

def magnitude_spectrogram(x: np.ndarray, block_frames: int = 1024) -> np.ndarray:
    """
    |STFT| as float32 (frames × bins), computed in blocks to bound peak memory.
    分块计算 STFT 幅度谱，控制峰值内存。
    """
    x = np.asarray(x, dtype=np.float32)
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    n_frames = 1 + (x.size - N_FFT) // HOP
    win = np.hanning(N_FFT).astype(np.float32)
    out = np.empty((n_frames, N_FFT // 2 + 1), dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    for s in range(0, n_frames, block_frames):
        blk = frames[s:s + block_frames] * win
        out[s:s + blk.shape[0]] = np.abs(np.fft.rfft(blk, axis=1)).astype(np.float32)
    return out


def _max_filter_1d(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * a.ndim
    pad[axis] = (radius, radius)
    p = np.pad(a, pad, mode="constant", constant_values=-np.inf)
    return np.lib.stride_tricks.sliding_window_view(p, 2 * radius + 1, axis=axis).max(axis=-1)


# ------------------------------------------------------------------
# Landmark fingerprint / 指纹
# ------------------------------------------------------------------

def find_peaks(mag: np.ndarray, block_frames: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (frame_idx, bin_idx) of salient local maxima, time-sorted.
    Works block-wise (with a time margin) so peak memory stays ~O(block).
    分块寻峰（带时间边距），峰值内存只与块大小相关。
    """
    n = mag.shape[0]
    if n == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    floor = 20.0 * float(np.log10(float(mag.max()) + 1e-6)) - DYNAMIC_RANGE_DB
    ts, fs, ms = [], [], []
    r = PEAK_TIME_RADIUS
    for s0 in range(0, n, block_frames):
        a, b = max(0, s0 - r), min(n, s0 + block_frames + r)
        log_s = np.log10(mag[a:b] + 1e-6, dtype=np.float32) * 20.0
        m = _max_filter_1d(log_s, PEAK_FREQ_RADIUS, axis=1)
        m = _max_filter_1d(m, r, axis=0)
        is_peak = (log_s == m) & (log_s > floor)
        del m
        is_peak[:, :2] = False  # ignore DC / sub-bass rumble bins
        lo, hi = s0 - a, s0 - a + min(block_frames, n - s0)
        t, f = np.nonzero(is_peak[lo:hi])
        ms.append(log_s[lo:hi][t, f])
        ts.append(t + s0)
        fs.append(f)
    t, f, mags = np.concatenate(ts), np.concatenate(fs), np.concatenate(ms)
    if t.size == 0:
        return t, f

    # density control: keep the strongest peaks in each ~1 s window
    # 密度控制：每秒只保留最强的若干个峰
    win = max(1, int(round(1.0 / FRAME_SECONDS)))
    bucket = t // win
    order = np.lexsort((-mags, bucket))
    t, f, bucket = t[order], f[order], bucket[order]
    first = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1]
    rank = np.arange(t.size) - np.repeat(first, np.diff(np.r_[first, t.size]))
    keep = rank < PEAKS_PER_SECOND
    t, f = t[keep], f[keep]
    order = np.lexsort((f, t))
    return t[order], f[order]


def hash_peaks(t: np.ndarray, f: np.ndarray) -> Fingerprint:
    """Pair each anchor with up to FAN_OUT later peaks → 24-bit hashes."""
    hashes: list[int] = []
    offsets: list[int] = []
    n = t.size
    for i in range(n):
        ti, fi = int(t[i]), int(f[i])
        got = 0
        j = i + 1
        while j < n and got < FAN_OUT:
            dt = int(t[j]) - ti
            if dt > PAIR_DT_MAX:
                break
            if dt >= PAIR_DT_MIN and abs(int(f[j]) - fi) <= PAIR_DF_MAX:
                f1, f2 = min(fi, 511), min(int(f[j]), 511)
                hashes.append((f1 << 15) | (f2 << 6) | dt)
                offsets.append(ti)
                got += 1
            j += 1
    return Fingerprint(np.asarray(hashes, dtype=np.uint32), np.asarray(offsets, dtype=np.uint32))


def fingerprint_from_magnitude(mag: np.ndarray) -> Fingerprint:
    t, f = find_peaks(mag)
    return hash_peaks(t, f)


def fingerprint_samples(x: np.ndarray) -> Fingerprint:
    return fingerprint_from_magnitude(magnitude_spectrogram(x))


# ------------------------------------------------------------------
# Objective descriptor (model-free similarity space)
# 客观描述子：与模型无关的相似度向量空间
# ------------------------------------------------------------------

def _chroma_matrix(sr: int) -> np.ndarray:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    M = np.zeros((freqs.size, 12), dtype=np.float32)
    valid = (freqs >= 55.0) & (freqs <= 4200.0)
    pc = np.round(12 * np.log2(freqs[valid] / 440.0)).astype(int) % 12  # 0 = A
    M[np.flatnonzero(valid), (pc + 9) % 12] = 1.0                       # shift so 0 = C
    return M


def descriptor_from_magnitude(mag: np.ndarray, sr: int = CANONICAL_SR,
                              block_frames: int = 2048) -> dict[str, float]:
    """
    Compact, explainable descriptor. Every value is a direct signal measurement
    (``detected``), except ``tempo_bpm_norm`` which is a crude autocorrelation
    estimate and should be reported as an estimate.
    Computed block-wise: only per-frame scalars are kept for the whole track.
    简洁可解释的描述子；除 tempo 为粗估外均为直接测量值。分块计算以省内存。
    """
    eps = 1e-10
    nyq = sr / 2.0
    n = mag.shape[0]
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / sr).astype(np.float32)
    f2 = freqs ** 2
    cmat = _chroma_matrix(sr)
    band_masks = (freqs < 250, (freqs >= 250) & (freqs < 2000), freqs >= 2000)

    centroid = np.empty(n, np.float32)
    bandwidth = np.empty(n, np.float32)
    rolloff = np.empty(n, np.float32)
    flatness = np.empty(n, np.float32)
    energy = np.empty(n, np.float32)
    flux = np.zeros(n, np.float32)
    chroma_f = np.empty((n, 12), np.float32)
    bands_f = np.empty((n, 3), np.float32)
    prev = None
    for s0 in range(0, n, block_frames):
        M = mag[s0:s0 + block_frames]
        P = M * M
        E = P.sum(axis=1) + eps
        sl = slice(s0, s0 + M.shape[0])
        energy[sl] = E
        c = (P @ freqs) / E
        centroid[sl] = c
        bandwidth[sl] = np.sqrt(np.maximum((P @ f2) / E - c * c, 0.0))
        cum = np.cumsum(P, axis=1)
        rolloff[sl] = freqs[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]
        del cum
        Pn = P[:, 1:] + eps
        flatness[sl] = np.exp(np.mean(np.log(Pn), axis=1)) / np.mean(Pn, axis=1)
        del Pn
        L = np.log1p(M * 10.0)
        if prev is not None:
            L2 = np.vstack([prev, L])
        else:
            L2 = L
        d = np.maximum(np.diff(L2, axis=0), 0.0).sum(axis=1)
        flux[s0 + (0 if prev is not None else 1): s0 + M.shape[0]] = d
        prev = L[-1:].copy()
        chroma_f[sl] = P @ cmat
        bands_f[sl] = np.stack([P[:, bm].sum(axis=1) for bm in band_masks], axis=1)

    rms_db = 10 * np.log10(energy / N_FFT + eps)
    active = rms_db > (rms_db.max() - 50.0)     # skip digital silence
    if active.sum() < 4:
        active = np.ones_like(active)
    fl = flux[active][1:] if active.sum() > 1 else np.zeros(1, np.float32)
    flux_n = fl / (fl.mean() + eps)
    thresh = flux_n.mean() + flux_n.std()
    onsets = np.flatnonzero((flux_n[1:-1] > flux_n[:-2]) & (flux_n[1:-1] >= flux_n[2:]) & (flux_n[1:-1] > thresh))
    seconds = max(int(active.sum()) * FRAME_SECONDS, 1e-3)

    # tempo: autocorrelation of onset envelope over 40–200 BPM (FFT-based)
    env = flux_n - flux_n.mean()
    tempo = 0.0
    if env.size > 64:
        nfft = 1 << int(np.ceil(np.log2(2 * env.size)))
        spec = np.fft.rfft(env, nfft)
        ac = np.fft.irfft(spec * np.conj(spec), nfft)[:env.size]
        lo = int(60.0 / 200.0 / FRAME_SECONDS)
        hi = min(int(60.0 / 40.0 / FRAME_SECONDS), ac.size - 1)
        if hi > lo:
            lag = lo + int(np.argmax(ac[lo:hi]))
            tempo = 60.0 / (lag * FRAME_SECONDS)

    chroma = chroma_f[active].sum(axis=0)
    chroma = chroma / (chroma.sum() + eps)
    bands = bands_f[active].sum(axis=0)
    bands = bands / (bands.sum() + eps)
    ra = rms_db[active]

    d = {
        "centroid_mean": float(centroid[active].mean() / nyq),
        "centroid_std": float(centroid[active].std() / nyq),
        "bandwidth_mean": float(bandwidth[active].mean() / nyq),
        "rolloff_mean": float(rolloff[active].mean() / nyq),
        "rolloff_std": float(rolloff[active].std() / nyq),
        "flatness_mean": float(flatness[active].mean()),
        "rms_db_mean": float(ra.mean()),
        "rms_db_std": float(ra.std()),
        "dynamic_range_db": float(np.percentile(ra, 95) - np.percentile(ra, 5)),
        "flux_mean": float(fl.mean()),
        "flux_std": float(fl.std()),
        "onset_rate": float(onsets.size / seconds),
        "tempo_bpm_norm": float(tempo / 200.0),
    }
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    d.update({f"chroma_{n_}": float(v) for n_, v in zip(names, chroma)})
    d.update({"band_low": float(bands[0]), "band_mid": float(bands[1]), "band_high": float(bands[2])})
    return d


# ------------------------------------------------------------------
# One-pass analysis / 一次 STFT 完成全部分析
# ------------------------------------------------------------------

def analyze_samples(x: np.ndarray, sr: int = CANONICAL_SR, file_sha: str | None = None) -> AnalysisPacket:
    if sr != CANONICAL_SR:
        from .audio_io import resample_linear
        x = resample_linear(x, sr, CANONICAL_SR)
    x = np.asarray(x, dtype=np.float32)
    mag = magnitude_spectrogram(x)
    return AnalysisPacket(
        pcm_sha256=pcm_sha256(x),
        file_sha256=file_sha,
        duration_s=float(x.size / CANONICAL_SR),
        fingerprint=fingerprint_from_magnitude(mag),
        descriptor=descriptor_from_magnitude(mag),
    )


def analyze_file(path, max_seconds: float | None = 900.0) -> AnalysisPacket:
    from .audio_io import file_sha256, load_audio
    x = load_audio(path, max_seconds=max_seconds)
    return analyze_samples(x, file_sha=file_sha256(path))
