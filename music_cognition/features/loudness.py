"""ITU-R BS.1770-4 / EBU R128 loudness, implemented with numpy + scipy.

Kept dependency-free (no pyloudnorm) so it runs anywhere librosa runs.
The K-weighting filter is designed for any sample rate with the same
bilinear-transform formulas as libebur128.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def _k_weighting(sr: int):
    """K-weighting biquads for any sample rate (libebur128's bilinear design).

    At 48 kHz this reproduces the coefficients tabulated in BS.1770-4.
    """
    # Stage 1: high shelf (+4 dB above ~1.7 kHz, head acoustics).
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh = 10.0 ** (G / 20.0)
    Vb = Vh ** 0.4996667741545416
    a0 = 1.0 + K / Q + K * K
    shelf_b = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
                        (Vh - Vb * K / Q + K * K) / a0])
    shelf_a = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])

    # Stage 2: RLB high pass around 38 Hz.
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    d = 1.0 + K / Q + K * K
    hp_b = np.array([1.0, -2.0, 1.0])
    hp_a = np.array([1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / Q + K * K) / d])
    return (shelf_b, shelf_a), (hp_b, hp_a)


def _sos(sr: int) -> np.ndarray:
    (b1, a1), (b2, a2) = _k_weighting(sr)
    return np.vstack([np.concatenate([b1, a1]), np.concatenate([b2, a2])])


def _block_powers(y: np.ndarray, sr: int, block_s: float, overlap: float,
                  chunk_s: float = 10.0) -> np.ndarray:
    """Channel-summed K-weighted mean square per gating block. y: (channels, n).

    Streams each channel through the filter in chunks and accumulates
    per-step sums, so peak memory is O(chunk) instead of O(file) in float64.
    """
    sos = _sos(sr)
    block = int(round(block_s * sr))
    step = max(1, int(round(block * (1.0 - overlap))))
    k = max(1, int(round(block / step)))  # steps per block
    block = k * step
    n = y.shape[-1]
    if n < block:
        return np.empty((0,))
    n_steps = n // step
    chunk = max(1, int(chunk_s * sr) // step) * step
    step_sums = np.zeros(n_steps, dtype=np.float64)
    for ch in y:
        zi = np.zeros((sos.shape[0], 2))
        pos = 0
        while pos < n_steps * step:
            end = min(pos + chunk, n_steps * step)
            w, zi = signal.sosfilt(sos, ch[pos:end].astype(np.float64), zi=zi)
            step_sums[pos // step:end // step] += (w * w).reshape(-1, step).sum(axis=1)
            pos = end
    # Channel weights G_i = 1.0 for L, R, C (surround not supported here).
    csum = np.concatenate([[0.0], np.cumsum(step_sums)])
    n_blocks = n_steps - k + 1
    starts = np.arange(n_blocks)
    return (csum[starts + k] - csum[starts]) / block


def _to_lufs(power):
    return -0.691 + 10.0 * np.log10(np.maximum(power, 1e-12))


def integrated_loudness(y: np.ndarray, sr: int) -> float | None:
    """Gated integrated loudness in LUFS. ``y`` is (channels, n) or (n,)."""
    y = np.atleast_2d(y)
    z = _block_powers(y, sr, 0.4, 0.75)
    if z.size == 0:
        return None
    l = _to_lufs(z)
    abs_gated = z[l > -70.0]
    if abs_gated.size == 0:
        return None
    rel_threshold = _to_lufs(abs_gated.mean()) - 10.0
    gated = z[(l > -70.0) & (l > rel_threshold)]
    if gated.size == 0:
        return None
    return float(_to_lufs(gated.mean()))


def loudness_range(y: np.ndarray, sr: int) -> float | None:
    """EBU Tech 3342 loudness range (LU) from 3 s short-term blocks."""
    y = np.atleast_2d(y)
    z = _block_powers(y, sr, 3.0, 2.0 / 3.0)
    if z.size < 2:
        return None
    l = _to_lufs(z)
    keep = l > -70.0
    if keep.sum() < 2:
        return None
    rel = _to_lufs(z[keep].mean()) - 20.0
    st = l[keep & (l > rel)]
    if st.size < 2:
        return None
    return float(np.percentile(st, 95) - np.percentile(st, 10))


def windowed_loudness(y: np.ndarray, sr: int, window_s: float) -> np.ndarray:
    """K-weighted loudness of consecutive, non-overlapping windows (LUFS).

    With ``window_s=0.4`` this is EBU momentary loudness without overlap.
    The last partial window is dropped.
    """
    y = np.atleast_2d(y)
    z = _block_powers(y, sr, window_s, 0.0)
    if z.size == 0:
        return np.empty((0,))
    return _to_lufs(z)
