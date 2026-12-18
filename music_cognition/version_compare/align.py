"""
Chroma alignment between two performances (dynamic time warping).
两个演奏版本之间的和声对齐（动态时间规整 DTW）。

Steps allowed: diagonal (1,1), vertical (1,0) and horizontal (0,1), so the
path can absorb *structural* differences (a skipped repeat, an added cadenza)
as long vertical / horizontal runs, while tempo differences show up as the
path's slope. Non-diagonal steps pay ``step_penalty`` so that a coherent
diagonal is preferred whenever the music actually matches.

The row recurrence with horizontal steps is solved in closed form with a
running minimum, so each row is one vectorised numpy pass:

    D[i, j] = C[j] + min_{k<=j} (T[k] - C[k])
    T[k]    = c[i,k] + min(D[i-1,k-1], D[i-1,k] + p)
    C[j]    = cumulative sum of (c[i,:] + p)

Memory: cost rows are computed lazily; the only N*M array is a uint8 step matrix.
At 10 fps two 10-minute recordings need ~36 MB. ``max_cells`` guards this; above
it the caller should lower the frame rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIAG, UP, LEFT = 0, 1, 2   # UP: ref advances, cand holds; LEFT: cand advances, ref holds


@dataclass
class Alignment:
    ref_idx: np.ndarray        # path, reference frame indices (monotone)
    cand_idx: np.ndarray       # path, candidate frame indices (monotone)
    step_cost: np.ndarray      # local cost along the path
    frame_rate: float
    total_cost: float

    def ref_to_cand(self, n_ref: int) -> np.ndarray:
        """For each reference frame, mean matched candidate frame (float)."""
        s = np.bincount(self.ref_idx, weights=self.cand_idx, minlength=n_ref)
        c = np.bincount(self.ref_idx, minlength=n_ref)
        return s / np.maximum(c, 1)

    def to_dict(self, max_points: int = 2000) -> dict:
        step = max(1, len(self.ref_idx) // max_points)
        return {
            "frame_rate": self.frame_rate,
            "ref_frames": self.ref_idx[::step].tolist(),
            "cand_frames": self.cand_idx[::step].tolist(),
            "total_cost": self.total_cost,
        }


def normalize_chroma(chroma: np.ndarray, smooth: int = 4) -> np.ndarray:
    """Log-compress, temporally smooth (CENS-like) and L2-normalise chroma."""
    x = np.log1p(chroma.astype(np.float64) / (chroma.max() + 1e-10) * 1000.0)
    if smooth > 1 and len(x) > smooth:
        k = np.hanning(smooth + 2)[1:-1]
        k /= k.sum()
        x = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, x)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    flat = np.full_like(x, 1.0 / np.sqrt(12.0))
    return np.where(n > 1e-8, x / np.maximum(n, 1e-8), flat).astype(np.float32)


def cosine_cost(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - a @ b.T, 0.0, 2.0).astype(np.float32)


def dtw(cost, step_penalty: float = 0.15, offdiag_weight: float = 0.25,
        band: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Accumulated-cost DTW. Diagonal steps pay the local cost ``c``; vertical and
    horizontal steps pay ``offdiag_weight * c + step_penalty``. A small
    ``offdiag_weight`` makes a clean skip of unmatched material cheaper than
    smearing it across neighbouring sections (gap-penalty behaviour)."""
    if isinstance(cost, tuple):            # (a, b) features: compute rows lazily
        fa, fb = cost
        n, m = len(fa), len(fb)
        row_cost = lambda i: np.clip(1.0 - fb @ fa[i], 0.0, 2.0).astype(np.float32)
    else:
        n, m = cost.shape
        row_cost = lambda i: cost[i].astype(np.float32, copy=True)
    inf = np.float32(np.inf)
    steps = np.zeros((n, m), np.uint8)
    prev = np.full(m, inf, np.float32)
    p = np.float32(step_penalty)
    w_off = np.float32(offdiag_weight)

    if band is not None:
        # Sakoe-Chiba style band around the straight diagonal, in fraction of length
        w = int(max(band * max(n, m), abs(n - m) + 1))
        centre = (np.arange(n) * (m - 1) / max(n - 1, 1)).astype(np.int64)
    for i in range(n):
        c = row_cost(i)
        if band is not None:
            lo, hi = max(0, centre[i] - w), min(m, centre[i] + w + 1)
            mask = np.ones(m, bool)
            mask[lo:hi] = False
            c[mask] = inf
        if i == 0:
            diag = np.full(m, inf, np.float32)
            diag[0] = 0.0
            up = np.full(m, inf, np.float32)
        else:
            diag = np.concatenate(([inf], prev[:-1]))
            up = prev + p
        t_diag = c + diag
        t_up = w_off * c + up
        t = np.minimum(t_diag, t_up)
        t_choice = np.where(t_diag <= t_up, DIAG, UP).astype(np.uint8)
        cc = np.cumsum(np.where(np.isfinite(c), w_off * c + p, 1e9).astype(np.float64))
        # D[j] = cc[j] + min_{k<=j}(t[k] - cc[k]) ; horizontal moves pay w*c+p each
        run = np.minimum.accumulate(t.astype(np.float64) - cc)
        row = (cc + run).astype(np.float32)
        row = np.where(np.isfinite(c), row, inf)
        left = row < t - 1e-6
        steps[i] = np.where(left, LEFT, t_choice)
        prev = row
    total = float(prev[-1])

    # backtrack
    i, j = n - 1, m - 1
    ri, cj = [i], [j]
    while i > 0 or j > 0:
        s = steps[i, j]
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        elif s == DIAG:
            i -= 1
            j -= 1
        elif s == UP:
            i -= 1
        else:
            j -= 1
        ri.append(i)
        cj.append(j)
    return np.asarray(ri[::-1]), np.asarray(cj[::-1]), total


def align(ref_chroma: np.ndarray, cand_chroma: np.ndarray, frame_rate: float,
          transpose: int = 0, step_penalty: float = 0.15,
          max_cells: int = 80_000_000) -> Alignment:
    """Align candidate to reference. ``transpose`` = semitones the candidate is
    shifted *up* relative to the reference; it is undone before matching."""
    n, m = len(ref_chroma), len(cand_chroma)
    if n * m > max_cells:
        raise MemoryError(
            f"alignment matrix {n}x{m} exceeds max_cells={max_cells}; lower frame_rate")
    a = normalize_chroma(ref_chroma)
    b = normalize_chroma(np.roll(cand_chroma, -transpose, axis=1))
    # cost rows are computed on the fly: memory is the uint8 step matrix only
    ri, cj, total = dtw((a, b), step_penalty=step_penalty)
    path_cost = np.clip(1.0 - np.einsum("ij,ij->i", a[ri], b[cj]), 0.0, 2.0).astype(np.float32)
    return Alignment(ri, cj, path_cost, frame_rate, total)


@dataclass
class Gap:
    """Material present in one version but matched to a single frame of the other."""
    side: str                  # "ref_only" (cand skips it) or "cand_only" (cand adds it)
    ref_start: int
    ref_end: int
    cand_start: int
    cand_end: int
    mean_cost: float


def find_gaps(al: Alignment, min_len_s: float = 3.0, density: float = 0.75) -> list[Gap]:
    """Detect stretches where one side advances while the other (nearly) holds.

    A stretch qualifies when, over a 1-second moving window, at least
    ``density`` of the path steps are vertical (or horizontal), and the net
    excess advance on that side is at least ``min_len_s`` seconds. Allowing a
    few diagonal steps inside catches skips the path did not take perfectly
    cleanly (shared chords at the section boundary).
    """
    fr = al.frame_rate
    min_len = max(2, int(round(min_len_s * fr)))
    dr = np.diff(al.ref_idx)
    dc = np.diff(al.cand_idx)
    if dr.size == 0:
        return []
    win = max(1, int(round(fr)))
    kernel = np.ones(win) / win
    gaps: list[Gap] = []

    for side, step_mask in (("ref_only", (dr == 1) & (dc == 0)),
                            ("cand_only", (dc == 1) & (dr == 0))):
        dens = np.convolve(step_mask.astype(np.float64), kernel, mode="same")
        hot = (dens >= density) | step_mask & (np.convolve(step_mask, np.ones(3), "same") >= 3)
        hot = hot & (dens >= 0.5)
        idx = np.flatnonzero(np.diff(np.concatenate(([0], hot.astype(np.int8), [0]))))
        for s0, e0 in zip(idx[::2], idx[1::2]):
            # trim to first/last true off-diagonal step on this side
            inside = np.flatnonzero(step_mask[s0:e0])
            if inside.size == 0:
                continue
            s, e = s0 + inside[0], s0 + inside[-1] + 1
            r_adv = int(al.ref_idx[e] - al.ref_idx[s])
            c_adv = int(al.cand_idx[e] - al.cand_idx[s])
            excess = r_adv - c_adv if side == "ref_only" else c_adv - r_adv
            if excess >= min_len:
                gaps.append(Gap(side, int(al.ref_idx[s]), int(al.ref_idx[e]),
                                int(al.cand_idx[s]), int(al.cand_idx[e]),
                                float(al.step_cost[s:e + 1].mean())))
    return sorted(gaps, key=lambda g: (g.ref_start, g.cand_start))


def local_tempo_ratio(al: Alignment, n_ref: int, window_s: float = 4.0,
                      exclude: list[Gap] | None = None) -> np.ndarray:
    """Candidate-time per reference-time slope (d t_cand / d t_ref) per reference frame.

    slope > 1 means the candidate takes longer, i.e. plays *slower* there.
    Frames inside gaps are NaN.
    """
    mapped = al.ref_to_cand(n_ref)
    half = max(2, int(round(window_s * al.frame_rate / 2)))
    t = np.arange(n_ref, dtype=np.float64)
    slope = np.full(n_ref, np.nan)
    bad = np.zeros(n_ref, bool)
    edge = np.zeros(n_ref, bool)      # frames whose regression window would straddle a gap
    for g in exclude or []:
        bad[max(0, g.ref_start - 1): g.ref_end + 2] = True
        edge[max(0, g.ref_start - half): g.ref_end + half + 1] = True
    for i in range(n_ref):
        lo, hi = max(0, i - half), min(n_ref, i + half + 1)
        sel = ~bad[lo:hi]
        if bad[i] or edge[i] or sel.sum() < 3:
            continue
        x, y = t[lo:hi][sel], mapped[lo:hi][sel]
        xm = x - x.mean()
        den = (xm ** 2).sum()
        if den > 0:
            slope[i] = float((xm * (y - y.mean())).sum() / den)
    return slope
