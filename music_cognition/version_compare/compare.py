"""
Measurement layer: compare two FeatureTracks and emit *detected* findings.
测量层：比较两条特征轨迹，只产出“实测结果”。

Nothing in this file interprets. Every number has a method string so a
reader can tell exactly what was measured. Interpretation lives in
``interpret.py``; aesthetic judgement lives outside this module entirely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .align import Alignment, Gap, align, find_gaps, local_tempo_ratio
from .features import FeatureTrack
from .schema import ComparisonReport, Finding, RecordingInfo, TimeSpan

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class CompareOptions:
    segment_s: float = 15.0
    segment_bounds_s: Optional[Sequence[float]] = None   # explicit section starts in reference time
    min_gap_s: float = 3.0
    step_penalty: float = 0.15
    tempo_window_s: float = 4.0
    top_local_deviations: int = 3
    include_alignment: bool = False
    extra: dict = field(default_factory=dict)


def fmt_time(s: float) -> str:
    s = max(0.0, float(s))
    return f"{int(s // 60)}:{s % 60:04.1f}"


class _Ids:
    def __init__(self, prefix: str = "D"):
        self.prefix, self.n = prefix, 0

    def __call__(self) -> str:
        self.n += 1
        return f"{self.prefix}{self.n}"


def _profile(track: FeatureTrack) -> np.ndarray:
    act = track.active_mask()
    c = track.chroma[act] if act.any() else track.chroma
    v = np.log1p(c / (c.max() + 1e-10) * 1000.0).sum(axis=0)
    return v / (np.linalg.norm(v) + 1e-10)


def estimate_transposition(ref: FeatureTrack, cand: FeatureTrack) -> tuple[int, float, list[tuple[int, float]]]:
    """Semitones the candidate sits *above* the reference, from pitch-class profiles."""
    a, b = _profile(ref), _profile(cand)
    scores = []
    for k in range(12):
        r = np.corrcoef(a, np.roll(b, -k))[0, 1]
        scores.append((k if k <= 6 else k - 12, float(np.nan_to_num(r))))
    scores.sort(key=lambda t: -t[1])
    margin = scores[0][1] - scores[1][1]
    conf = float(np.clip(margin / 0.3, 0.0, 1.0))
    return scores[0][0], conf, scores[:3]


def _zscore(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = x[mask] if mask.any() else x
    return (x - m.mean()) / (m.std() + 1e-6)


def _span_from_ref(al: Alignment, r0: int, r1: int, fr: float) -> TimeSpan:
    sel = (al.ref_idx >= r0) & (al.ref_idx <= r1)
    if sel.any():
        c0, c1 = int(al.cand_idx[sel].min()), int(al.cand_idx[sel].max())
    else:
        c0 = c1 = 0
    return TimeSpan(r0 / fr, (r1 + 1) / fr, c0 / fr, (c1 + 1) / fr)


def compare_tracks(ref: FeatureTrack, cand: FeatureTrack,
                   ref_info: RecordingInfo, cand_info: RecordingInfo,
                   opts: Optional[CompareOptions] = None) -> ComparisonReport:
    opts = opts or CompareOptions()
    if abs(ref.frame_rate - cand.frame_rate) > 1e-6:
        raise ValueError("feature tracks must share a frame rate")
    fr = ref.frame_rate
    nid = _Ids("D")
    F: list[Finding] = []
    rep = ComparisonReport(reference=ref_info, candidate=cand_info, params={
        "segment_s": opts.segment_s, "min_gap_s": opts.min_gap_s,
        "step_penalty": opts.step_penalty, "tempo_window_s": opts.tempo_window_s,
        "frame_rate": fr,
    })

    # ---- pitch level: transposition + tuning -----------------------------
    k, k_conf, k_top = estimate_transposition(ref, cand)
    al = align(ref.chroma, cand.chroma, fr, transpose=k, step_penalty=opts.step_penalty)
    if k_conf < 0.35 and len(k_top) > 1:
        # profiles ambiguous (e.g. relative keys) -> let alignment cost decide
        alt_k = k_top[1][0]
        al2 = align(ref.chroma, cand.chroma, fr, transpose=alt_k, step_penalty=opts.step_penalty)
        if al2.step_cost.mean() < al.step_cost.mean() - 0.02:
            k, al = alt_k, al2
    tuning_diff = cand.tuning_cents - ref.tuning_cents
    pitch_offset = 100.0 * k + tuning_diff

    # ---- alignment quality --------------------------------------------------
    mean_cost = float(al.step_cost.mean())
    good_frac = float((al.step_cost < 0.25).mean())
    quality = float(np.clip(1.0 - mean_cost / 0.5, 0.0, 1.0))
    q_id = nid()
    F.append(Finding(
        q_id, "detected", "alignment.quality",
        f"和声对齐质量 {quality:.2f}（平均余弦距离 {mean_cost:.3f}，{good_frac:.0%} 的帧匹配良好）",
        value={"quality": quality, "mean_cost": mean_cost, "well_matched_fraction": good_frac},
        confidence=None, method="DTW on tuning-corrected chroma, cosine distance"))
    rep.params["alignment_quality"] = quality

    # ---- duration -----------------------------------------------------------
    d_id = nid()
    F.append(Finding(
        d_id, "detected", "duration",
        f"时长：参考 {fmt_time(ref.duration_s)}，对比 {fmt_time(cand.duration_s)}",
        value={"ref_s": ref.duration_s, "cand_s": cand.duration_s,
               "diff_s": cand.duration_s - ref.duration_s,
               "ratio": cand.duration_s / max(ref.duration_s, 1e-6)},
        unit="s", method="decoded sample count"))

    # ---- structure: gaps ----------------------------------------------------
    gaps = find_gaps(al, opts.min_gap_s)
    gap_ids = []
    for g in gaps:
        gid = nid()
        gap_ids.append(gid)
        span = TimeSpan(g.ref_start / fr, g.ref_end / fr, g.cand_start / fr, g.cand_end / fr)
        if g.side == "ref_only":
            label = (f"参考版本 {fmt_time(span.ref_start_s)}–{fmt_time(span.ref_end_s)} 的内容"
                     f"在对比版本中没有对应段落（对比版本约 {fmt_time(span.cand_start_s)} 处）")
            length = ((g.ref_end - g.ref_start) - (g.cand_end - g.cand_start)) / fr
        else:
            label = (f"对比版本 {fmt_time(span.cand_start_s)}–{fmt_time(span.cand_end_s)} 的内容"
                     f"在参考版本中没有对应段落（参考版本约 {fmt_time(span.ref_start_s)} 处）")
            length = ((g.cand_end - g.cand_start) - (g.ref_end - g.ref_start)) / fr
        F.append(Finding(
            gid, "detected", f"structure.{g.side}", label,
            value={"length_s": length, "mean_cost": g.mean_cost}, unit="s", span=span,
            confidence=float(np.clip(length / (3 * opts.min_gap_s), 0.3, 1.0)) * quality,
            method="long vertical/horizontal run on the DTW path"))

    # ---- tempo ----------------------------------------------------------------
    slope = local_tempo_ratio(al, ref.n_frames, opts.tempo_window_s, exclude=gaps)
    act = ref.active_mask()
    valid = np.isfinite(slope) & (slope > 0.2) & (slope < 5.0) & act
    if valid.sum() < 5:
        valid = np.isfinite(slope) & (slope > 0.2) & (slope < 5.0)
    if valid.any():
        log_r = -np.log2(slope[valid])           # >0: candidate faster
        g_ratio = float(2 ** np.median(log_r))
        agree = float(np.mean(np.sign(log_r) == np.sign(np.log2(g_ratio)))) if abs(np.log2(g_ratio)) > 0.01 else 1.0
        spread = float(np.subtract(*np.percentile(log_r, [90, 10])))
    else:
        g_ratio, agree, spread = 1.0, 0.0, 0.0
    t_id = nid()
    F.append(Finding(
        t_id, "detected", "tempo.global_ratio",
        f"对比版本整体速度是参考版本的 {g_ratio:.2f} 倍（{(g_ratio - 1) * 100:+.1f}%）",
        value={"ratio": g_ratio, "direction_agreement": agree, "log2_p90_p10_spread": spread},
        confidence=float(np.clip(agree * quality, 0, 1)),
        method="median of inverse local slope of the alignment path, gaps excluded"))

    b_id = nid()
    F.append(Finding(
        b_id, "detected", "tempo.bpm_estimates",
        f"节拍速度估计：参考 ≈{ref.tempo_bpm:.0f} BPM，对比 ≈{cand.tempo_bpm:.0f} BPM（可能存在倍/半速误判）",
        value={"ref_bpm": ref.tempo_bpm, "cand_bpm": cand.tempo_bpm,
               "ref_conf": ref.tempo_confidence, "cand_conf": cand.tempo_confidence},
        unit="BPM", confidence=float(min(ref.tempo_confidence, cand.tempo_confidence)),
        method="onset-envelope autocorrelation with log-normal prior"))

    v_id = nid()
    F.append(Finding(
        v_id, "detected", "tempo.relative_flexibility",
        f"两版本之间局部速度比的波动幅度（10–90 分位）约 {(2 ** max(spread, 0.0) - 1) * 100:.0f}%",
        value={"log2_spread": spread}, method="spread of log2 local tempo ratio"))

    # top local deviations from global ratio
    local_ids = []
    if valid.any():
        dev = np.full(ref.n_frames, np.nan)
        dev[valid] = -np.log2(slope[valid]) - np.log2(g_ratio)
        win = max(1, int(round(opts.tempo_window_s * fr)))
        taken = np.zeros(ref.n_frames, bool)
        order = np.argsort(-np.nan_to_num(np.abs(dev), nan=-1))
        for i in order:
            if len(local_ids) >= opts.top_local_deviations or not np.isfinite(dev[i]):
                break
            if abs(dev[i]) < np.log2(1.08) or taken[i]:
                continue
            r0, r1 = max(0, i - win // 2), min(ref.n_frames - 1, i + win // 2)
            taken[max(0, r0 - win): r1 + win] = True
            loc_ratio = float(2 ** (dev[i] + np.log2(g_ratio)))
            lid = nid()
            local_ids.append(lid)
            span = _span_from_ref(al, r0, r1, fr)
            word = "更快" if dev[i] > 0 else "更慢"
            F.append(Finding(
                lid, "detected", "tempo.local_deviation",
                f"参考 {fmt_time(span.ref_start_s)}–{fmt_time(span.ref_end_s)}："
                f"对比版本相对其整体速度明显{word}（局部速度比 {loc_ratio:.2f}）",
                value={"local_ratio": loc_ratio, "deviation_from_global": float(2 ** dev[i])},
                span=span, confidence=quality, method="local alignment slope vs global ratio"))

    # ---- pitch findings ----------------------------------------------------
    tu_id = nid()
    F.append(Finding(
        tu_id, "detected", "pitch.tuning",
        f"调音基准：参考 A4≈{440 * 2 ** (ref.tuning_cents / 1200):.1f} Hz，"
        f"对比 A4≈{440 * 2 ** (cand.tuning_cents / 1200):.1f} Hz（相差 {tuning_diff:+.0f} 音分，按半音取模）",
        value={"ref_cents": ref.tuning_cents, "cand_cents": cand.tuning_cents,
               "diff_cents": tuning_diff, "ref_strength": ref.tuning_strength,
               "cand_strength": cand.tuning_strength},
        unit="cents", confidence=float(min(ref.tuning_strength, cand.tuning_strength)),
        method="magnitude-weighted circular mean of spectral peak deviations from 12-TET/A440"))
    tr_id = nid()
    F.append(Finding(
        tr_id, "detected", "pitch.transposition",
        f"音高类分布最佳匹配：对比版本相对参考 {k:+d} 个半音，总体音高偏移约 {pitch_offset:+.0f} 音分",
        value={"semitones": k, "total_offset_cents": pitch_offset,
               "candidates": [{"semitones": s, "corr": r} for s, r in k_top]},
        unit="semitones", confidence=k_conf,
        method="pitch-class profile correlation over 12 rotations, alignment cost as tie-break"))

    # ---- level / dynamics -------------------------------------------------------
    r_act, c_act = ref.active_mask(), cand.active_mask()
    ref_med = float(np.median(ref.rms_db[r_act])) if r_act.any() else float(np.median(ref.rms_db))
    cand_med = float(np.median(cand.rms_db[c_act])) if c_act.any() else float(np.median(cand.rms_db))
    lv_id = nid()
    F.append(Finding(
        lv_id, "detected", "level.median_db",
        f"整体电平：对比版本比参考 {cand_med - ref_med:+.1f} dB（录音/母带电平，不等同于演奏力度）",
        value={"ref_db": ref_med, "cand_db": cand_med, "diff_db": cand_med - ref_med},
        unit="dBFS", method="median frame RMS over non-silent frames"))

    def dyn_range(t: FeatureTrack, m: np.ndarray) -> float:
        x = t.rms_db[m] if m.any() else t.rms_db
        return float(np.percentile(x, 95) - np.percentile(x, 10))

    ref_dr, cand_dr = dyn_range(ref, r_act), dyn_range(cand, c_act)
    dr_id = nid()
    F.append(Finding(
        dr_id, "detected", "dynamics.range",
        f"动态范围（95–10 分位）：参考 {ref_dr:.1f} dB，对比 {cand_dr:.1f} dB",
        value={"ref_db": ref_dr, "cand_db": cand_dr, "diff_db": cand_dr - ref_dr},
        unit="dB", method="percentile spread of frame RMS"))

    gap_mask_path = np.ones(len(al.ref_idx), bool)
    for g in gaps:
        if g.side == "ref_only":
            gap_mask_path &= ~((al.ref_idx >= g.ref_start) & (al.ref_idx <= g.ref_end))
        else:
            gap_mask_path &= ~((al.cand_idx >= g.cand_start) & (al.cand_idx <= g.cand_end))
    zr = _zscore(ref.rms_db, r_act)
    zc = _zscore(cand.rms_db, c_act)
    pr, pc = al.ref_idx[gap_mask_path], al.cand_idx[gap_mask_path]
    if len(pr) > 3 and zr[pr].std() > 1e-6 and zc[pc].std() > 1e-6:
        dyn_corr = float(np.corrcoef(zr[pr], zc[pc])[0, 1])
    else:
        dyn_corr = float("nan")
    dc_id = nid()
    F.append(Finding(
        dc_id, "detected", "dynamics.contour_correlation",
        f"对齐后力度起伏曲线的相关系数：{dyn_corr:.2f}（1 = 起伏走向完全一致）",
        value={"pearson_r": dyn_corr}, confidence=quality,
        method="Pearson r of per-recording z-scored RMS along the alignment path"))

    # ---- timbre ----------------------------------------------------------------
    ref_cent = float(np.nanmedian(ref.centroid_hz[r_act])) if r_act.any() else float(np.nanmedian(ref.centroid_hz))
    cand_cent = float(np.nanmedian(cand.centroid_hz[c_act])) if c_act.any() else float(np.nanmedian(cand.centroid_hz))
    ce_id = nid()
    F.append(Finding(
        ce_id, "detected", "timbre.centroid",
        f"频谱质心（亮度指标）：参考 {ref_cent:.0f} Hz，对比 {cand_cent:.0f} Hz",
        value={"ref_hz": ref_cent, "cand_hz": cand_cent, "ratio": cand_cent / max(ref_cent, 1e-6)},
        unit="Hz", method="median magnitude-weighted spectral centroid, non-silent frames"))

    # ---- articulation / note density ---------------------------------------------
    ref_den = len(ref.onset_times) / max(ref.duration_s, 1e-6)
    cand_den = len(cand.onset_times) / max(cand.duration_s, 1e-6)
    # a pure tempo change scales onset density by the tempo ratio; normalise that out
    norm_ratio = (cand_den / max(ref_den, 1e-6)) / max(g_ratio, 1e-6)
    on_id = nid()
    F.append(Finding(
        on_id, "detected", "articulation.onset_density",
        f"起音密度：参考 {ref_den:.2f}/秒，对比 {cand_den:.2f}/秒（扣除速度差后比值 {norm_ratio:.2f}）",
        value={"ref_per_s": ref_den, "cand_per_s": cand_den, "tempo_normalised_ratio": norm_ratio},
        unit="onsets/s", method="spectral-flux peak picking, adaptive threshold"))

    rep.findings = F

    # ---- per-segment table ---------------------------------------------------------
    if opts.segment_bounds_s:
        starts = [int(round(s * fr)) for s in opts.segment_bounds_s if 0 <= s < ref.duration_s]
    else:
        step = max(1, int(round(opts.segment_s * fr)))
        starts = list(range(0, ref.n_frames, step))
    if not starts or starts[0] != 0:
        starts = [0] + starts
    bounds = starts + [ref.n_frames]
    seg_rows = []
    for si in range(len(bounds) - 1):
        r0, r1 = bounds[si], bounds[si + 1] - 1
        if r1 < r0:
            continue
        span = _span_from_ref(al, r0, r1, fr)
        sel = (al.ref_idx >= r0) & (al.ref_idx <= r1)
        sv = slope[r0:r1 + 1]
        sv = sv[np.isfinite(sv) & (sv > 0.2) & (sv < 5.0)]
        row = {
            "index": si,
            "ref_start_s": span.ref_start_s, "ref_end_s": span.ref_end_s,
            "cand_start_s": span.cand_start_s, "cand_end_s": span.cand_end_s,
            "tempo_ratio": float(1.0 / np.median(sv)) if sv.size else None,
            "loudness_z_diff": float((zc[al.cand_idx[sel]] - zr[al.ref_idx[sel]]).mean()) if sel.any() else None,
            "brightness_ratio": None,
            "match_cost": float(al.step_cost[sel].mean()) if sel.any() else None,
            "contains_gap": any(
                (g.ref_start <= r1 and g.ref_end >= r0) for g in gaps),
        }
        rc = ref.centroid_hz[r0:r1 + 1]
        cc = cand.centroid_hz[al.cand_idx[sel]] if sel.any() else np.array([])
        if np.isfinite(rc).any() and cc.size and np.isfinite(cc).any():
            row["brightness_ratio"] = float(np.nanmedian(cc) / max(np.nanmedian(rc), 1e-6))
        seg_rows.append(row)
    rep.segments = seg_rows
    if opts.include_alignment:
        rep.alignment = al.to_dict()
    # keep machine handles for interpret.py
    rep.params["_ids"] = {
        "quality": q_id, "duration": d_id, "gaps": gap_ids, "tempo": t_id, "bpm": b_id,
        "flex": v_id, "local": local_ids, "tuning": tu_id, "transposition": tr_id,
        "level": lv_id, "range": dr_id, "dyn_corr": dc_id, "centroid": ce_id, "onsets": on_id,
    }
    return rep
