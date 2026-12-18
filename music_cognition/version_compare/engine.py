"""
High-level entry points. 高层入口。

    compare_files(ref, cand)            -> ComparisonReport
    compare_many([a, b, c], ref_index)  -> MultiVersionReport

Inputs may be file paths, numpy arrays, or ``AudioAsset`` objects from
``music_cognition.acquisition`` (duck-typed: ``samples``+``sample_rate`` or a
local path attribute). This is CPU-bound work: run it in the analysis worker,
not in the Telegram/VPS process (see docs/music/VERSION_COMPARE.md).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .audio_io import DEFAULT_SR, file_sha256, load_audio, resample_linear
from .compare import CompareOptions, compare_tracks
from .features import FeatureParams, FeatureTrack, extract_features
from .interpret import InferenceProvider, SubjectiveJudge, apply_rules, run_judge, run_provider
from .schema import ComparisonReport, FEATURE_VERSION, RecordingInfo

_PATH_ATTRS = ("path", "local_path", "wav_path", "file_path", "normalized_path")


@dataclass
class VersionInput:
    """Normalised view of one recording."""
    info: RecordingInfo
    path: Optional[str] = None
    samples: Optional[np.ndarray] = None
    features: Optional[FeatureTrack] = None


def as_input(src: Any, sr: int = DEFAULT_SR, title: Optional[str] = None,
             performer: Optional[str] = None, max_duration_s: Optional[float] = None) -> VersionInput:
    if isinstance(src, VersionInput):
        return src
    if isinstance(src, FeatureTrack):
        rid = hashlib.sha256(src.to_bytes()).hexdigest()
        return VersionInput(RecordingInfo(rid, title, performer, None, src.duration_s, sr), features=src)
    if isinstance(src, np.ndarray):
        y = src.astype(np.float32, copy=False)
        rid = hashlib.sha256(y.tobytes()).hexdigest()
        return VersionInput(RecordingInfo(rid, title, performer, None, len(y) / sr, sr), samples=y)
    if isinstance(src, (str, Path)):
        p = str(src)
        return VersionInput(RecordingInfo(file_sha256(p), title or Path(p).stem, performer, p, 0.0, sr), path=p)
    # duck-typed AudioAsset
    samples = getattr(src, "samples", None)
    a_sr = getattr(src, "sample_rate", None) or getattr(src, "sr", None)
    meta_title = title or getattr(src, "title", None)
    rid = getattr(src, "asset_id", None) or getattr(src, "sha256", None) or getattr(src, "id", None)
    uri = getattr(src, "source", None) or getattr(src, "source_uri", None)
    if samples is not None and a_sr:
        y = np.asarray(samples, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=0 if y.shape[0] < y.shape[1] else 1)
        y = resample_linear(y, int(a_sr), sr)
        rid = str(rid or hashlib.sha256(y.tobytes()).hexdigest())
        return VersionInput(RecordingInfo(rid, meta_title, performer, uri and str(uri), len(y) / sr, sr), samples=y)
    for attr in _PATH_ATTRS:
        p = getattr(src, attr, None)
        if p:
            vi = as_input(str(p), sr, meta_title, performer, max_duration_s)
            if rid:
                vi.info.recording_id = str(rid)
            if uri:
                vi.info.source_uri = str(uri)
            return vi
    raise TypeError(f"cannot use {type(src).__name__} as audio input")


def ensure_features(vi: VersionInput, fparams: FeatureParams, store=None,
                    max_duration_s: Optional[float] = None) -> FeatureTrack:
    if vi.features is not None:
        return vi.features
    if store is not None:
        cached = store.get_features(vi.info.recording_id, FEATURE_VERSION)
        if cached is not None and abs(cached.frame_rate - fparams.frame_rate) < 1e-9:
            vi.features = cached
            vi.info.duration_s = cached.duration_s
            return cached
    y = vi.samples if vi.samples is not None else load_audio(vi.path, fparams.sr, max_duration_s)
    tr = extract_features(y, fparams)
    vi.info.duration_s = tr.duration_s
    vi.features = tr
    vi.samples = None          # free memory as soon as features exist
    if store is not None:
        store.upsert_recording(vi.info)
        store.put_features(vi.info.recording_id, tr)
    return tr


def compare_files(reference: Any, candidate: Any, *,
                  options: Optional[CompareOptions] = None,
                  feature_params: Optional[FeatureParams] = None,
                  provider: Optional[InferenceProvider] = None,
                  judge: Optional[SubjectiveJudge] = None,
                  store=None, work_id: Optional[str] = None,
                  max_duration_s: Optional[float] = 20 * 60,
                  rules: bool = True) -> ComparisonReport:
    fp = feature_params or FeatureParams()
    ref = as_input(reference, fp.sr)
    cand = as_input(candidate, fp.sr)
    rt = ensure_features(ref, fp, store, max_duration_s)
    ct = ensure_features(cand, fp, store, max_duration_s)
    report = compare_tracks(rt, ct, ref.info, cand.info, options)
    if rules:
        apply_rules(report)
    if provider is not None:
        run_provider(report, provider, ref.path, cand.path)
    if judge is not None:
        run_judge(report, judge)
    if store is not None:
        report.params["comparison_id"] = store.save_report(report, work_id)
    return report


@dataclass
class MultiVersionReport:
    reference_index: int
    reports: list[ComparisonReport] = field(default_factory=list)   # reference vs each other

    def summary_table(self) -> list[dict]:
        rows = []
        if self.reports:
            r0 = self.reports[0]
            rows.append({"recording_id": r0.reference.recording_id, "title": r0.reference.title,
                         "role": "reference", "duration_s": r0.reference.duration_s,
                         "tempo_ratio": 1.0, "transposition": 0, "level_diff_db": 0.0,
                         "dynamic_range_db": (r0.by_kind("dynamics.range").value or {}).get("ref_db"),
                         "brightness_ratio": 1.0, "structural_gaps": 0, "alignment_quality": 1.0})
        for r in self.reports:
            def val(kind, key, default=None):
                f = r.by_kind(kind)
                return (f.value or {}).get(key, default) if f else default
            rows.append({
                "recording_id": r.candidate.recording_id, "title": r.candidate.title,
                "role": "candidate", "duration_s": r.candidate.duration_s,
                "tempo_ratio": val("tempo.global_ratio", "ratio"),
                "transposition": val("pitch.transposition", "semitones"),
                "level_diff_db": val("level.median_db", "diff_db"),
                "dynamic_range_db": val("dynamics.range", "cand_db"),
                "brightness_ratio": val("timbre.centroid", "ratio"),
                "structural_gaps": sum(1 for f in r.layer("detected") if f.kind.startswith("structure.")),
                "alignment_quality": val("alignment.quality", "quality"),
            })
        return rows

    def to_dict(self) -> dict:
        return {"reference_index": self.reference_index,
                "summary": self.summary_table(),
                "comparisons": [r.to_dict() for r in self.reports]}


def compare_many(versions: Sequence[Any], reference_index: int = 0, **kwargs) -> MultiVersionReport:
    """Compare every version against one reference (features computed once each)."""
    if len(versions) < 2:
        raise ValueError("need at least two versions")
    fp = kwargs.pop("feature_params", None) or FeatureParams()
    store = kwargs.get("store")
    max_d = kwargs.get("max_duration_s", 20 * 60)
    inputs = [as_input(v, fp.sr) for v in versions]
    for vi in inputs:
        ensure_features(vi, fp, store, max_d)
    ref = inputs[reference_index]
    out = MultiVersionReport(reference_index)
    for i, vi in enumerate(inputs):
        if i == reference_index:
            continue
        out.reports.append(compare_files(ref, vi, feature_params=fp, **kwargs))
    return out
