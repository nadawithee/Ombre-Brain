"""Turn a FeatureReport into an Ombre Brain ``AnalysisIngest`` v1.0 payload.

Contract: ``music_cognition.brain_mcp.schema.AnalysisIngest`` (docs/music/BRAIN_MCP.md
section 8). This module builds a plain dict so it has no pydantic dependency
and can run on the compute worker; the Brain validates it on receipt.

- ``producer.kind = "extractor"``  -> every claim is ``kind = "detected"``.
- attribute names: ``tempo_bpm``, ``key``, ``loudness_lufs``, ``dynamic_range_db``
  (+ a few more, see ``_CLAIMS``).
- ``track.identifiers`` always gets ``sha256`` of the analysed file; pass
  ``netease`` / ``chromaprint`` / ``isrc`` through ``track``.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Optional

from .schema import ENGINE_VERSION, FeatureReport

# (report global name, brain attribute, Chinese statement template)
_CLAIMS = [
    ("tempo", "tempo_bpm", "速度约 {v} BPM"),
    ("key", "key", "调性检测为 {v}"),
    ("integrated_loudness", "loudness_lufs", "整体响度 {v} LUFS"),
    ("dynamic_range", "dynamic_range_db", "帧级动态范围 {v} dB"),
    ("loudness_range", "loudness_range_lu", "响度范围 (LRA) {v} LU"),
    ("onset_rate", "onset_rate", "起音密度 {v} 次/秒"),
    ("harmonic_ratio", "harmonic_ratio", "谐波能量占比 {v}"),
    ("tuning_offset", "tuning_offset_cents", "相对 A440 的调音偏移 {v} 音分"),
    ("danceability", "danceability", "节奏规律性 (Essentia DFA) {v}"),
]

# Compact features: scalars and short vectors only (no per-frame data).
_FEATURE_KEYS = [
    "tempo", "key", "integrated_loudness", "loudness_range", "peak_dbfs", "dynamic_range",
    "crest_factor", "spectral_centroid_mean", "spectral_bandwidth_mean", "spectral_rolloff_mean",
    "spectral_flatness_mean", "zero_crossing_rate_mean", "onset_rate", "beat_regularity",
    "tempo_variation", "harmonic_ratio", "tuning_offset", "danceability",
    "mfcc_mean", "chroma_mean",
]


def _evidence_for(name: str, report: FeatureReport) -> list:
    src = report.source
    start = float(src.get("offset_s") or 0.0)
    end = start + float(src.get("analyzed_duration_s") or 0.0)
    m = report.global_features[name]
    ev = {"start_sec": round(start, 3), "end_sec": round(end, 3), "feature": name,
          "note": m.method[:500]}
    if name == "tempo" and report.beats:
        ev.update(start_sec=report.beats[0], end_sec=report.beats[-1],
                  value=len(report.beats), note=f"{len(report.beats)} beats; {m.method}"[:500])
    out = [ev]
    cc = report.cross_checks.get(name)
    if cc:
        out.append({"feature": f"{name}_cross_check", "value": cc,
                    "note": f"librosa vs essentia: {cc.get('agreement')}"})
    return out


def to_ingest_payload(report: FeatureReport, track: Optional[dict] = None,
                      analysis_id: Optional[str] = None) -> dict:
    """Build the ingest dict. ``track`` follows ``TrackRef`` (title, artist,
    identifiers, version_label, work_key, ...)."""
    track = dict(track or {})
    ids = {k.lower(): str(v) for k, v in (track.get("identifiers") or {}).items() if v}
    ids.setdefault("sha256", report.source["sha256"])
    track["identifiers"] = ids
    if report.source.get("file_duration_s") and "duration_sec" not in track:
        track["duration_sec"] = report.source["file_duration_s"]

    g = report.global_features
    claims = []
    for name, attr, tmpl in _CLAIMS:
        m = g.get(name)
        if m is None or m.value is None:
            continue
        c = {"kind": "detected", "statement": tmpl.format(v=m.value), "attribute": attr,
             "value": m.value, "evidence": _evidence_for(name, report)}
        if m.confidence is not None:
            c["confidence"] = float(min(max(m.confidence, 0.0), 1.0))
        claims.append(c)

    for e in report.events:
        if e.type == "silence":
            claims.append({"kind": "detected", "attribute": "silence",
                           "statement": f"{e.start:.1f}s–{e.end:.1f}s 近乎无声",
                           "value": round(e.end - e.start, 3),
                           "evidence": [{"start_sec": e.start, "end_sec": e.end,
                                         "feature": "rms", "note": e.detail}]})
    if len(report.sections) > 1:
        claims.append({"kind": "detected", "attribute": "section_layout",
                       "statement": "段落结构（按音色/和声相似度聚类）: " +
                                    "".join(s.label for s in report.sections),
                       "value": [s.to_dict() for s in report.sections],
                       "evidence": [{"start_sec": s.start, "end_sec": s.end,
                                     "feature": "section", "value": s.label}
                                    for s in report.sections[:50]]})
    claims = claims[:500]

    features = {"schema": "ombre.music.features/v1", "engine_version": ENGINE_VERSION,
                "extractors": report.extractors}
    for k in _FEATURE_KEYS:
        m = g.get(k)
        if m is not None and m.value is not None:
            features[k] = m.value
    if report.cross_checks:
        features["cross_checks"] = report.cross_checks
    if report.notes and report.notes.get("analysis"):
        a = report.notes["analysis"]
        features["notes_summary"] = {k: a.get(k) for k in
                                     ("total_notes", "notes_per_second", "pitch_range",
                                      "pitch_class_histogram", "velocity")}

    payload = {
        "schema_version": "1.0",
        "track": track,
        "producer": {"kind": "extractor", "name": "music_cognition.features",
                     "version": ENGINE_VERSION},
        "features": features,
        "claims": claims,
    }
    start = float(report.source.get("offset_s") or 0.0)
    if start or report.source.get("truncated") or (report.params or {}).get("duration_s"):
        payload["segment"] = {"start_sec": round(start, 3),
                              "end_sec": round(start + report.source["analyzed_duration_s"], 3)}
    payload["analysis_id"] = analysis_id or (
        f"features:{report.source['sha256'][:16]}:{start:g}:{ENGINE_VERSION}")
    return payload


def post_ingest(payload: dict, base_url: str, token: str, timeout_s: float = 30) -> dict:
    """POST to the Brain's ``/api/music/ingest`` (your own server; no third party)."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/music/ingest",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")
