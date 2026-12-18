"""
Adapter: ComparisonReport -> Ombre Brain ``AnalysisIngest`` v1.0 payloads.
适配器：把版本比较报告转换为 Ombre Brain 的 AnalysisIngest v1.0 载荷。

Contract (music_cognition.brain_mcp.schema, docs/music/BRAIN_MCP.md §8):
  * producer.kind "extractor" may only send ``detected`` claims (+ features)
  * producer.kind "model"     may only send ``inferred`` claims
  * producer.kind "aesthetic" may only send ``aesthetic`` claims
  * versions of one work share ``track.work_key`` and differ in ``version_label``

A comparison is a statement about a *pair*. Claims are attached to the
candidate track; each claim's ``value`` carries ``compared_to`` (the reference
track's identifiers), and evidence timestamps are in candidate time with the
matching reference range in the note.

Rule-based inferences are sent with producer.kind = "model" (they are
interpretations, not measurements) and name "version_compare-rules".
Plain dicts are returned so this module has no import dependency on
brain_mcp; validate with ``AnalysisIngest.model_validate`` when available.
"""

from __future__ import annotations

import re
from typing import Optional

from .compare import fmt_time
from .schema import ENGINE_VERSION, ComparisonReport, Finding, RecordingInfo
from .interpret import RULES_SOURCE

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def track_ref(info: RecordingInfo, *, work_key: str = "", version_label: str = "",
              identifiers: Optional[dict] = None, artist: str = "") -> dict:
    ids = dict(identifiers or {})
    if _HEX64.match(info.recording_id or "") and "sha256" not in ids:
        ids["sha256"] = info.recording_id
    ref = {
        "title": info.title or "",
        "artist": artist or info.performer or "",
        "duration_sec": round(float(info.duration_s), 3) if info.duration_s else None,
        "version_label": version_label or (info.performer or ""),
        "work_key": work_key,
        "identifiers": ids,
    }
    if not ref["title"] and not ids:
        ref["identifiers"] = {"version_compare": info.recording_id}
    return ref


def _evidence(f: Finding) -> list[dict]:
    s = f.span
    if s.is_empty():
        return []
    note = None
    if s.ref_start_s is not None:
        note = f"参考版本 {fmt_time(s.ref_start_s)}–{fmt_time(s.ref_end_s or s.ref_start_s)}"
    ev = {"feature": f.kind, "note": note}
    if s.cand_start_s is not None:
        ev["start_sec"] = max(0.0, round(float(s.cand_start_s), 2))
        if s.cand_end_s is not None:
            ev["end_sec"] = max(ev["start_sec"], round(float(s.cand_end_s), 2))
    return [ev]


def _verification(f: Finding) -> str:
    if "contradicts_measurement" in f.flags or "timestamp_out_of_range" in f.flags:
        return "contradicted"
    if any(fl.startswith("unverifiable") for fl in f.flags):
        return "unverifiable"
    if f.layer == "inferred" and f.evidence and not f.flags:
        return "consistent"
    return "unverified"


def _claim(f: Finding, kind: str, compared_to: dict) -> dict:
    c = {
        "kind": kind,
        "statement": f.label[:2000] or f.kind,
        "attribute": f"version_diff.{f.kind}"[:80],
        "value": {"compared_to": compared_to, "finding_id": f.id, "data": f.value,
                  "unit": f.unit, "based_on": f.evidence, "alternatives": f.alternatives},
        "confidence": f.confidence,
        "evidence": _evidence(f),
    }
    if kind != "aesthetic":
        c["verification"] = _verification(f) if kind == "inferred" else "unverified"
    else:
        c["stance"] = "unknown"
    return c


def _split_source(source: str) -> tuple[str, str]:
    name, _, version = source.partition("/")
    for prefix in ("model:", "judge:"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name or source, version


def to_brain_ingest(report: ComparisonReport, *, work_key: str,
                    ref_label: str = "", cand_label: str = "",
                    ref_identifiers: Optional[dict] = None,
                    cand_identifiers: Optional[dict] = None) -> list[dict]:
    """Return one AnalysisIngest dict per producer (detected / each inference source / each judge)."""
    ref_t = track_ref(report.reference, work_key=work_key, version_label=ref_label,
                      identifiers=ref_identifiers)
    cand_t = track_ref(report.candidate, work_key=work_key, version_label=cand_label,
                       identifiers=cand_identifiers)
    compared_to = {"identifiers": ref_t["identifiers"], "version_label": ref_t["version_label"],
                   "title": ref_t["title"]}
    pair = f"{report.reference.recording_id[:12]}:{report.candidate.recording_id[:12]}"
    out: list[dict] = []

    det = report.layer("detected")
    if det:
        eng_name, eng_ver = ENGINE_VERSION.split("/")
        def val(kind, key):
            f = report.by_kind(kind)
            return (f.value or {}).get(key) if f else None
        features = {
            "version_compare": {
                "reference_identifiers": ref_t["identifiers"],
                "tempo_ratio": val("tempo.global_ratio", "ratio"),
                "transposition_semitones": val("pitch.transposition", "semitones"),
                "pitch_offset_cents": val("pitch.transposition", "total_offset_cents"),
                "level_diff_db": val("level.median_db", "diff_db"),
                "dynamic_range_db": val("dynamics.range", "cand_db"),
                "alignment_quality": val("alignment.quality", "quality"),
                "segments": report.segments,
            },
            "tempo_bpm": val("tempo.bpm_estimates", "cand_bpm"),
            "dynamic_range_db": val("dynamics.range", "cand_db"),
        }
        out.append({
            "schema_version": "1.0",
            "analysis_id": f"vc:{pair}:detected:{report.feature_version}",
            "track": cand_t,
            "producer": {"kind": "extractor", "name": eng_name, "version": eng_ver},
            "features": features,
            "claims": [_claim(f, "detected", compared_to) for f in det],
        })

    by_source: dict[str, list[Finding]] = {}
    for f in report.layer("inferred"):
        by_source.setdefault(f.source, []).append(f)
    for source, items in by_source.items():
        if source == RULES_SOURCE:
            name, version = "version_compare-rules", RULES_SOURCE.split("/")[1]
        else:
            name, version = _split_source(source)
        out.append({
            "schema_version": "1.0",
            "analysis_id": f"vc:{pair}:inferred:{source}"[:120],
            "track": cand_t,
            "producer": {"kind": "model", "name": name[:120], "version": version[:60]},
            "claims": [_claim(f, "inferred", compared_to) for f in items],
        })

    by_judge: dict[str, list[Finding]] = {}
    for f in report.layer("subjective"):
        by_judge.setdefault(f.source, []).append(f)
    for source, items in by_judge.items():
        name, version = _split_source(source)
        out.append({
            "schema_version": "1.0",
            "analysis_id": f"vc:{pair}:aesthetic:{source}"[:120],
            "track": cand_t,
            "producer": {"kind": "aesthetic", "name": name[:120], "version": version[:60]},
            "claims": [_claim(f, "aesthetic", compared_to) for f in items],
        })
    return out
