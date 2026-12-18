"""
SQLite persistence for version comparisons.
版本比较结果的 SQLite 持久化。

Design goals
  * Features are cached per recording + feature_version, independent of any
    model, so swapping the audio-understanding model never forces a rebuild.
  * Findings of all three layers share one table, separated by ``layer`` and
    attributed by ``source``. Re-running a model replaces only its own rows
    (``replace_source``); detected rows are untouched.
  * Plain SQLite, stdlib only, safe for a low-memory VPS. Long-term music
    memory (thread 5) can reference ``recording_id`` / ``comparison_id``.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Optional

from .features import FeatureTrack
from .schema import ComparisonReport, Finding, RecordingInfo

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class VersionStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.conn = sqlite3.connect(str(path))
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

    def close(self) -> None:
        self.conn.close()

    # ---- recordings / works ------------------------------------------------
    def upsert_recording(self, info: RecordingInfo, work_id: Optional[str] = None) -> None:
        self.conn.execute(
            """INSERT INTO vc_recordings(recording_id, work_id, title, performer, source_uri,
                   duration_s, sample_rate, created_at)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(recording_id) DO UPDATE SET
                   work_id=COALESCE(excluded.work_id, vc_recordings.work_id),
                   title=COALESCE(excluded.title, vc_recordings.title),
                   performer=COALESCE(excluded.performer, vc_recordings.performer),
                   source_uri=COALESCE(excluded.source_uri, vc_recordings.source_uri),
                   duration_s=excluded.duration_s""",
            (info.recording_id, work_id, info.title, info.performer, info.source_uri,
             info.duration_s, info.sample_rate, _now()))
        self.conn.commit()

    def recordings_of_work(self, work_id: str) -> list[dict]:
        cur = self.conn.execute(
            "SELECT recording_id, title, performer, duration_s FROM vc_recordings WHERE work_id=?",
            (work_id,))
        return [dict(zip(("recording_id", "title", "performer", "duration_s"), r)) for r in cur]

    # ---- feature cache ------------------------------------------------------
    def put_features(self, recording_id: str, track: FeatureTrack) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO vc_features(recording_id, feature_version, data, created_at)
               VALUES (?,?,?,?)""",
            (recording_id, track.feature_version, track.to_bytes(), _now()))
        self.conn.commit()

    def get_features(self, recording_id: str, feature_version: str) -> Optional[FeatureTrack]:
        row = self.conn.execute(
            "SELECT data FROM vc_features WHERE recording_id=? AND feature_version=?",
            (recording_id, feature_version)).fetchone()
        return FeatureTrack.from_bytes(row[0]) if row else None

    # ---- comparisons -----------------------------------------------------------
    def save_report(self, report: ComparisonReport, work_id: Optional[str] = None) -> int:
        self.upsert_recording(report.reference, work_id)
        self.upsert_recording(report.candidate, work_id)
        params = {k: v for k, v in report.params.items() if not k.startswith("_")}
        cur = self.conn.execute(
            """INSERT INTO vc_comparisons(reference_id, candidate_id, engine_version,
                   feature_version, params_json, segments_json, alignment_json, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (report.reference.recording_id, report.candidate.recording_id, report.engine_version,
             report.feature_version, json.dumps(params, ensure_ascii=False),
             json.dumps(report.segments, ensure_ascii=False),
             json.dumps(report.alignment) if report.alignment else None, _now()))
        cid = int(cur.lastrowid)
        self._insert_findings(cid, report.findings)
        self.conn.commit()
        return cid

    def _insert_findings(self, comparison_id: int, findings: list[Finding]) -> None:
        self.conn.executemany(
            """INSERT INTO vc_findings(comparison_id, finding_key, layer, kind, label, value_json,
                   unit, confidence, ref_start_s, ref_end_s, cand_start_s, cand_end_s,
                   source, method, evidence_json, alternatives_json, flags_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(comparison_id, f.id, f.layer, f.kind, f.label,
              json.dumps(f.value, ensure_ascii=False, default=float), f.unit, f.confidence,
              f.span.ref_start_s, f.span.ref_end_s, f.span.cand_start_s, f.span.cand_end_s,
              f.source, f.method, json.dumps(f.evidence), json.dumps(f.alternatives, ensure_ascii=False),
              json.dumps(f.flags), _now()) for f in findings])

    def replace_source(self, comparison_id: int, source: str, findings: list[Finding]) -> None:
        """Swap one model's / judge's findings without touching anything else."""
        if any(f.layer == "detected" for f in findings):
            raise ValueError("detected findings are immutable; re-run the comparison instead")
        self.conn.execute("DELETE FROM vc_findings WHERE comparison_id=? AND source=?",
                          (comparison_id, source))
        self._insert_findings(comparison_id, [f for f in findings if f.source == source])
        self.conn.commit()

    def findings(self, comparison_id: int, layer: Optional[str] = None) -> list[dict]:
        q = ("SELECT finding_key, layer, kind, label, value_json, confidence, source, "
             "ref_start_s, ref_end_s, cand_start_s, cand_end_s, evidence_json, flags_json "
             "FROM vc_findings WHERE comparison_id=?")
        args: list = [comparison_id]
        if layer:
            q += " AND layer=?"
            args.append(layer)
        cols = ("id", "layer", "kind", "label", "value", "confidence", "source",
                "ref_start_s", "ref_end_s", "cand_start_s", "cand_end_s", "evidence", "flags")
        out = []
        for r in self.conn.execute(q + " ORDER BY id", args):
            d = dict(zip(cols, r))
            d["value"] = json.loads(d["value"]) if d["value"] else None
            d["evidence"] = json.loads(d["evidence"] or "[]")
            d["flags"] = json.loads(d["flags"] or "[]")
            out.append(d)
        return out

    def comparisons_for(self, recording_id: str) -> list[dict]:
        cur = self.conn.execute(
            """SELECT id, reference_id, candidate_id, engine_version, created_at FROM vc_comparisons
               WHERE reference_id=? OR candidate_id=? ORDER BY id""", (recording_id, recording_id))
        return [dict(zip(("comparison_id", "reference_id", "candidate_id", "engine_version", "created_at"), r))
                for r in cur]
