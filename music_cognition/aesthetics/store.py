"""SQLite persistence for the aesthetics module (stdlib only, low memory)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from .descriptors import DESCRIPTOR_VOCAB_VERSION, Layer, Observation

SCHEMA_VERSION = 1
_SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AestheticStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(_SCHEMA_PATH.read_text(encoding="utf-8"))
        self._set_meta_default("schema_version", str(SCHEMA_VERSION))
        self._set_meta_default("descriptor_vocab_version", str(DESCRIPTOR_VOCAB_VERSION))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- meta -------------------------------------------------------------
    def _set_meta_default(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def get_meta(self, key: str) -> Optional[str]:
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else None

    # ---- tracks -----------------------------------------------------------
    def ensure_track(self, track_id: str, title: str = "", artist: str = "", external_ref: str = "") -> None:
        self.conn.execute(
            "INSERT INTO tracks(track_id, title, artist, external_ref, created_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(track_id) DO UPDATE SET "
            "title=CASE WHEN excluded.title<>'' THEN excluded.title ELSE tracks.title END, "
            "artist=CASE WHEN excluded.artist<>'' THEN excluded.artist ELSE tracks.artist END, "
            "external_ref=CASE WHEN excluded.external_ref<>'' THEN excluded.external_ref ELSE tracks.external_ref END",
            (track_id, title, artist, external_ref, now_iso()),
        )
        self.conn.commit()

    def get_track(self, track_id: str) -> Optional[dict]:
        r = self.conn.execute("SELECT * FROM tracks WHERE track_id=?", (track_id,)).fetchone()
        return dict(r) if r else None

    # ---- identifiers --------------------------------------------------------
    def resolve_identifiers(self, identifiers: dict[str, str]) -> Optional[str]:
        for scheme, value in identifiers.items():
            r = self.conn.execute(
                "SELECT track_id FROM track_identifiers WHERE scheme=? AND value=?", (scheme, value)
            ).fetchone()
            if r:
                return r["track_id"]
        return None

    def add_identifiers(self, track_id: str, identifiers: dict[str, str]) -> None:
        self.conn.executemany(
            "INSERT OR IGNORE INTO track_identifiers(scheme, value, track_id) VALUES (?,?,?)",
            [(k, v, track_id) for k, v in identifiers.items()],
        )
        self.conn.commit()

    def get_identifiers(self, track_id: str) -> dict[str, str]:
        return {r["scheme"]: r["value"] for r in self.conn.execute(
            "SELECT scheme, value FROM track_identifiers WHERE track_id=?", (track_id,))}

    def latest_rating(self, track_id: str) -> Optional[float]:
        r = self.conn.execute(
            "SELECT rating FROM user_feedback WHERE track_id=? ORDER BY id DESC LIMIT 1", (track_id,)
        ).fetchone()
        return r["rating"] if r else None

    # ---- observations -----------------------------------------------------
    def add_observations(self, track_id: str, obs: Iterable[Observation]) -> int:
        rows = [
            (track_id, o.descriptor, o.value, o.layer.value, o.source, o.source_version,
             o.confidence, o.t_start, o.t_end, o.note, json.dumps(o.extra, ensure_ascii=False), now_iso())
            for o in obs
        ]
        self.conn.executemany(
            "INSERT INTO observations(track_id, descriptor, value, layer, source, source_version, "
            "confidence, t_start, t_end, note, extra_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        self.conn.commit()
        return len(rows)

    def get_observations(self, track_id: str, exclude_sources: Iterable[str] = ()) -> list[Observation]:
        ex = set(exclude_sources)
        out = []
        for r in self.conn.execute("SELECT * FROM observations WHERE track_id=? ORDER BY id", (track_id,)):
            if r["source"] in ex:
                continue
            out.append(Observation(
                descriptor=r["descriptor"], value=r["value"], layer=Layer(r["layer"]),
                source=r["source"], source_version=r["source_version"], confidence=r["confidence"],
                t_start=r["t_start"], t_end=r["t_end"], note=r["note"],
                extra=json.loads(r["extra_json"] or "{}"),
            ))
        return out

    # ---- source trust -----------------------------------------------------
    def get_source_trust(self) -> dict[str, float]:
        return {r["source"]: r["trust"] for r in self.conn.execute("SELECT source, trust FROM source_trust")}

    def update_source_trust(self, source: str, checks: int, conflicts: int) -> float:
        r = self.conn.execute("SELECT checks, conflicts FROM source_trust WHERE source=?", (source,)).fetchone()
        c0, k0 = (r["checks"], r["conflicts"]) if r else (0, 0)
        c, k = c0 + checks, k0 + conflicts
        # Laplace-smoothed agreement rate, floored so a source is never silenced entirely.
        trust = max(0.2, (c - k + 2) / (c + 2))
        self.conn.execute(
            "INSERT INTO source_trust(source, trust, conflicts, checks, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(source) DO UPDATE SET trust=excluded.trust, conflicts=excluded.conflicts, "
            "checks=excluded.checks, updated_at=excluded.updated_at",
            (source, trust, k, c, now_iso()),
        )
        self.conn.commit()
        return trust

    # ---- taste state ------------------------------------------------------
    def init_values(self, priors: dict[str, float]) -> None:
        for name, w in priors.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO aesthetic_values(name, weight, prior_weight, updated_at) VALUES (?,?,?,?)",
                (name, w, w, now_iso()),
            )
        self.conn.commit()

    def get_values(self) -> dict[str, dict[str, float]]:
        return {
            r["name"]: {"weight": r["weight"], "prior_weight": r["prior_weight"]}
            for r in self.conn.execute("SELECT * FROM aesthetic_values")
        }

    def set_value_weight(self, name: str, weight: float) -> None:
        self.conn.execute("UPDATE aesthetic_values SET weight=?, updated_at=? WHERE name=?", (weight, now_iso(), name))

    def init_params(self, defaults: dict[str, float]) -> None:
        for k, v in defaults.items():
            self.conn.execute(
                "INSERT OR IGNORE INTO taste_params(name, value, updated_at) VALUES (?,?,?)", (k, v, now_iso())
            )
        self.conn.commit()

    def get_params(self) -> dict[str, float]:
        return {r["name"]: r["value"] for r in self.conn.execute("SELECT name, value FROM taste_params")}

    def set_param(self, name: str, value: float) -> None:
        self.conn.execute(
            "INSERT INTO taste_params(name, value, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (name, value, now_iso()),
        )

    def commit(self) -> None:
        self.conn.commit()

    # ---- exposures --------------------------------------------------------
    def add_exposure(self, track_id: str, vec: dict[str, float]) -> None:
        self.conn.execute(
            "INSERT INTO exposures(track_id, descriptors_json, heard_at) VALUES (?,?,?)",
            (track_id, json.dumps(vec), now_iso()),
        )

    def recent_exposures(self, limit: int = 500, exclude_track: Optional[str] = None) -> list[dict[str, float]]:
        rows = self.conn.execute(
            "SELECT track_id, descriptors_json FROM exposures ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [json.loads(r["descriptors_json"]) for r in rows if r["track_id"] != exclude_track]

    def exposure_count(self, track_id: str) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM exposures WHERE track_id=?", (track_id,)).fetchone()[0]

    # ---- judgments & feedback --------------------------------------------
    def add_judgment(self, j: dict[str, Any]) -> int:
        cur = self.conn.execute(
            "INSERT INTO judgments(track_id, taste_version, score, stance, confidence, value_scores_json, "
            "reasons_json, evidence_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (j["track_id"], j["taste_version"], j["score"], j["stance"], j["confidence"],
             json.dumps(j["value_scores"], ensure_ascii=False), json.dumps(j["reasons"], ensure_ascii=False),
             json.dumps(j["evidence"], ensure_ascii=False), now_iso()),
        )
        self.conn.commit()
        return cur.lastrowid

    def latest_judgment(self, track_id: str) -> Optional[dict]:
        r = self.conn.execute(
            "SELECT * FROM judgments WHERE track_id=? ORDER BY id DESC LIMIT 1", (track_id,)
        ).fetchone()
        return self._judgment_row(r) if r else None

    def recent_judgments(self, limit: int) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM judgments ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._judgment_row(r) for r in rows]

    @staticmethod
    def _judgment_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["value_scores"] = json.loads(d.pop("value_scores_json"))
        d["reasons"] = json.loads(d.pop("reasons_json"))
        d["evidence"] = json.loads(d.pop("evidence_json"))
        return d

    def add_feedback(self, track_id: str, judgment_id: Optional[int], rating: float,
                     comment: str = "", user_id: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO user_feedback(track_id, judgment_id, user_id, rating, comment, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (track_id, judgment_id, user_id, rating, comment, now_iso()),
        )
        self.conn.commit()
        return cur.lastrowid

    def feedback_with_judgments(self, only_unconsumed: bool) -> list[dict]:
        q = ("SELECT f.id AS fid, f.rating, j.score, j.value_scores_json FROM user_feedback f "
             "JOIN judgments j ON j.id = f.judgment_id")
        if only_unconsumed:
            q += " WHERE f.consumed = 0"
        return [
            {"fid": r["fid"], "rating": r["rating"], "score": r["score"],
             "value_scores": json.loads(r["value_scores_json"])}
            for r in self.conn.execute(q)
        ]

    def mark_feedback_consumed(self, ids: list[int]) -> None:
        self.conn.executemany("UPDATE user_feedback SET consumed=1 WHERE id=?", [(i,) for i in ids])

    # ---- versions ---------------------------------------------------------
    def current_version(self) -> int:
        r = self.conn.execute("SELECT MAX(version) FROM taste_versions").fetchone()[0]
        return int(r or 0)

    def add_version(self, reason: str, state: dict, report: dict) -> int:
        v = self.current_version() + 1
        self.conn.execute(
            "INSERT INTO taste_versions(version, created_at, reason, state_json, report_json) VALUES (?,?,?,?,?)",
            (v, now_iso(), reason, json.dumps(state, ensure_ascii=False), json.dumps(report, ensure_ascii=False)),
        )
        self.conn.commit()
        return v

    def get_version(self, version: int) -> Optional[dict]:
        r = self.conn.execute("SELECT * FROM taste_versions WHERE version=?", (version,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["state"] = json.loads(d.pop("state_json"))
        d["report"] = json.loads(d.pop("report_json"))
        return d

    def list_versions(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT version, created_at, reason FROM taste_versions ORDER BY version")]
