# ============================================================
# Module: music_cognition.brain_mcp.store — SQLite persistence
# 模块：SQLite 持久化（单文件、零依赖、低内存）
#
# Design for model swaps: tracks have a stable internal track_id
# that never depends on a model. Analyses are rows keyed by their
# producer; replacing the audio model only adds rows from a new
# producer (and optionally marks old ones superseded). Aesthetic
# claims and memory links reference track_id, so they survive.
# 更换模型：track_id 与模型无关；分析按生产者分行存放，
# 换模型只是新增行（旧行可标记 superseded），审美与记忆链接不受影响。
# ============================================================

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from .schema import AnalysisIngest, Claim, ListeningEventIn, TrackRef

DB_SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracks (
    track_id      TEXT PRIMARY KEY,
    title         TEXT NOT NULL DEFAULT '',
    artist        TEXT NOT NULL DEFAULT '',
    album         TEXT NOT NULL DEFAULT '',
    duration_sec  REAL,
    version_label TEXT NOT NULL DEFAULT '',
    work_key      TEXT NOT NULL DEFAULT '',
    match_key     TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tracks_work  ON tracks(work_key);
CREATE INDEX IF NOT EXISTS idx_tracks_match ON tracks(match_key);

CREATE TABLE IF NOT EXISTS track_identifiers (
    scheme   TEXT NOT NULL,
    value    TEXT NOT NULL,
    track_id TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    PRIMARY KEY (scheme, value)
);
CREATE INDEX IF NOT EXISTS idx_ident_track ON track_identifiers(track_id);

CREATE TABLE IF NOT EXISTS analyses (
    analysis_id      TEXT PRIMARY KEY,
    track_id         TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    producer_kind    TEXT NOT NULL,
    producer_name    TEXT NOT NULL,
    producer_version TEXT NOT NULL DEFAULT '',
    segment_start    REAL,
    segment_end      REAL,
    features_json    TEXT NOT NULL DEFAULT '{}',
    superseded       INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_track ON analyses(track_id);

CREATE TABLE IF NOT EXISTS claims (
    claim_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id    TEXT NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
    track_id       TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    kind           TEXT NOT NULL CHECK (kind IN ('detected','inferred','aesthetic')),
    producer_kind  TEXT NOT NULL,
    producer_name  TEXT NOT NULL,
    attribute      TEXT,
    statement      TEXT NOT NULL,
    value_json     TEXT,
    confidence     REAL,
    evidence_json  TEXT NOT NULL DEFAULT '[]',
    has_timestamp  INTEGER NOT NULL DEFAULT 0,
    verification   TEXT NOT NULL DEFAULT 'unverified',
    stance         TEXT,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_track ON claims(track_id, kind);

CREATE TABLE IF NOT EXISTS listening_events (
    event_id      TEXT PRIMARY KEY,
    track_id      TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    source        TEXT NOT NULL DEFAULT '',
    context       TEXT NOT NULL DEFAULT '',
    user_reaction TEXT NOT NULL DEFAULT '',
    listened_sec  REAL,
    listened_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_listen_track ON listening_events(track_id, listened_at);

CREATE TABLE IF NOT EXISTS memory_links (
    track_id   TEXT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
    bucket_id  TEXT NOT NULL,
    link_type  TEXT NOT NULL CHECK (link_type IN ('track','feel')),
    created_at TEXT NOT NULL,
    PRIMARY KEY (track_id, bucket_id)
);
CREATE INDEX IF NOT EXISTS idx_links_bucket ON memory_links(bucket_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_text(s: str) -> str:
    """Case/width/punctuation-insensitive key. 大小写/全半角/标点不敏感。"""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[\s\-_·・.,，。'\"“”‘’()（）\[\]【】!！?？:：/\\]+", " ", s)
    return s.strip()


def default_work_key(artist: str, title: str) -> str:
    # strip common version suffixes so "Song (Live)" groups with "Song"
    # 去掉常见版本后缀，让 "Song (Live)" 与 "Song" 归为同一作品
    t = re.sub(r"[(（\[【][^)）\]】]*[)）\]】]", "", title or "")
    t = re.sub(r"\s+-\s+.*$", "", t)
    return f"{normalize_text(artist)}|{normalize_text(t)}"


def match_key(ref: TrackRef) -> str:
    return "|".join(normalize_text(x) for x in (ref.artist, ref.title, ref.version_label))


class MusicStore:
    """
    Thread-safe thin wrapper over one SQLite file.
    单个 SQLite 文件的线程安全薄封装。
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_DDL)
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(DB_SCHEMA_VERSION),),
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------------------------------------------------
    # Tracks
    # ---------------------------------------------------------
    def resolve_track(self, ref: TrackRef, create: bool = True) -> Optional[str]:
        """
        Find the track a TrackRef points to (identifiers first, then
        artist|title|version), creating it if needed. Newly seen
        identifiers are attached to the resolved track.
        先按 identifier 找，再按 歌手|标题|版本 找，找不到则新建。
        """
        with self._lock:
            track_id = None
            for scheme, value in ref.identifiers.items():
                row = self._conn.execute(
                    "SELECT track_id FROM track_identifiers WHERE scheme=? AND value=?",
                    (scheme, value),
                ).fetchone()
                if row:
                    track_id = row["track_id"]
                    break
            mk = match_key(ref)
            if track_id is None and ref.title.strip():
                row = self._conn.execute(
                    "SELECT track_id FROM tracks WHERE match_key=? ORDER BY created_at LIMIT 1",
                    (mk,),
                ).fetchone()
                if row:
                    track_id = row["track_id"]
            if track_id is None:
                if not create:
                    return None
                track_id = "trk_" + uuid.uuid4().hex[:12]
                now = _now()
                self._conn.execute(
                    """INSERT INTO tracks(track_id,title,artist,album,duration_sec,version_label,
                                          work_key,match_key,created_at,updated_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        track_id, ref.title, ref.artist, ref.album, ref.duration_sec,
                        ref.version_label,
                        ref.work_key or default_work_key(ref.artist, ref.title),
                        mk, now, now,
                    ),
                )
            else:
                self._fill_missing(track_id, ref)
            for scheme, value in ref.identifiers.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO track_identifiers(scheme,value,track_id) VALUES (?,?,?)",
                    (scheme, value, track_id),
                )
            self._conn.commit()
            return track_id

    def _fill_missing(self, track_id: str, ref: TrackRef) -> None:
        row = self.get_track(track_id)
        if not row:
            return
        updates = {}
        for col in ("title", "artist", "album", "version_label"):
            if not row[col] and getattr(ref, col):
                updates[col] = getattr(ref, col)
        if row["duration_sec"] is None and ref.duration_sec is not None:
            updates["duration_sec"] = ref.duration_sec
        if ref.work_key and ref.work_key != row["work_key"]:
            updates["work_key"] = ref.work_key
        if updates:
            merged = {**row, **updates}
            updates["match_key"] = "|".join(
                normalize_text(merged[c]) for c in ("artist", "title", "version_label")
            )
            if "work_key" not in updates and ("title" in updates or "artist" in updates) and not ref.work_key:
                updates["work_key"] = default_work_key(merged["artist"], merged["title"])
            updates["updated_at"] = _now()
            sets = ", ".join(f"{k}=?" for k in updates)
            self._conn.execute(
                f"UPDATE tracks SET {sets} WHERE track_id=?", (*updates.values(), track_id)
            )

    def get_track(self, track_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tracks WHERE track_id=?", (track_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["identifiers"] = {
                r["scheme"]: r["value"]
                for r in self._conn.execute(
                    "SELECT scheme, value FROM track_identifiers WHERE track_id=?", (track_id,)
                )
            }
            return d

    def versions_of(self, track_id: str) -> list[dict]:
        """Other performances of the same work. 同一作品的其它演奏版本。"""
        with self._lock:
            t = self.get_track(track_id)
            if not t or not t["work_key"]:
                return []
            rows = self._conn.execute(
                "SELECT track_id FROM tracks WHERE work_key=? ORDER BY created_at", (t["work_key"],)
            ).fetchall()
            return [self.get_track(r["track_id"]) for r in rows]

    def search_tracks(self, query: str, limit: int = 10) -> list[dict]:
        """
        Plain substring search over track metadata and claim statements.
        No embeddings, no API calls. 纯子串检索：不调 API。
        """
        q = (query or "").strip()
        with self._lock:
            if not q:
                rows = self._conn.execute(
                    """SELECT t.track_id, MAX(COALESCE(l.listened_at, t.updated_at)) AS last
                       FROM tracks t LEFT JOIN listening_events l USING(track_id)
                       GROUP BY t.track_id ORDER BY last DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
                return [self.get_track(r["track_id"]) for r in rows]
            like = f"%{q}%"
            nlike = f"%{normalize_text(q)}%"
            rows = self._conn.execute(
                """SELECT track_id, SUM(score) AS score FROM (
                       SELECT track_id, 3 AS score FROM tracks
                        WHERE title LIKE ? OR artist LIKE ? OR album LIKE ? OR match_key LIKE ?
                       UNION ALL
                       SELECT track_id, 2 FROM track_identifiers WHERE value = ?
                       UNION ALL
                       SELECT track_id, 1 FROM claims WHERE statement LIKE ? OR attribute LIKE ?
                       UNION ALL
                       SELECT track_id, 1 FROM listening_events WHERE user_reaction LIKE ? OR context LIKE ?
                   ) GROUP BY track_id ORDER BY score DESC LIMIT ?""",
                (like, like, like, nlike, q, like, like, like, like, limit),
            ).fetchall()
            return [self.get_track(r["track_id"]) for r in rows]

    # ---------------------------------------------------------
    # Analyses & claims
    # ---------------------------------------------------------
    def save_analysis(self, payload: AnalysisIngest) -> tuple[str, str, int]:
        """
        Store an analysis; same analysis_id replaces the earlier one.
        Returns (track_id, analysis_id, n_claims).
        同一 analysis_id 重复推送 = 覆盖（幂等）。
        """
        with self._lock:
            track_id = self.resolve_track(payload.track)
            analysis_id = payload.analysis_id or ("ana_" + uuid.uuid4().hex[:12])
            created = payload.created_iso()
            p = payload.producer
            seg = payload.segment
            self._conn.execute("DELETE FROM analyses WHERE analysis_id=?", (analysis_id,))
            self._conn.execute(
                """INSERT INTO analyses(analysis_id,track_id,producer_kind,producer_name,producer_version,
                                        segment_start,segment_end,features_json,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    analysis_id, track_id, p.kind, p.name, p.version,
                    seg.start_sec if seg else None, seg.end_sec if seg else None,
                    json.dumps(payload.features, ensure_ascii=False, default=str), created,
                ),
            )
            for c in payload.claims:
                self._insert_claim(analysis_id, track_id, p.kind, p.name, c, created)
            self._conn.execute("UPDATE tracks SET updated_at=? WHERE track_id=?", (_now(), track_id))
            self._conn.commit()
            return track_id, analysis_id, len(payload.claims)

    def _insert_claim(self, analysis_id, track_id, producer_kind, producer_name, c: Claim, created) -> int:
        cur = self._conn.execute(
            """INSERT INTO claims(analysis_id,track_id,kind,producer_kind,producer_name,attribute,statement,
                                  value_json,confidence,evidence_json,has_timestamp,verification,stance,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                analysis_id, track_id, c.kind.value, producer_kind, producer_name, c.attribute,
                c.statement,
                None if c.value is None else json.dumps(c.value, ensure_ascii=False, default=str),
                c.confidence,
                json.dumps([e.model_dump(exclude_none=True) for e in c.evidence], ensure_ascii=False, default=str),
                1 if c.has_timestamped_evidence else 0,
                c.verification, c.stance, created,
            ),
        )
        return cur.lastrowid

    def add_claim(self, track_id: str, producer_kind: str, producer_name: str, claim: Claim) -> int:
        """Single claim outside a worker analysis (e.g. Claude's judgement via MCP)."""
        with self._lock:
            analysis_id = f"{producer_kind}_{producer_name}_{track_id}"
            created = _now()
            self._conn.execute(
                """INSERT OR IGNORE INTO analyses(analysis_id,track_id,producer_kind,producer_name,created_at)
                   VALUES (?,?,?,?,?)""",
                (analysis_id, track_id, producer_kind, producer_name, created),
            )
            cid = self._insert_claim(analysis_id, track_id, producer_kind, producer_name, claim, created)
            self._conn.commit()
            return cid

    def set_verification(self, claim_id: int, verification: str) -> bool:
        if verification not in ("unverified", "consistent", "contradicted", "unverifiable"):
            raise ValueError(f"bad verification: {verification}")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE claims SET verification=? WHERE claim_id=?", (verification, claim_id)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def track_of_claim(self, claim_id: int) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT track_id FROM claims WHERE claim_id=?", (claim_id,)).fetchone()
            return row["track_id"] if row else None

    def supersede_producer(self, producer_name: str, track_id: Optional[str] = None) -> int:
        """Hide an old model's analyses without deleting them. 隐藏旧模型结果但不删除。"""
        with self._lock:
            sql = "UPDATE analyses SET superseded=1 WHERE producer_name=?"
            args: list[Any] = [producer_name]
            if track_id:
                sql += " AND track_id=?"
                args.append(track_id)
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur.rowcount

    def claims_for(self, track_id: str, kinds: Optional[Iterable[str]] = None,
                   include_superseded: bool = False) -> list[dict]:
        with self._lock:
            sql = """SELECT c.*, a.producer_version, a.segment_start, a.segment_end, a.superseded
                     FROM claims c JOIN analyses a USING(analysis_id) WHERE c.track_id=?"""
            args: list[Any] = [track_id]
            if not include_superseded:
                sql += " AND a.superseded=0"
            if kinds:
                kinds = list(kinds)
                sql += f" AND c.kind IN ({','.join('?' * len(kinds))})"
                args += kinds
            sql += " ORDER BY c.kind, COALESCE(c.confidence, 0) DESC, c.claim_id"
            out = []
            for r in self._conn.execute(sql, args):
                d = dict(r)
                d["value"] = json.loads(d.pop("value_json")) if d.get("value_json") else None
                d["evidence"] = json.loads(d.pop("evidence_json") or "[]")
                out.append(d)
            return out

    def features_for(self, track_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT analysis_id, producer_name, producer_version, segment_start, segment_end,
                          features_json, created_at
                   FROM analyses WHERE track_id=? AND superseded=0 AND features_json != '{}'
                   ORDER BY created_at DESC""",
                (track_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["features"] = json.loads(d.pop("features_json"))
                out.append(d)
            return out

    # ---------------------------------------------------------
    # Listening events
    # ---------------------------------------------------------
    def add_listening(self, ev: ListeningEventIn) -> tuple[str, str]:
        with self._lock:
            track_id = self.resolve_track(ev.track)
            event_id = "lst_" + uuid.uuid4().hex[:12]
            when = ev.listened_at
            if when is None:
                when_s = _now()
            else:
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                when_s = when.isoformat(timespec="seconds")
            self._conn.execute(
                """INSERT INTO listening_events(event_id,track_id,source,context,user_reaction,listened_sec,listened_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (event_id, track_id, ev.source, ev.context, ev.user_reaction, ev.listened_sec, when_s),
            )
            self._conn.commit()
            return track_id, event_id

    def listening_for(self, track_id: str, limit: int = 20) -> list[dict]:
        with self._lock:
            return [
                dict(r) for r in self._conn.execute(
                    "SELECT * FROM listening_events WHERE track_id=? ORDER BY listened_at DESC LIMIT ?",
                    (track_id, limit),
                )
            ]

    def listen_count(self, track_id: str) -> int:
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM listening_events WHERE track_id=?", (track_id,)
            ).fetchone()[0]

    # ---------------------------------------------------------
    # Memory links (track ↔ Ombre Brain bucket)
    # ---------------------------------------------------------
    def link_bucket(self, track_id: str, bucket_id: str, link_type: str = "track") -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO memory_links(track_id,bucket_id,link_type,created_at) VALUES (?,?,?,?)",
                (track_id, bucket_id, link_type, _now()),
            )
            self._conn.commit()

    def unlink_bucket(self, bucket_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM memory_links WHERE bucket_id=?", (bucket_id,))
            self._conn.commit()

    def linked_buckets(self, track_id: str, link_type: Optional[str] = None) -> list[str]:
        with self._lock:
            sql = "SELECT bucket_id FROM memory_links WHERE track_id=?"
            args: list[Any] = [track_id]
            if link_type:
                sql += " AND link_type=?"
                args.append(link_type)
            return [r["bucket_id"] for r in self._conn.execute(sql + " ORDER BY created_at", args)]

    def track_for_bucket(self, bucket_id: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT track_id FROM memory_links WHERE bucket_id=? LIMIT 1", (bucket_id,)
            ).fetchone()
            return row["track_id"] if row else None

    # ---------------------------------------------------------
    # Stats
    # ---------------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            c = self._conn
            kinds = {r["kind"]: r["n"] for r in c.execute("SELECT kind, COUNT(*) n FROM claims GROUP BY kind")}
            producers = [
                dict(r) for r in c.execute(
                    """SELECT producer_kind, producer_name, producer_version,
                              COUNT(*) AS analyses, SUM(superseded) AS superseded
                       FROM analyses GROUP BY producer_kind, producer_name, producer_version
                       ORDER BY analyses DESC"""
                )
            ]
            stances = {
                (r["stance"] or "unset"): r["n"] for r in c.execute(
                    """SELECT stance, COUNT(*) n FROM claims
                       WHERE kind='aesthetic' AND producer_kind='aesthetic' GROUP BY stance"""
                )
            }
            return {
                "aesthetic_stances": stances,
                "tracks": c.execute("SELECT COUNT(*) FROM tracks").fetchone()[0],
                "works": c.execute("SELECT COUNT(DISTINCT work_key) FROM tracks").fetchone()[0],
                "analyses": c.execute("SELECT COUNT(*) FROM analyses").fetchone()[0],
                "claims": kinds,
                "listening_events": c.execute("SELECT COUNT(*) FROM listening_events").fetchone()[0],
                "memory_links": c.execute("SELECT COUNT(*) FROM memory_links").fetchone()[0],
                "producers": producers,
                "db_schema_version": int(
                    c.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
                ),
            }
