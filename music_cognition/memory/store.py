# ============================================================
# music_memory.store — long-term music memory (the VPS-side service)
# 长期音乐记忆（VPS 侧轻量服务）
#
# Lightweight: only SQLite writes/reads and small numpy ops. All heavy audio
# work happens in ``fingerprint.analyze_*`` (worker side) and arrives here as
# an ``AnalysisPacket``.
# 轻量：只做 SQLite 读写与小规模 numpy 运算；重计算在 worker 完成。
# ============================================================

from __future__ import annotations

import json
import math
import sqlite3
import threading
import uuid as uuidlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .fingerprint import DESCRIPTOR_NAMES, AnalysisPacket, Fingerprint
from .fp_index import FingerprintIndex, FingerprintMatch
from .schema import MEMORY_SCHEMA, MEMORY_SCHEMA_VERSION
from .similarity import SimilarHit, VectorIndex

KINDS = ("detected", "inferred", "aesthetic")
KIND_LABEL_ZH = {"detected": "检测", "inferred": "推断", "aesthetic": "审美"}

# Same-recording heuristics (signal evidence only). 同一录音判定阈值
SAME_RECORDING_COVERAGE = 0.25
SAME_RECORDING_DURATION_RATIO = (0.9, 1.1)

MEMORY_HALF_LIFE_DAYS = 45.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    d = datetime.fromisoformat(ts)
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


@dataclass
class RecordingMeta:
    title: str | None = None
    artist: str | None = None
    performer: str | None = None
    album: str | None = None
    source: str | None = None        # telegram / netease / upload ...
    source_ref: str | None = None
    work_title: str | None = None
    composer: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestResult:
    recording_id: int
    recording_uuid: str
    status: str                       # new | duplicate_audio | same_recording | new_linked
    matches: list[FingerprintMatch] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["matches"] = [m.to_dict() for m in self.matches]
        return d


class MusicMemoryStore:
    """
    Facade over the memory DB, the fingerprint index and the vector index.
    统一入口：记忆库 + 指纹索引 + 向量索引。

        store = MusicMemoryStore("data/music")
        packet = analyze_file("song.mp3")            # on a worker
        res = store.ingest_packet(packet, RecordingMeta(title="..."))
        store.recall(res.recording_id)
    """

    def __init__(self, data_dir: str | Path, fp_algo: str | None = None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.data_dir / "music_memory.db"), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(MEMORY_SCHEMA)
        self.conn.execute("PRAGMA foreign_keys=ON")
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', ?)",
                              (str(MEMORY_SCHEMA_VERSION),))
        from .fingerprint import FP_ALGO, DESCRIPTOR_SPACE
        algo = fp_algo or FP_ALGO
        self.fp = FingerprintIndex(self.data_dir / f"fingerprints.{algo}.db", algo=algo)
        self.vectors = VectorIndex(self.conn, self._lock)
        self.vectors.register_space(DESCRIPTOR_SPACE, len(DESCRIPTOR_NAMES), "objective", "zscore",
                                    "Built-in numpy DSP descriptor (spectral, dynamics, chroma, rhythm)")

    def close(self) -> None:
        with self._lock:
            self.fp.close()
            self.conn.close()

    # ================================================================
    # Recordings & works / 录音与作品
    # ================================================================
    def _get_or_create_work(self, title: str | None, composer: str | None) -> int | None:
        if not title:
            return None
        row = self.conn.execute("SELECT id FROM works WHERE title=? AND IFNULL(composer,'')=IFNULL(?, '')",
                                (title, composer)).fetchone()
        if row:
            return row["id"]
        cur = self.conn.execute("INSERT INTO works(uuid, title, composer, created_at) VALUES (?,?,?,?)",
                                (str(uuidlib.uuid4()), title, composer, _now()))
        return cur.lastrowid

    def create_recording(self, meta: RecordingMeta, *, duration_s: float | None = None,
                         pcm_sha256: str | None = None, file_sha256: str | None = None) -> tuple[int, str]:
        with self._lock, self.conn:
            work_id = self._get_or_create_work(meta.work_title, meta.composer)
            ruuid = str(uuidlib.uuid4())
            ts = _now()
            cur = self.conn.execute(
                "INSERT INTO recordings(uuid, work_id, title, artist, performer, album, duration_s, pcm_sha256, "
                "file_sha256, source, source_ref, meta_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ruuid, work_id, meta.title, meta.artist, meta.performer, meta.album, duration_s, pcm_sha256,
                 file_sha256, meta.source, meta.source_ref, json.dumps(meta.extra, ensure_ascii=False), ts, ts))
            return cur.lastrowid, ruuid

    def get_recording(self, recording_id: int) -> dict | None:
        with self._lock:
            r = self.conn.execute(
                "SELECT r.*, w.title AS work_title, w.composer AS composer FROM recordings r "
                "LEFT JOIN works w ON w.id = r.work_id WHERE r.id=?", (recording_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        return d

    def find_recording(self, *, uuid: str | None = None, pcm_sha256: str | None = None,
                       source: str | None = None, source_ref: str | None = None) -> int | None:
        with self._lock:
            if uuid:
                row = self.conn.execute("SELECT id FROM recordings WHERE uuid=?", (uuid,)).fetchone()
            elif pcm_sha256:
                row = self.conn.execute("SELECT id FROM recordings WHERE pcm_sha256=?", (pcm_sha256,)).fetchone()
            elif source and source_ref:
                row = self.conn.execute("SELECT id FROM recordings WHERE source=? AND source_ref=?",
                                        (source, source_ref)).fetchone()
            else:
                raise ValueError("give uuid, pcm_sha256 or source+source_ref")
        return row["id"] if row else None

    def update_recording(self, recording_id: int, **fields) -> None:
        allowed = {"title", "artist", "performer", "album", "source", "source_ref"}
        sets = {k: v for k, v in fields.items() if k in allowed and v is not None}
        with self._lock, self.conn:
            if "work_title" in fields and fields["work_title"]:
                sets["work_id"] = self._get_or_create_work(fields["work_title"], fields.get("composer"))
            if not sets:
                return
            cols = ", ".join(f"{k}=?" for k in sets)
            self.conn.execute(f"UPDATE recordings SET {cols}, updated_at=? WHERE id=?",
                              (*sets.values(), _now(), recording_id))

    def _uuid_of(self, recording_id: int) -> str:
        row = self.conn.execute("SELECT uuid FROM recordings WHERE id=?", (recording_id,)).fetchone()
        if not row:
            raise KeyError(f"recording {recording_id} not found")
        return row["uuid"]

    def _id_of(self, ruuid: str) -> int | None:
        row = self.conn.execute("SELECT id FROM recordings WHERE uuid=?", (ruuid,)).fetchone()
        return row["id"] if row else None

    # ================================================================
    # Ingest / identify  入库与识别
    # ================================================================
    def identify(self, fp: Fingerprint, top_k: int = 5) -> list[dict]:
        """Fingerprint lookup joined with recording metadata. 指纹识别并附录音信息。"""
        out = []
        for m in self.fp.match(fp, top_k=top_k):
            rid = self._id_of(m.recording_uuid)
            if rid is None:            # fingerprint of a deleted recording
                continue
            rec = self.get_recording(rid)
            out.append({**m.to_dict(), "recording_id": rid,
                        "title": rec["title"], "artist": rec["artist"], "performer": rec["performer"]})
        return out

    def ingest_packet(self, packet: AnalysisPacket, meta: RecordingMeta | None = None,
                      merge_same_recording: bool = True, add_detected_observations: bool = True) -> IngestResult:
        """
        Store a recording from a worker-produced packet. Dedupes by PCM hash,
        then by fingerprint; links excerpts / re-encodes to known recordings.
        根据分析包入库：先按 PCM 哈希去重，再按指纹判定同一录音或片段。
        """
        meta = meta or RecordingMeta()
        with self._lock:
            existing = self.find_recording(pcm_sha256=packet.pcm_sha256)
            if existing is not None:
                self.update_recording(existing, **{k: getattr(meta, k) for k in
                                                   ("title", "artist", "performer", "album")
                                                   if getattr(meta, k)})
                return IngestResult(existing, self._uuid_of(existing), "duplicate_audio")

            matches = self.fp.match(packet.fingerprint, top_k=5)
            matches = [m for m in matches if self._id_of(m.recording_uuid) is not None]
            top = matches[0] if matches else None
            if top and merge_same_recording and top.ref_duration_s:
                ratio = packet.duration_s / top.ref_duration_s
                lo, hi = SAME_RECORDING_DURATION_RATIO
                if lo <= ratio <= hi and top.coverage >= SAME_RECORDING_COVERAGE and abs(top.offset_s) < 3.0:
                    rid = self._id_of(top.recording_uuid)
                    return IngestResult(rid, top.recording_uuid, "same_recording", matches)

            rid, ruuid = self.create_recording(meta, duration_s=packet.duration_s,
                                               pcm_sha256=packet.pcm_sha256, file_sha256=packet.file_sha256)
            self.fp.add(ruuid, packet.fingerprint, packet.duration_s)
            self.vectors.register_space(packet.descriptor_space, len(DESCRIPTOR_NAMES), "objective")
            self.vectors.put(rid, packet.descriptor_space, packet.descriptor_vector)

            links = []
            for m in matches:
                other = self._id_of(m.recording_uuid)
                rel = "excerpt" if packet.duration_s < 0.9 * (m.ref_duration_s or 0) else "same_audio"
                self.link_recordings(rid, other, rel, score=m.confidence, kind="detected",
                                     source=packet.fingerprint.algo)
                links.append({"recording_id": other, "relation": rel, "offset_s": m.offset_s,
                              "aligned": m.aligned, "confidence": m.confidence})
            if add_detected_observations:
                self._observe_descriptor(rid, packet)
            return IngestResult(rid, ruuid, "new_linked" if links else "new", matches, links)

    def _observe_descriptor(self, rid: int, packet: AnalysisPacket) -> None:
        d, src = packet.descriptor, packet.descriptor_space
        names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
        chroma = [d[f"chroma_{n}"] for n in names]
        top_pc = names[max(range(12), key=chroma.__getitem__)]
        obs = [
            ("duration", f"时长 {packet.duration_s:.1f} 秒", {"seconds": packet.duration_s}, 1.0),
            ("dynamics", f"响度动态范围约 {d['dynamic_range_db']:.1f} dB（帧能量 P95−P5）",
             {"dynamic_range_db": d["dynamic_range_db"]}, 0.9),
            ("timbre", f"平均频谱质心 {d['centroid_mean'] * 5512.5:.0f} Hz（亮度指标）",
             {"centroid_hz": d["centroid_mean"] * 5512.5}, 0.9),
            ("pitch_class", f"能量最强的音级是 {top_pc}（不是调性判断）",
             {"pitch_class": top_pc, "share": max(chroma)}, 0.7),
            ("onset_rate", f"每秒约 {d['onset_rate']:.2f} 个起音点", {"per_second": d["onset_rate"]}, 0.7),
        ]
        if d["tempo_bpm_norm"] > 0:
            obs.append(("tempo", f"节拍速度粗估约 {d['tempo_bpm_norm'] * 200:.0f} BPM（自相关估计，可能差一倍）",
                        {"bpm": d["tempo_bpm_norm"] * 200}, 0.4))
        for aspect, content, value, conf in obs:
            self.add_observation(rid, "detected", aspect, content, value=value, confidence=conf,
                                 source=src, source_version="1")

    # ================================================================
    # Observations  观察（检测 / 推断 / 审美）
    # ================================================================
    def add_observation(self, recording_id: int, kind: str, aspect: str, content: str, *,
                        source: str, source_version: str | None = None, value: Any = None,
                        confidence: float | None = None, t_start: float | None = None,
                        t_end: float | None = None, supersedes: int | None = None) -> int:
        """
        kind: 'detected' (signal measurement), 'inferred' (model output),
              'aesthetic' (subjective judgement).
        kind 必须明确：检测 / 推断 / 审美。
        """
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if kind == "inferred" and confidence is None:
            raise ValueError("inferred observations must carry a confidence")
        if t_start is not None and t_end is not None and t_end < t_start:
            raise ValueError("t_end < t_start")
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO observations(recording_id, kind, aspect, content, value_json, confidence, "
                "t_start, t_end, source, source_version, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (recording_id, kind, aspect, content,
                 None if value is None else json.dumps(value, ensure_ascii=False),
                 confidence, t_start, t_end, source, source_version, _now()))
            oid = cur.lastrowid
            if supersedes:
                self.conn.execute("UPDATE observations SET superseded_by=? WHERE id=?", (oid, supersedes))
            return oid

    def observations(self, recording_id: int, kind: str | None = None,
                     include_superseded: bool = False) -> list[dict]:
        q = "SELECT * FROM observations WHERE recording_id=?"
        args: list[Any] = [recording_id]
        if kind:
            q += " AND kind=?"
            args.append(kind)
        if not include_superseded:
            q += " AND superseded_by IS NULL"
        q += " ORDER BY kind, aspect, IFNULL(t_start, -1), id"
        with self._lock:
            rows = self.conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["value"] = json.loads(d.pop("value_json")) if d.get("value_json") else None
            out.append(d)
        return out

    # ================================================================
    # Listening events & memories  收听事件与记忆
    # ================================================================
    def add_listening_event(self, recording_id: int, *, listener: str = "ai", channel: str | None = None,
                            context: str | None = None, segment: tuple[float, float] | None = None,
                            occurred_at: str | None = None, meta: dict | None = None) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO listening_events(recording_id, listener, channel, context, segment_start, "
                "segment_end, occurred_at, meta_json) VALUES (?,?,?,?,?,?,?,?)",
                (recording_id, listener, channel, context, segment[0] if segment else None,
                 segment[1] if segment else None, occurred_at or _now(),
                 json.dumps(meta or {}, ensure_ascii=False)))
            return cur.lastrowid

    def add_memory(self, summary: str, *, recording_id: int | None = None, work_id: int | None = None,
                   kind: str = "episodic", salience: float = 0.5, valence: float | None = None,
                   arousal: float | None = None, pinned: bool = False, meta: dict | None = None,
                   created_at: str | None = None) -> int:
        if recording_id is None and work_id is None:
            raise ValueError("a music memory must reference a recording or a work")
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO memories(uuid, recording_id, work_id, kind, summary, salience, valence, arousal, "
                "pinned, created_at, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (str(uuidlib.uuid4()), recording_id, work_id, kind, summary, salience, valence, arousal,
                 int(pinned), created_at or _now(), json.dumps(meta or {}, ensure_ascii=False)))
            return cur.lastrowid

    def set_ombre_bucket(self, memory_id: int, bucket_id: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("UPDATE memories SET ombre_bucket_id=? WHERE id=?", (bucket_id, memory_id))

    @staticmethod
    def memory_strength(m: dict, now: datetime | None = None) -> float:
        """
        Ebbinghaus-style decay softened by recall, same spirit as Ombre Brain.
        遗忘曲线：显著性 × 回忆加成 × 时间衰减；置顶永不衰减。
        """
        now = now or datetime.now(timezone.utc)
        if m.get("pinned"):
            return float(m["salience"]) * (1 + math.log1p(m.get("recall_count") or 0))
        last = _parse(m.get("last_recalled_at")) or _parse(m["created_at"])
        days = max((now - last).total_seconds() / 86400.0, 0.0)
        recall = m.get("recall_count") or 0
        half_life = MEMORY_HALF_LIFE_DAYS * (1 + 0.5 * recall)   # each recall slows forgetting
        arousal_boost = 1 + 0.3 * (m.get("arousal") or 0)
        return float(m["salience"]) * arousal_boost * (1 + math.log1p(recall)) * 0.5 ** (days / half_life)

    def memories(self, *, recording_id: int | None = None, work_id: int | None = None) -> list[dict]:
        q, args = "SELECT * FROM memories WHERE 1=1", []
        if recording_id is not None:
            q += " AND recording_id=?"
            args.append(recording_id)
        if work_id is not None:
            q += " AND work_id=?"
            args.append(work_id)
        with self._lock:
            rows = [dict(r) for r in self.conn.execute(q + " ORDER BY created_at", args).fetchall()]
        for r in rows:
            r["meta"] = json.loads(r.pop("meta_json") or "{}")
            r["strength"] = round(self.memory_strength(r), 4)
        return rows

    def top_memories(self, n: int = 10) -> list[dict]:
        rows = self.memories()
        rows.sort(key=lambda r: -r["strength"])
        return rows[:n]

    def _touch_memories(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if not ids:
            return
        with self._lock, self.conn:
            self.conn.executemany(
                "UPDATE memories SET recall_count = recall_count + 1, last_recalled_at=? WHERE id=?",
                [(_now(), i) for i in ids])

    # ================================================================
    # Links & similarity  关系与相似度
    # ================================================================
    def link_recordings(self, a: int, b: int, relation: str, *, score: float | None = None,
                        kind: str = "detected", source: str = "manual") -> None:
        if a == b:
            return
        a, b = min(a, b), max(a, b)
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO recording_links(recording_a, recording_b, relation, score, kind, source, "
                "created_at) VALUES (?,?,?,?,?,?,?)", (a, b, relation, score, kind, source, _now()))

    def links(self, recording_id: int) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM recording_links WHERE recording_a=? OR recording_b=?",
                (recording_id, recording_id)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["other_id"] = d["recording_b"] if d["recording_a"] == recording_id else d["recording_a"]
            out.append(d)
        return out

    def versions_of(self, recording_id: int) -> list[dict]:
        """Other recordings of the same work (for the version-comparison module). 同一作品的其他版本。"""
        rec = self.get_recording(recording_id)
        if not rec or not rec["work_id"]:
            return []
        with self._lock:
            rows = self.conn.execute("SELECT id, title, artist, performer, duration_s FROM recordings "
                                     "WHERE work_id=? AND id<>?", (rec["work_id"], recording_id)).fetchall()
        return [dict(r) for r in rows]

    def similar(self, recording_id: int, k: int = 10, spaces: dict[str, float] | None = None) -> list[dict]:
        hits: list[SimilarHit] = self.vectors.search_fused(recording_id, spaces, k=k)
        out = []
        for h in hits:
            rec = self.get_recording(h.recording_id)
            out.append({**h.to_dict(), "title": rec["title"] if rec else None,
                        "artist": rec["artist"] if rec else None})
        return out

    # ================================================================
    # Recall  回忆
    # ================================================================
    def recall(self, recording_id: int, *, touch: bool = True, similar_k: int = 5) -> dict:
        """
        Everything remembered about a recording, grouped by epistemic kind.
        召回某首录音的全部记忆，按 检测 / 推断 / 审美 分组。
        """
        rec = self.get_recording(recording_id)
        if rec is None:
            raise KeyError(f"recording {recording_id} not found")
        with self._lock:
            ev = self.conn.execute(
                "SELECT COUNT(*) n, MIN(occurred_at) first, MAX(occurred_at) last FROM listening_events "
                "WHERE recording_id=?", (recording_id,)).fetchone()
            by_listener = {r[0]: r[1] for r in self.conn.execute(
                "SELECT listener, COUNT(*) FROM listening_events WHERE recording_id=? GROUP BY listener",
                (recording_id,)).fetchall()}
        obs = self.observations(recording_id)
        mems = self.memories(recording_id=recording_id)
        if rec["work_id"]:
            mems += [m for m in self.memories(work_id=rec["work_id"]) if m["recording_id"] != recording_id]
        if touch:
            self._touch_memories(m["id"] for m in mems)
        return {
            "recording": rec,
            "listening": {"count": ev["n"], "first": ev["first"], "last": ev["last"], "by_listener": by_listener},
            "observations": {k: [o for o in obs if o["kind"] == k] for k in KINDS},
            "memories": sorted(mems, key=lambda m: -m["strength"]),
            "links": self.links(recording_id),
            "versions": self.versions_of(recording_id),
            "similar": self.similar(recording_id, k=similar_k) if similar_k else [],
        }

    def ombre_payload(self, recording_id: int, max_items: int = 6) -> dict:
        """
        Text payload for mirroring into an Ombre Brain bucket (via its MCP
        ``hold``). Every line carries its epistemic label.
        生成可写入 Ombre Brain 记忆桶的文本，每行带「检测/推断/审美」标签。
        """
        r = self.recall(recording_id, touch=False, similar_k=3)
        rec = r["recording"]
        name = " — ".join(x for x in (rec["title"], rec["performer"] or rec["artist"]) if x) or rec["uuid"][:8]
        lines = [f"[[{name}]]"]
        if r["listening"]["count"]:
            lines.append(f"听过 {r['listening']['count']} 次，最近一次 {r['listening']['last']}")
        for k in KINDS:
            items = sorted(r["observations"][k], key=lambda o: -(o["confidence"] or 0))[:max_items]
            for o in items:
                ts = f" @{o['t_start']:.0f}s" if o["t_start"] is not None else ""
                conf = f"（置信 {o['confidence']:.2f}）" if o["confidence"] is not None and k != "detected" else ""
                lines.append(f"[{KIND_LABEL_ZH[k]}]{ts} {o['content']}{conf}")
        for m in r["memories"][:3]:
            lines.append(f"[记忆] {m['summary']}")
        return {
            "content": "\n".join(lines),
            "tags": ["音乐", "music"] + [x for x in (rec["artist"], rec["performer"]) if x],
            "domain": ["音乐"],
            "recording_uuid": rec["uuid"],
        }

    # ================================================================
    # Maintenance  维护
    # ================================================================
    def delete_recording(self, recording_id: int) -> None:
        with self._lock:
            ruuid = self._uuid_of(recording_id)
            with self.conn:
                self.conn.execute("DELETE FROM recordings WHERE id=?", (recording_id,))
            self.fp.remove(ruuid)
            self.vectors.invalidate()

    def stats(self) -> dict:
        with self._lock:
            c = {t: self.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                 for t in ("works", "recordings", "listening_events", "observations", "memories",
                           "recording_links", "vectors")}
        return {"memory": c, "fingerprints": self.fp.stats(), "spaces": self.vectors.spaces()}
