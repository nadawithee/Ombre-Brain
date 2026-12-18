# ============================================================
# music_memory.fp_index — fingerprint inverted index + matcher
# 指纹倒排索引与匹配
#
# Lookup is cheap (indexed SQLite reads + a numpy histogram), so it is safe
# to run on a low-memory VPS. Building fingerprints is done elsewhere.
# 查询只需索引读取与直方图，适合低内存 VPS；生成指纹在别处完成。
# ============================================================

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .fingerprint import FP_ALGO, Fingerprint
from .schema import FP_SCHEMA, FP_SCHEMA_VERSION

# A true match lines up many hashes at one time offset; chance alignments stay
# in single digits. These thresholds are deliberately conservative.
# 真匹配会在同一时间偏移上对齐大量哈希；偶然对齐通常只有个位数。
MIN_ALIGNED = 15
MIN_COVERAGE = 0.04
_SQL_BATCH = 900


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class FingerprintMatch:
    recording_uuid: str
    aligned: int            # hashes agreeing on one time offset
    coverage: float         # aligned / query hashes
    offset_s: float         # where the query starts inside the reference
    confidence: float       # 0..1, distinctiveness vs. runner-up
    ref_duration_s: float | None
    kind: str = "detected"  # signal-level evidence, not a model guess

    def to_dict(self) -> dict:
        return asdict(self)


class FingerprintIndex:
    def __init__(self, path: str | Path, algo: str = FP_ALGO):
        self.path = str(path)
        self.algo = algo
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(FP_SCHEMA)
        row = self.conn.execute("SELECT value FROM schema_meta WHERE key='algo'").fetchone()
        if row is None:
            self.conn.executemany(
                "INSERT INTO schema_meta(key, value) VALUES (?, ?)",
                [("algo", algo), ("schema_version", str(FP_SCHEMA_VERSION))],
            )
            self.conn.commit()
        elif row[0] != algo:
            raise ValueError(
                f"fingerprint DB {self.path} was built with {row[0]!r}, not {algo!r}; "
                "use a separate file per algorithm (it can be rebuilt from audio)."
            )

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # -------------------------------------------------------- write
    def add(self, recording_uuid: str, fp: Fingerprint, duration_s: float | None = None) -> int:
        if fp.algo != self.algo:
            raise ValueError(f"fingerprint algo {fp.algo!r} != index algo {self.algo!r}")
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM fp_hashes WHERE rec IN "
                              "(SELECT id FROM fp_recordings WHERE recording_uuid=?)", (recording_uuid,))
            self.conn.execute("DELETE FROM fp_recordings WHERE recording_uuid=?", (recording_uuid,))
            cur = self.conn.execute(
                "INSERT INTO fp_recordings(recording_uuid, n_hashes, duration_s, created_at) VALUES (?,?,?,?)",
                (recording_uuid, len(fp), duration_s, _now()),
            )
            rec = cur.lastrowid
            self.conn.executemany(
                "INSERT OR IGNORE INTO fp_hashes(hash, rec, t) VALUES (?,?,?)",
                ((int(h), rec, int(t)) for h, t in zip(fp.hashes, fp.offsets)),
            )
            return rec

    def remove(self, recording_uuid: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM fp_hashes WHERE rec IN "
                              "(SELECT id FROM fp_recordings WHERE recording_uuid=?)", (recording_uuid,))
            self.conn.execute("DELETE FROM fp_recordings WHERE recording_uuid=?", (recording_uuid,))

    def has(self, recording_uuid: str) -> bool:
        with self._lock:
            return self.conn.execute(
                "SELECT 1 FROM fp_recordings WHERE recording_uuid=?", (recording_uuid,)
            ).fetchone() is not None

    def stats(self) -> dict:
        with self._lock:
            n_rec = self.conn.execute("SELECT COUNT(*) FROM fp_recordings").fetchone()[0]
            n_hash = self.conn.execute("SELECT COUNT(*) FROM fp_hashes").fetchone()[0]
        return {"algo": self.algo, "recordings": n_rec, "hashes": n_hash}

    # -------------------------------------------------------- read
    def match(self, fp: Fingerprint, top_k: int = 5, include_weak: bool = False) -> list[FingerprintMatch]:
        """
        Identify which indexed recordings contain the query audio.
        返回包含该查询音频的已索引录音（按对齐哈希数排序）。
        """
        if len(fp) == 0:
            return []
        q_order = np.argsort(fp.hashes, kind="stable")
        qh = fp.hashes[q_order].astype(np.int64)
        qt = fp.offsets[q_order].astype(np.int64)
        uniq = np.unique(qh)

        rows: list[tuple[int, int, int]] = []
        with self._lock:
            for s in range(0, uniq.size, _SQL_BATCH):
                chunk = uniq[s:s + _SQL_BATCH].tolist()
                ph = ",".join("?" * len(chunk))
                rows.extend(self.conn.execute(
                    f"SELECT hash, rec, t FROM fp_hashes WHERE hash IN ({ph})", chunk
                ).fetchall())
            if not rows:
                return []
            meta = {r[0]: (r[1], r[2]) for r in self.conn.execute(
                "SELECT id, recording_uuid, duration_s FROM fp_recordings").fetchall()}

        arr = np.asarray(rows, dtype=np.int64)
        H, R, T = arr[:, 0], arr[:, 1], arr[:, 2]
        lo = np.searchsorted(qh, H, "left")
        hi = np.searchsorted(qh, H, "right")
        cnt = hi - lo
        keep = cnt > 0
        H, R, T, lo, cnt = H[keep], R[keep], T[keep], lo[keep], cnt[keep]
        # expand (db row × matching query offsets) without python loops
        rep_R = np.repeat(R, cnt)
        rep_T = np.repeat(T, cnt)
        starts = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
        q_idx = starts + np.arange(rep_R.size)
        diff = rep_T - qt[q_idx]

        keys, counts = np.unique(np.stack([rep_R, diff], axis=1), axis=0, return_counts=True)
        best: dict[int, tuple[int, int]] = {}
        table = {(int(r), int(d)): int(c) for (r, d), c in zip(keys, counts)}
        for (r, d), c in table.items():
            # ±1 frame tolerance for resampling / encoder jitter
            score = c + table.get((r, d - 1), 0) + table.get((r, d + 1), 0)
            if r not in best or score > best[r][0]:
                best[r] = (score, d)

        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
        n_q = len(fp)
        out: list[FingerprintMatch] = []
        for i, (rec, (score, d)) in enumerate(ranked[:max(top_k, 2)]):
            # distinctiveness: how far above the next candidate (or chance level)
            runner = ranked[i + 1][1][0] if i + 1 < len(ranked) else 0
            margin = max(score - max(runner, 3), 0)
            conf = float(1.0 - np.exp(-margin / 12.0)) * float(min(1.0, (score / n_q) / MIN_COVERAGE))
            uuid, dur = meta.get(rec, (None, None))
            if uuid is None:
                continue
            m = FingerprintMatch(
                recording_uuid=uuid,
                aligned=int(score),
                coverage=round(float(score) / n_q, 4),
                offset_s=round(float(d) * fp.frame_seconds, 3),
                confidence=round(min(conf, 1.0), 4),
                ref_duration_s=dur,
            )
            if include_weak or (m.aligned >= MIN_ALIGNED and m.coverage >= MIN_COVERAGE):
                out.append(m)
        return out[:top_k]
