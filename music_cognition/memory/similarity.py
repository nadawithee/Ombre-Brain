# ============================================================
# music_memory.similarity — vector spaces & similarity search
# 向量空间与相似度检索
#
# Each space is independent: ``objective:*`` spaces come from DSP features
# (model-free); ``model:*`` spaces come from embedding models. Replacing a
# model only adds a new space. Searches across several spaces are fused with
# weighted reciprocal-rank fusion, so differently-scaled spaces combine safely.
# 每个空间独立；换模型只是新增空间。多空间检索用加权 RRF 融合。
#
# Brute-force cosine over a cached float32 matrix: 10k recordings × 32 dims
# ≈ 1.3 MB. Fine on a small VPS; swap for an ANN index only if the library
# gets very large (the public API would not change).
# 暴力余弦检索：一万首 × 32 维约 1.3 MB，低内存 VPS 足够。
# ============================================================

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

RRF_K = 60


@dataclass
class SimilarHit:
    recording_id: int
    score: float                  # cosine (single space) or fused RRF score
    per_space: dict[str, float]   # cosine per space
    kind: str = "detected"        # 'detected' for objective spaces, 'inferred' if any model space

    def to_dict(self) -> dict:
        return {"recording_id": self.recording_id, "score": round(self.score, 5),
                "per_space": {k: round(v, 5) for k, v in self.per_space.items()}, "kind": self.kind}


class _SpaceCache:
    __slots__ = ("ids", "raw", "normed", "mean", "std", "stamp")

    def __init__(self):
        self.ids = np.empty(0, np.int64)
        self.raw = self.normed = None
        self.mean = self.std = None
        self.stamp = None


class VectorIndex:
    """Vector spaces stored in the memory DB, searched from an in-RAM cache."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock):
        self.conn = conn
        self._lock = lock
        self._cache: dict[str, _SpaceCache] = {}

    # ---------------------------------------------------- spaces
    def register_space(self, name: str, dim: int, kind: str | None = None,
                       normalize: str = "zscore", description: str | None = None) -> int:
        if kind is None:
            kind = name.split(":", 1)[0]
        if kind not in ("objective", "model"):
            raise ValueError("space kind must be 'objective' or 'model' (prefix the name with objective: / model:)")
        from datetime import datetime, timezone
        with self._lock:
            row = self.conn.execute("SELECT id, dim FROM vector_spaces WHERE name=?", (name,)).fetchone()
            if row:
                if row[1] != dim:
                    raise ValueError(f"space {name!r} has dim {row[1]}, got {dim}; create a new versioned space")
                return row[0]
            with self.conn:
                cur = self.conn.execute(
                    "INSERT INTO vector_spaces(name, kind, dim, normalize, description, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (name, kind, dim, normalize, description,
                     datetime.now(timezone.utc).isoformat(timespec="seconds")))
            return cur.lastrowid

    def spaces(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT s.name, s.kind, s.dim, s.normalize, s.description, COUNT(v.recording_id) "
                "FROM vector_spaces s LEFT JOIN vectors v ON v.space_id = s.id GROUP BY s.id ORDER BY s.name"
            ).fetchall()
        return [dict(zip(("name", "kind", "dim", "normalize", "description", "count"), r)) for r in rows]

    def _space(self, name: str) -> tuple[int, str, int, str]:
        row = self.conn.execute("SELECT id, kind, dim, normalize FROM vector_spaces WHERE name=?", (name,)).fetchone()
        if not row:
            raise KeyError(f"unknown vector space {name!r}")
        return row

    # ---------------------------------------------------- vectors
    def put(self, recording_id: int, space: str, vec) -> None:
        from datetime import datetime, timezone
        v = np.asarray(vec, dtype="<f4").ravel()
        if not np.all(np.isfinite(v)):
            raise ValueError("vector contains NaN/inf")
        with self._lock:
            sid, _, dim, _ = self._space(space)
            if v.size != dim:
                raise ValueError(f"space {space!r} expects dim {dim}, got {v.size}")
            with self.conn:
                self.conn.execute(
                    "INSERT OR REPLACE INTO vectors(recording_id, space_id, vec, created_at) VALUES (?,?,?,?)",
                    (recording_id, sid, v.tobytes(), datetime.now(timezone.utc).isoformat(timespec="seconds")))
            self._cache.pop(space, None)

    def get(self, recording_id: int, space: str) -> np.ndarray | None:
        with self._lock:
            sid = self._space(space)[0]
            row = self.conn.execute("SELECT vec FROM vectors WHERE recording_id=? AND space_id=?",
                                    (recording_id, sid)).fetchone()
        return None if row is None else np.frombuffer(row[0], dtype="<f4").copy()

    def invalidate(self, space: str | None = None) -> None:
        with self._lock:
            if space is None:
                self._cache.clear()
            else:
                self._cache.pop(space, None)

    def _load(self, space: str) -> tuple[_SpaceCache, str, str]:
        with self._lock:
            sid, kind, dim, norm = self._space(space)
            c = self._cache.get(space)
            if c is not None:
                return c, kind, norm
            rows = self.conn.execute("SELECT recording_id, vec FROM vectors WHERE space_id=? ORDER BY recording_id",
                                     (sid,)).fetchall()
            c = _SpaceCache()
            if rows:
                c.ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
                c.raw = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(rows), dim).copy()
                if norm == "zscore":
                    c.mean = c.raw.mean(axis=0)
                    c.std = c.raw.std(axis=0) + 1e-6
                    if len(rows) < 3:            # too few to estimate spread meaningfully
                        c.std = np.maximum(np.abs(c.mean), 1e-3)
                c.normed = self._normalize(c.raw, c, norm)
            self._cache[space] = c
            return c, kind, norm

    @staticmethod
    def _normalize(m: np.ndarray, c: _SpaceCache, norm: str) -> np.ndarray:
        m = np.atleast_2d(m).astype(np.float32)
        if norm == "zscore" and c.mean is not None:
            m = (m - c.mean) / c.std
        # cosine similarity always works on unit vectors
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(n, 1e-9)

    # ---------------------------------------------------- search
    def search(self, space: str, *, recording_id: int | None = None, vector=None,
               k: int = 10, exclude: set[int] | None = None) -> list[SimilarHit]:
        c, kind, norm = self._load(space)
        if c.normed is None or c.ids.size == 0:
            return []
        if vector is None:
            if recording_id is None:
                raise ValueError("give recording_id or vector")
            pos = np.searchsorted(c.ids, recording_id)
            if pos >= c.ids.size or c.ids[pos] != recording_id:
                return []
            q = c.normed[pos]
        else:
            q = self._normalize(np.asarray(vector, dtype=np.float32), c, norm)[0]
        sims = c.normed @ q
        exclude = set(exclude or ())
        if recording_id is not None:
            exclude.add(recording_id)
        order = np.argsort(-sims)
        hits = []
        for i in order:
            rid = int(c.ids[i])
            if rid in exclude:
                continue
            hits.append(SimilarHit(rid, float(sims[i]), {space: float(sims[i])},
                                   "detected" if kind == "objective" else "inferred"))
            if len(hits) >= k:
                break
        return hits

    def search_fused(self, recording_id: int, spaces: dict[str, float] | None = None,
                     k: int = 10, exclude: set[int] | None = None) -> list[SimilarHit]:
        """
        Weighted RRF across spaces the query recording has a vector in.
        跨空间加权 RRF 融合；只使用该录音实际拥有向量的空间。
        """
        if spaces is None:
            spaces = {s["name"]: 1.0 for s in self.spaces()}
        fused: dict[int, float] = {}
        per: dict[int, dict[str, float]] = {}
        any_model = False
        for name, w in spaces.items():
            try:
                hits = self.search(name, recording_id=recording_id, k=max(k * 5, 50), exclude=exclude)
            except KeyError:
                continue
            if hits and hits[0].kind == "inferred":
                any_model = True
            for rank, h in enumerate(hits):
                fused[h.recording_id] = fused.get(h.recording_id, 0.0) + w / (RRF_K + rank + 1)
                per.setdefault(h.recording_id, {})[name] = h.score
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [SimilarHit(rid, s, per[rid], "inferred" if any_model else "detected") for rid, s in ranked]
