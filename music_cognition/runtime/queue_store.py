"""
SQLite(WAL) 持久任务队列
========================

为什么不用 Redis / Celery：
  1 GB 级别的 VPS 上，Redis 常驻 ~10-30 MB、Celery worker 光 import 就要 60 MB+，
  而这里的吞吐量是「每天几十首歌」级别。SQLite 零常驻、零运维，
  重启后任务不丢，足够用。等以后真需要横向扩展，再换成 Redis 也只动这一个文件。

状态机：

    queued ──claim──▶ running ──complete──▶ succeeded
       ▲                 │
       │   (lease 过期 / │fail retryable 且 attempts < max)
       └─────────────────┤
                         └──fail 不可重试 或 次数用尽──▶ failed
    queued/running ──cancel──▶ cancelled

租约：worker 领取任务后拿到 ``lease_expires_at``，需要周期性 heartbeat 续租。
worker 崩溃 / 断网 / 被 OOM kill 时，租约过期后任务自动回到 queued，
已用 attempts 计入，超过 max_attempts 则判定失败。
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Optional

TERMINAL = ("succeeded", "failed", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id               TEXT PRIMARY KEY,
    kind             TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN
                        ('queued','running','succeeded','failed','cancelled')),
    priority         INTEGER NOT NULL DEFAULT 0,
    payload          TEXT NOT NULL DEFAULT '{}',
    result           TEXT,
    error            TEXT,
    attempts         INTEGER NOT NULL DEFAULT 0,
    max_attempts     INTEGER NOT NULL DEFAULT 3,
    dedupe_key       TEXT UNIQUE,
    input_path       TEXT,
    input_name       TEXT,
    input_bytes      INTEGER,
    input_sha256     TEXT,
    lease_owner      TEXT,
    lease_expires_at REAL,
    progress         REAL NOT NULL DEFAULT 0,
    progress_note    TEXT,
    created_at       REAL NOT NULL,
    updated_at       REAL NOT NULL,
    started_at       REAL,
    finished_at      REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, priority DESC, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_lease ON jobs(status, lease_expires_at);
CREATE INDEX IF NOT EXISTS idx_jobs_finished ON jobs(status, finished_at);
CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('version', '1');
"""


class JobNotFound(KeyError):
    pass


class LeaseLost(RuntimeError):
    """worker 已不再持有该任务的租约（过期后被别人领走，或被取消）。"""


@dataclass
class Job:
    id: str
    kind: str
    status: str
    priority: int
    payload: dict
    result: Optional[dict]
    error: Optional[str]
    attempts: int
    max_attempts: int
    dedupe_key: Optional[str]
    input_path: Optional[str]
    input_name: Optional[str]
    input_bytes: Optional[int]
    input_sha256: Optional[str]
    lease_owner: Optional[str]
    lease_expires_at: Optional[float]
    progress: float
    progress_note: Optional[str]
    created_at: float
    updated_at: float
    started_at: Optional[float]
    finished_at: Optional[float]

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Job":
        d = dict(row)
        d["payload"] = json.loads(d["payload"] or "{}")
        d["result"] = json.loads(d["result"]) if d["result"] else None
        return cls(**d)

    def public_dict(self) -> dict:
        """对外 API 返回的字段（不泄露服务器内部路径）。"""
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "priority": self.priority,
            "payload": self.payload,
            "result": self.result,
            "error": self.error,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "has_input": bool(self.input_path),
            "input_name": self.input_name,
            "input_bytes": self.input_bytes,
            "input_sha256": self.input_sha256,
            "progress": self.progress,
            "progress_note": self.progress_note,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobQueue:
    """线程安全的 SQLite 队列。每次操作开短连接，避免长期持锁和内存累积。"""

    def __init__(self, db_path: str, *, lease_seconds: int = 300, max_attempts: int = 3,
                 clock=time.time):
        self.db_path = db_path
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self._clock = clock
        self._lock = threading.Lock()
        parent = os.path.dirname(os.path.abspath(db_path))
        os.makedirs(parent, exist_ok=True)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    # ------------------------------------------------------------------ infra
    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        # 小内存设置：页缓存限制在 ~2 MB
        conn.execute("PRAGMA cache_size=-2048")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            else:
                c.execute("COMMIT")

    def _get(self, c: sqlite3.Connection, job_id: str) -> Job:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFound(job_id)
        return Job.from_row(row)

    # --------------------------------------------------------------- producer
    def enqueue(self, kind: str, payload: Optional[dict] = None, *, priority: int = 0,
                dedupe_key: Optional[str] = None, max_attempts: Optional[int] = None,
                input_path: Optional[str] = None, input_name: Optional[str] = None,
                input_bytes: Optional[int] = None, input_sha256: Optional[str] = None,
                ) -> tuple[Job, bool]:
        """入队。返回 (job, created)。dedupe_key 相同且任务未失败/取消时返回已有任务。"""
        if not kind or len(kind) > 64:
            raise ValueError("kind 必须是 1-64 字符")
        now = self._clock()
        with self._tx() as c:
            if dedupe_key:
                row = c.execute("SELECT * FROM jobs WHERE dedupe_key=?", (dedupe_key,)).fetchone()
                if row is not None:
                    existing = Job.from_row(row)
                    if existing.status not in ("failed", "cancelled"):
                        return existing, False
                    # 失败/取消的旧任务让出去重键，允许重新提交
                    c.execute("UPDATE jobs SET dedupe_key=NULL WHERE id=?", (existing.id,))
            job_id = uuid.uuid4().hex
            c.execute(
                """INSERT INTO jobs (id, kind, status, priority, payload, attempts, max_attempts,
                       dedupe_key, input_path, input_name, input_bytes, input_sha256,
                       created_at, updated_at)
                   VALUES (?, ?, 'queued', ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (job_id, kind, priority, json.dumps(payload or {}, ensure_ascii=False),
                 max_attempts or self.max_attempts, dedupe_key, input_path, input_name,
                 input_bytes, input_sha256, now, now),
            )
            return self._get(c, job_id), True

    def get(self, job_id: str) -> Job:
        with self._conn() as c:
            return self._get(c, job_id)

    def list(self, *, status: Optional[str] = None, limit: int = 50) -> list[Job]:
        limit = max(1, min(limit, 500))
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM jobs WHERE status=? ORDER BY created_at DESC LIMIT ?",
                    (status, limit)).fetchall()
            else:
                rows = c.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                                 (limit,)).fetchall()
            return [Job.from_row(r) for r in rows]

    def stats(self) -> dict[str, int]:
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        out = {s: 0 for s in ("queued", "running", "succeeded", "failed", "cancelled")}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    def cancel(self, job_id: str) -> Job:
        now = self._clock()
        with self._tx() as c:
            job = self._get(c, job_id)
            if job.status in TERMINAL:
                return job
            c.execute(
                """UPDATE jobs SET status='cancelled', lease_owner=NULL, lease_expires_at=NULL,
                       finished_at=?, updated_at=? WHERE id=?""", (now, now, job_id))
            return self._get(c, job_id)

    # --------------------------------------------------------------- consumer
    def claim(self, worker_id: str, kinds: Optional[list[str]] = None) -> Optional[Job]:
        """原子领取一个任务。kinds 为空或包含 '*' 表示任意类型。"""
        now = self._clock()
        with self._tx() as c:
            self._requeue_expired(c, now)
            sql = "SELECT id FROM jobs WHERE status='queued'"
            args: list[Any] = []
            if kinds and "*" not in kinds:
                sql += f" AND kind IN ({','.join('?' * len(kinds))})"
                args.extend(kinds)
            sql += " ORDER BY priority DESC, created_at ASC LIMIT 1"
            row = c.execute(sql, args).fetchone()
            if row is None:
                return None
            c.execute(
                """UPDATE jobs SET status='running', attempts=attempts+1, lease_owner=?,
                       lease_expires_at=?, started_at=COALESCE(started_at, ?), updated_at=?,
                       progress=0, progress_note=NULL
                   WHERE id=?""",
                (worker_id, now + self.lease_seconds, now, now, row["id"]))
            return self._get(c, row["id"])

    def _check_lease(self, job: Job, worker_id: str, now: float) -> None:
        if job.status != "running" or job.lease_owner != worker_id:
            raise LeaseLost(f"job {job.id} 不再由 {worker_id} 持有（状态 {job.status}）")
        if job.lease_expires_at is not None and job.lease_expires_at < now:
            raise LeaseLost(f"job {job.id} 的租约已过期")

    def heartbeat(self, job_id: str, worker_id: str, *, progress: Optional[float] = None,
                  note: Optional[str] = None) -> Job:
        now = self._clock()
        with self._tx() as c:
            job = self._get(c, job_id)
            self._check_lease(job, worker_id, now)
            p = job.progress if progress is None else max(0.0, min(1.0, float(progress)))
            c.execute(
                """UPDATE jobs SET lease_expires_at=?, progress=?, progress_note=COALESCE(?, progress_note),
                       updated_at=? WHERE id=?""",
                (now + self.lease_seconds, p, (note or None) and note[:500], now, job_id))
            return self._get(c, job_id)

    def complete(self, job_id: str, worker_id: str, result: dict) -> Job:
        now = self._clock()
        with self._tx() as c:
            job = self._get(c, job_id)
            self._check_lease(job, worker_id, now)
            c.execute(
                """UPDATE jobs SET status='succeeded', result=?, error=NULL, progress=1,
                       lease_owner=NULL, lease_expires_at=NULL, finished_at=?, updated_at=?
                   WHERE id=?""",
                (json.dumps(result, ensure_ascii=False), now, now, job_id))
            return self._get(c, job_id)

    def fail(self, job_id: str, worker_id: str, error: str, *, retryable: bool = True) -> Job:
        now = self._clock()
        with self._tx() as c:
            job = self._get(c, job_id)
            self._check_lease(job, worker_id, now)
            if retryable and job.attempts < job.max_attempts:
                c.execute(
                    """UPDATE jobs SET status='queued', error=?, lease_owner=NULL,
                           lease_expires_at=NULL, updated_at=? WHERE id=?""",
                    (error[:4000], now, job_id))
            else:
                c.execute(
                    """UPDATE jobs SET status='failed', error=?, lease_owner=NULL,
                           lease_expires_at=NULL, finished_at=?, updated_at=? WHERE id=?""",
                    (error[:4000], now, now, job_id))
            return self._get(c, job_id)

    # ------------------------------------------------------------ maintenance
    def _requeue_expired(self, c: sqlite3.Connection, now: float) -> int:
        n_fail = c.execute(
            """UPDATE jobs SET status='failed',
                   error=COALESCE(error || ' | ', '') || 'lease expired; attempts exhausted',
                   lease_owner=NULL, lease_expires_at=NULL, finished_at=?, updated_at=?
               WHERE status='running' AND lease_expires_at < ? AND attempts >= max_attempts""",
            (now, now, now)).rowcount
        n_requeue = c.execute(
            """UPDATE jobs SET status='queued', error='lease expired (worker lost)',
                   lease_owner=NULL, lease_expires_at=NULL, updated_at=?
               WHERE status='running' AND lease_expires_at < ?""",
            (now, now)).rowcount
        return n_fail + n_requeue

    def requeue_expired(self) -> int:
        with self._tx() as c:
            return self._requeue_expired(c, self._clock())

    def purge_finished(self, older_than_s: float) -> list[Job]:
        """删除早于阈值的已结束任务，返回被删任务（调用方据此清理暂存文件）。"""
        cutoff = self._clock() - older_than_s
        with self._tx() as c:
            rows = c.execute(
                f"SELECT * FROM jobs WHERE status IN ({','.join('?' * len(TERMINAL))}) "
                "AND finished_at < ?", (*TERMINAL, cutoff)).fetchall()
            jobs = [Job.from_row(r) for r in rows]
            c.executemany("DELETE FROM jobs WHERE id=?", [(j.id,) for j in jobs])
            return jobs

    def referenced_inputs(self) -> set[str]:
        with self._conn() as c:
            rows = c.execute("SELECT input_path FROM jobs WHERE input_path IS NOT NULL").fetchall()
        return {r["input_path"] for r in rows}
