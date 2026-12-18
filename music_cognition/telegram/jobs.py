"""SQLite-backed job queue for music analysis tasks.

Lifecycle::

    queued ──claim──▶ running ──complete──▶ done
       ▲                 │ ├──fail(retryable, attempts left)──▶ queued
       │                 │ └──fail / attempts exhausted──────▶ failed
       └──lease expired──┘
    queued/running ──cancel──▶ cancelled

A worker holds a *lease* on a running job and must call :meth:`heartbeat`
before it expires; if the worker dies, :meth:`claim` puts the job back into
the queue (or fails it once ``max_attempts`` is reached). This is the crash
recovery path — no job is lost when the compute machine reboots.

The bot side only ever reads rows and flips the ``delivered`` / progress
bookkeeping columns, so it stays cheap enough for a small VPS.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
ACTIVE = (QUEUED, RUNNING)
FINAL = (DONE, FAILED, CANCELLED)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS music_jobs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id             INTEGER NOT NULL,
    user_id             INTEGER,
    source_message_id   INTEGER,
    progress_message_id INTEGER,
    file_id             TEXT NOT NULL,
    file_unique_id      TEXT,
    file_name           TEXT,
    mime_type           TEXT,
    file_size           INTEGER,
    duration            REAL,
    title               TEXT,
    performer           TEXT,
    caption             TEXT,
    options             TEXT NOT NULL DEFAULT '{}',
    status              TEXT NOT NULL DEFAULT 'queued',
    stage               TEXT NOT NULL DEFAULT '',
    progress            REAL NOT NULL DEFAULT 0,
    detail              TEXT NOT NULL DEFAULT '',
    attempts            INTEGER NOT NULL DEFAULT 0,
    max_attempts        INTEGER NOT NULL DEFAULT 3,
    lease_owner         TEXT,
    lease_expires       REAL,
    result              TEXT,
    error               TEXT,
    cached_from         INTEGER,
    created_at          REAL NOT NULL,
    updated_at          REAL NOT NULL,
    started_at          REAL,
    finished_at         REAL,
    shown_at            REAL NOT NULL DEFAULT 0,
    delivered           INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_music_jobs_status ON music_jobs(status, id);
CREATE INDEX IF NOT EXISTS idx_music_jobs_pending ON music_jobs(delivered, updated_at);
CREATE INDEX IF NOT EXISTS idx_music_jobs_unique ON music_jobs(file_unique_id, status);
"""


class QueueFull(Exception):
    """The chat already has too many unfinished jobs."""


class LeaseLost(Exception):
    """The worker no longer owns this job (cancelled, expired or re-claimed)."""


class JobStore:
    def __init__(self, path: str | Path, *, lease_seconds: float = 120.0, clock=time.time):
        self.path = str(path)
        self.lease_seconds = float(lease_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=10)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------ utils
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    @staticmethod
    def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        job = dict(row)
        job["options"] = json.loads(job.get("options") or "{}")
        job["result"] = json.loads(job["result"]) if job.get("result") else None
        return job

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------ bot side
    def enqueue(
        self,
        *,
        chat_id: int,
        file_id: str,
        user_id: int | None = None,
        source_message_id: int | None = None,
        file_unique_id: str | None = None,
        file_name: str | None = None,
        mime_type: str | None = None,
        file_size: int | None = None,
        duration: float | None = None,
        title: str | None = None,
        performer: str | None = None,
        caption: str | None = None,
        options: dict[str, Any] | None = None,
        max_attempts: int = 3,
        max_active_per_chat: int = 5,
        reuse_cached: bool = True,
    ) -> dict[str, Any]:
        """Add a job. If the same file was already analysed, the new job is
        created as ``done`` with the earlier result (no compute is spent)."""
        now = self._clock()
        opts = dict(options or {})
        with self._tx() as c:
            active = c.execute(
                "SELECT COUNT(*) FROM music_jobs WHERE chat_id=? AND status IN (?,?)", (chat_id, *ACTIVE)
            ).fetchone()[0]
            if active >= max_active_per_chat:
                raise QueueFull(f"{active} jobs already waiting for this chat")
            cached = None
            if reuse_cached and file_unique_id and not opts.get("force"):
                cached = c.execute(
                    "SELECT id, result FROM music_jobs WHERE file_unique_id=? AND status=? AND result IS NOT NULL "
                    "AND options=? ORDER BY id DESC LIMIT 1",
                    (file_unique_id, DONE, json.dumps(opts, sort_keys=True)),
                ).fetchone()
            cur = c.execute(
                "INSERT INTO music_jobs (chat_id, user_id, source_message_id, file_id, file_unique_id, file_name, "
                "mime_type, file_size, duration, title, performer, caption, options, max_attempts, status, stage, progress, "
                "result, cached_from, created_at, updated_at, finished_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    chat_id, user_id, source_message_id, file_id, file_unique_id, file_name, mime_type, file_size,
                    duration, title, performer, caption, json.dumps(opts, sort_keys=True), max_attempts,
                    DONE if cached else QUEUED, "cached" if cached else "", 100.0 if cached else 0.0,
                    cached["result"] if cached else None, cached["id"] if cached else None,
                    now, now, now if cached else None,
                ),
            )
            job_id = cur.lastrowid
        return self.get(job_id)

    def set_progress_message(self, job_id: int, message_id: int) -> None:
        with self._tx() as c:
            c.execute("UPDATE music_jobs SET progress_message_id=? WHERE id=?", (message_id, job_id))

    def get(self, job_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._row(self._conn.execute("SELECT * FROM music_jobs WHERE id=?", (job_id,)).fetchone())

    def queue_position(self, job_id: int) -> int:
        """1-based position among queued jobs; 0 when not queued."""
        with self._lock:
            row = self._conn.execute("SELECT status FROM music_jobs WHERE id=?", (job_id,)).fetchone()
            if not row or row["status"] != QUEUED:
                return 0
            return self._conn.execute(
                "SELECT COUNT(*) FROM music_jobs WHERE status=? AND id<=?", (QUEUED, job_id)
            ).fetchone()[0]

    def list_for_chat(self, chat_id: int, *, limit: int = 10, active_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM music_jobs WHERE chat_id=?"
        args: list[Any] = [chat_id]
        if active_only:
            sql += " AND status IN (?,?)"
            args += list(ACTIVE)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return [self._row(r) for r in self._conn.execute(sql, args).fetchall()]

    def cancel(self, job_id: int, *, chat_id: int | None = None) -> bool:
        now = self._clock()
        sql = "UPDATE music_jobs SET status=?, stage='cancelled', updated_at=?, finished_at=?, lease_owner=NULL WHERE id=? AND status IN (?,?)"
        args: list[Any] = [CANCELLED, now, now, job_id, *ACTIVE]
        if chat_id is not None:
            sql += " AND chat_id=?"
            args.append(chat_id)
        with self._tx() as c:
            return c.execute(sql, args).rowcount == 1

    def retry(self, job_id: int, *, chat_id: int | None = None) -> bool:
        """Put a failed or cancelled job back in the queue."""
        now = self._clock()
        sql = ("UPDATE music_jobs SET status=?, stage='', progress=0, detail='', error=NULL, attempts=0, "
               "delivered=0, shown_at=0, updated_at=?, finished_at=NULL WHERE id=? AND status IN (?,?)")
        args: list[Any] = [QUEUED, now, job_id, FAILED, CANCELLED]
        if chat_id is not None:
            sql += " AND chat_id=?"
            args.append(chat_id)
        with self._tx() as c:
            return c.execute(sql, args).rowcount == 1

    def pending_updates(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """Jobs whose state changed since the bot last showed them."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM music_jobs WHERE delivered=0 AND updated_at>shown_at ORDER BY updated_at LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row(r) for r in rows]

    def mark_shown(self, job_id: int, *, at: float | None = None, delivered: bool = False) -> None:
        with self._tx() as c:
            c.execute(
                "UPDATE music_jobs SET shown_at=?, delivered=MAX(delivered, ?) WHERE id=?",
                (at if at is not None else self._clock(), 1 if delivered else 0, job_id),
            )

    # ---------------------------------------------------------- worker side
    def _recover_expired(self, c: sqlite3.Connection, now: float) -> None:
        expired = c.execute(
            "SELECT id, attempts, max_attempts FROM music_jobs WHERE status=? AND lease_expires<?", (RUNNING, now)
        ).fetchall()
        for row in expired:
            if row["attempts"] >= row["max_attempts"]:
                c.execute(
                    "UPDATE music_jobs SET status=?, stage='failed', error=?, lease_owner=NULL, updated_at=?, "
                    "finished_at=? WHERE id=?",
                    (FAILED, "worker stopped responding (lease expired)", now, now, row["id"]),
                )
            else:
                c.execute(
                    "UPDATE music_jobs SET status=?, stage='requeued', detail='worker 中断，已重新排队', "
                    "lease_owner=NULL, updated_at=? WHERE id=?",
                    (QUEUED, now, row["id"]),
                )

    def claim(self, worker_id: str) -> dict[str, Any] | None:
        now = self._clock()
        with self._tx() as c:
            self._recover_expired(c, now)
            row = c.execute("SELECT id FROM music_jobs WHERE status=? ORDER BY id LIMIT 1", (QUEUED,)).fetchone()
            if row is None:
                return None
            c.execute(
                "UPDATE music_jobs SET status=?, stage='claimed', progress=0, lease_owner=?, lease_expires=?, "
                "attempts=attempts+1, started_at=COALESCE(started_at, ?), updated_at=? WHERE id=?",
                (RUNNING, worker_id, now + self.lease_seconds, now, now, row["id"]),
            )
            job_id = row["id"]
        return self.get(job_id)

    def _owned(self, c: sqlite3.Connection, job_id: int, worker_id: str) -> None:
        row = c.execute("SELECT status, lease_owner FROM music_jobs WHERE id=?", (job_id,)).fetchone()
        if row is None or row["status"] != RUNNING or row["lease_owner"] != worker_id:
            raise LeaseLost(f"job {job_id} is no longer owned by {worker_id}")

    def heartbeat(self, job_id: int, worker_id: str, *, progress: float | None = None,
                  stage: str | None = None, detail: str | None = None) -> None:
        """Extend the lease and optionally report progress. Raises LeaseLost
        if the job was cancelled, so the worker can stop early."""
        now = self._clock()
        with self._tx() as c:
            self._owned(c, job_id, worker_id)
            sets = ["lease_expires=?"]
            args: list[Any] = [now + self.lease_seconds]
            changed = False
            if progress is not None:
                sets.append("progress=?")
                args.append(max(0.0, min(100.0, float(progress))))
                changed = True
            if stage is not None:
                sets.append("stage=?")
                args.append(stage)
                changed = True
            if detail is not None:
                sets.append("detail=?")
                args.append(detail[:500])
                changed = True
            if changed:
                sets.append("updated_at=?")
                args.append(now)
            c.execute(f"UPDATE music_jobs SET {', '.join(sets)} WHERE id=?", (*args, job_id))

    def complete(self, job_id: int, worker_id: str, result: dict[str, Any]) -> None:
        now = self._clock()
        with self._tx() as c:
            self._owned(c, job_id, worker_id)
            c.execute(
                "UPDATE music_jobs SET status=?, stage='done', progress=100, result=?, error=NULL, "
                "lease_owner=NULL, updated_at=?, finished_at=? WHERE id=?",
                (DONE, json.dumps(result, ensure_ascii=False), now, now, job_id),
            )

    def fail(self, job_id: int, worker_id: str, error: str, *, retryable: bool = True) -> str:
        """Returns the new status (``queued`` when it will be retried)."""
        now = self._clock()
        with self._tx() as c:
            self._owned(c, job_id, worker_id)
            row = c.execute("SELECT attempts, max_attempts FROM music_jobs WHERE id=?", (job_id,)).fetchone()
            again = retryable and row["attempts"] < row["max_attempts"]
            status = QUEUED if again else FAILED
            c.execute(
                "UPDATE music_jobs SET status=?, stage=?, error=?, detail=?, lease_owner=NULL, updated_at=?, "
                "finished_at=? WHERE id=?",
                (status, "retrying" if again else "failed", error[:2000],
                 f"出错，稍后重试（第 {row['attempts']} 次）" if again else "", now, None if again else now, job_id),
            )
        return status

    def stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) n FROM music_jobs GROUP BY status").fetchall()
        return {r["status"]: r["n"] for r in rows}

    def purge(self, *, older_than_days: float = 90) -> int:
        """Delete finished, delivered jobs older than N days (results remain
        wherever the memory module stored them)."""
        cutoff = self._clock() - older_than_days * 86400
        with self._tx() as c:
            return c.execute(
                "DELETE FROM music_jobs WHERE status IN (?,?,?) AND delivered=1 AND finished_at<?", (*FINAL, cutoff)
            ).rowcount
