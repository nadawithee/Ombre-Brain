"""Retry with backoff, and a crash-safe job journal.

The journal records each job's last completed stage on disk. If the process is
killed (OOM on a small VPS, deploy, reboot), :meth:`JobJournal.pending` lists the
unfinished jobs and the pipeline resumes each from its last completed stage
instead of starting over.
"""
from __future__ import annotations

import json
import os
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from .errors import AcquisitionError, TransientError

T = TypeVar("T")

STAGES = ("pending", "fetched", "normalized", "segmented", "done")


def retry(
    fn: Callable[[], T],
    *,
    attempts: int,
    base: float = 1.0,
    cap: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, AcquisitionError], None] | None = None,
) -> T:
    """Call ``fn`` until it succeeds, retrying only transient failures.

    Uses exponential backoff with full jitter. Non-acquisition exceptions
    (``OSError`` from a flaky disk or network) are treated as transient.
    """
    last: AcquisitionError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except AcquisitionError as exc:
            if not exc.transient:
                raise
            last = exc
        except (OSError, ConnectionError) as exc:
            last = TransientError(type(exc).__name__, code="io_error")
        if attempt == attempts:
            break
        if on_retry:
            on_retry(attempt, last)
        sleep(random.uniform(0, min(cap, base * 2 ** (attempt - 1))))
    assert last is not None
    raise last


@dataclass
class JobRecord:
    job_id: str
    source: dict[str, Any]
    stage: str = "pending"
    attempts: int = 0
    content_id: str | None = None
    error: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class JobJournal:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    def _write(self, rec: JobRecord) -> None:
        rec.updated_at = time.time()
        path = self._path(rec.job_id)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(asdict(rec), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def create(self, source: dict[str, Any], job_id: str | None = None) -> JobRecord:
        rec = JobRecord(job_id=job_id or uuid.uuid4().hex, source=source)
        self._write(rec)
        return rec

    def get(self, job_id: str) -> JobRecord | None:
        try:
            return JobRecord(**json.loads(self._path(job_id).read_text(encoding="utf-8")))
        except (FileNotFoundError, ValueError, TypeError):
            return None

    def advance(self, rec: JobRecord, stage: str, **changes: Any) -> JobRecord:
        if stage not in STAGES:
            raise ValueError(stage)
        rec.stage = stage
        for k, v in changes.items():
            setattr(rec, k, v)
        self._write(rec)
        return rec

    def fail(self, rec: JobRecord, err: AcquisitionError) -> JobRecord:
        rec.error = err.to_dict()
        self._write(rec)
        return rec

    def finish(self, rec: JobRecord) -> None:
        """Completed jobs are removed; the cache manifest is the durable record."""
        self._path(rec.job_id).unlink(missing_ok=True)

    def pending(self, *, include_permanent_failures: bool = False) -> list[JobRecord]:
        out = []
        for path in sorted(self.root.glob("*.json")):
            rec = self.get(path.stem)
            if rec is None or rec.stage == "done":
                continue
            if rec.error and not rec.error.get("transient") and not include_permanent_failures:
                continue
            out.append(rec)
        return out

    def prune(self, older_than_seconds: float) -> int:
        """Drop records of abandoned jobs (e.g. permanent failures nobody retried)."""
        cutoff = time.time() - older_than_seconds
        n = 0
        for path in self.root.glob("*.json"):
            rec = self.get(path.stem)
            if rec is None or rec.updated_at < cutoff:
                path.unlink(missing_ok=True)
                n += 1
        return n
