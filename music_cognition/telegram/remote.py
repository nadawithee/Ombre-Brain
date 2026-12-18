"""Worker-side client for :mod:`music_cognition.telegram.queue_api`.

Lets the heavy worker run on another machine (a home PC, a GPU box) while
the queue stays on the VPS. The worker only makes outbound HTTPS calls, so
it needs no open port, and the Telegram bot token never leaves the VPS:
audio is streamed through ``GET /jobs/{id}/audio``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .jobs import LeaseLost
from .worker import _safe_name, _stream_to


class RemoteJobStore:
    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None):
        self.base = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15))

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = await self.client.post(f"{self.base}{path}", json=payload, headers=self.headers)
        if r.status_code == 409:
            raise LeaseLost(r.text)
        r.raise_for_status()
        return r.json() if r.content else {}

    async def claim(self, worker_id: str) -> dict[str, Any] | None:
        return (await self._post("/jobs/claim", {"worker_id": worker_id})).get("job")

    async def heartbeat(self, job_id: int, worker_id: str, *, progress: float | None = None,
                        stage: str | None = None, detail: str | None = None) -> None:
        await self._post(f"/jobs/{job_id}/heartbeat",
                         {"worker_id": worker_id, "progress": progress, "stage": stage, "detail": detail})

    async def complete(self, job_id: int, worker_id: str, result: dict[str, Any]) -> None:
        await self._post(f"/jobs/{job_id}/complete", {"worker_id": worker_id, "result": result})

    async def fail(self, job_id: int, worker_id: str, error: str, *, retryable: bool = True) -> str:
        res = await self._post(f"/jobs/{job_id}/fail",
                               {"worker_id": worker_id, "error": error, "retryable": retryable})
        return res.get("status", "")


class QueueApiFetcher:
    """Fetches audio through the queue API instead of from Telegram."""

    def __init__(self, store: RemoteJobStore, *, max_bytes: int = 20 * 1024 * 1024):
        self.store = store
        self.max_bytes = max_bytes

    async def fetch(self, job: dict[str, Any], dest_dir: Path) -> Path:
        dest = dest_dir / _safe_name(job)
        url = f"{self.store.base}/jobs/{job['id']}/audio?worker_id={job.get('lease_owner') or ''}"
        await _stream_to(self.store.client, url, dest, self.max_bytes, headers=self.store.headers)
        return dest
