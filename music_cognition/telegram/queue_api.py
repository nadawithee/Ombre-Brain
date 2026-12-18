"""Tiny HTTP API over the job store, for workers on other machines.

Run it next to the bot on the VPS (it shares the SQLite file)::

    OMCE_QUEUE_DB=/data/music_jobs.db OMCE_QUEUE_TOKEN=... TELEGRAM_BOT_TOKEN=... \\
        python -m music_cognition.telegram queue-api --host 127.0.0.1 --port 8765

Bind to localhost and expose it through the existing tunnel / reverse proxy;
every endpoint requires ``Authorization: Bearer $OMCE_QUEUE_TOKEN``.

Endpoints (all JSON)::

    POST /jobs/claim                {"worker_id"}                       → {"job": {...} | null}
    POST /jobs/{id}/heartbeat       {"worker_id","progress","stage","detail"}
    POST /jobs/{id}/complete        {"worker_id","result"}
    POST /jobs/{id}/fail            {"worker_id","error","retryable"}   → {"status"}
    GET  /jobs/{id}/audio?worker_id=…   streams the Telegram file (token stays here)
    GET  /health                    (no auth) → {"ok": true, "stats": {...}}

409 means the worker lost the job (cancelled by the user, or lease expired).
"""
from __future__ import annotations

import hmac
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .jobs import RUNNING, JobStore, LeaseLost


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    # The worker needs metadata and options, never Telegram ids it could misuse.
    keep = ("id", "file_name", "mime_type", "file_size", "duration", "title", "performer", "options",
            "attempts", "max_attempts", "lease_owner", "file_unique_id")
    return {k: job.get(k) for k in keep}


def create_app(store: JobStore, *, token: str, bot_token: str | None,
               telegram_api: str = "https://api.telegram.org",
               http: httpx.AsyncClient | None = None, max_bytes: int = 20 * 1024 * 1024) -> Starlette:
    if not token or len(token) < 16:
        raise ValueError("OMCE_QUEUE_TOKEN must be set (at least 16 characters)")
    client = http or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15))
    api = telegram_api.rstrip("/")

    def authed(request: Request) -> bool:
        header = request.headers.get("authorization", "")
        return hmac.compare_digest(header.encode(), f"Bearer {token}".encode())

    def guard(fn):
        async def wrapped(request: Request):
            if not authed(request):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            try:
                return await fn(request)
            except LeaseLost as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)
            except (KeyError, ValueError, TypeError) as exc:
                return JSONResponse({"error": f"bad request: {exc}"}, status_code=400)
        return wrapped

    async def body(request: Request) -> dict[str, Any]:
        data = await request.json()
        if not isinstance(data, dict) or not str(data.get("worker_id", "")).strip():
            raise ValueError("worker_id is required")
        return data

    @guard
    async def claim(request: Request):
        data = await body(request)
        job = store.claim(str(data["worker_id"]))
        return JSONResponse({"job": _public_job(job) if job else None})

    @guard
    async def heartbeat(request: Request):
        data = await body(request)
        store.heartbeat(int(request.path_params["job_id"]), str(data["worker_id"]),
                        progress=data.get("progress"), stage=data.get("stage"), detail=data.get("detail"))
        return JSONResponse({"ok": True})

    @guard
    async def complete(request: Request):
        data = await body(request)
        if not isinstance(data.get("result"), dict):
            raise ValueError("result must be an object")
        store.complete(int(request.path_params["job_id"]), str(data["worker_id"]), data["result"])
        return JSONResponse({"ok": True})

    @guard
    async def fail(request: Request):
        data = await body(request)
        status = store.fail(int(request.path_params["job_id"]), str(data["worker_id"]),
                            str(data.get("error") or "unknown error"), retryable=bool(data.get("retryable", True)))
        return JSONResponse({"status": status})

    @guard
    async def audio(request: Request):
        job = store.get(int(request.path_params["job_id"]))
        worker_id = request.query_params.get("worker_id", "")
        if not job or job["status"] != RUNNING or job["lease_owner"] != worker_id:
            raise LeaseLost("job is not running under this worker")
        if not bot_token:
            return JSONResponse({"error": "TELEGRAM_BOT_TOKEN not configured"}, status_code=503)
        r = await client.get(f"{api}/bot{bot_token}/getFile", params={"file_id": job["file_id"]})
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if not data.get("ok"):
            # 413 is treated as permanent by the worker
            return JSONResponse({"error": data.get("description", "getFile failed")},
                                status_code=413 if "too big" in str(data).lower() else 502)
        req = client.build_request("GET", f"{api}/file/bot{bot_token}/{data['result']['file_path']}")
        upstream = await client.send(req, stream=True)
        if upstream.status_code != 200:
            await upstream.aclose()
            return Response(status_code=502)

        async def gen():
            sent = 0
            try:
                async for chunk in upstream.aiter_bytes(64 * 1024):
                    sent += len(chunk)
                    if sent > max_bytes:
                        break
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(gen(), media_type=job.get("mime_type") or "application/octet-stream")

    async def health(request: Request):
        return JSONResponse({"ok": True, "stats": store.stats()})

    return Starlette(routes=[
        Route("/health", health),
        Route("/jobs/claim", claim, methods=["POST"]),
        Route("/jobs/{job_id:int}/heartbeat", heartbeat, methods=["POST"]),
        Route("/jobs/{job_id:int}/complete", complete, methods=["POST"]),
        Route("/jobs/{job_id:int}/fail", fail, methods=["POST"]),
        Route("/jobs/{job_id:int}/audio", audio),
    ])
