"""
VPS 轻量网关
============

跑在低内存 VPS 上，职责只有：收任务、暂存音频、派发给远端 worker、回收结果。
它不做任何音频解码或模型推理。

客户端 API（Authorization: Bearer $MUSIC_API_TOKEN）：
    POST /v1/jobs                    提交任务（JSON 或原始音频字节）
    GET  /v1/jobs                    列出任务 ?status=&limit=
    GET  /v1/jobs/{id}               查询任务状态 / 进度 / 结果
    POST /v1/jobs/{id}/cancel        取消
    GET  /v1/stats                   队列统计 + 内存快照

Worker API（Authorization: Bearer $MUSIC_WORKER_TOKEN）：
    POST /v1/worker/claim                    领取任务 {worker_id, kinds}
    GET  /v1/worker/jobs/{id}/input          下载暂存音频（Header X-Worker-Id）
    POST /v1/worker/jobs/{id}/heartbeat      续租 + 进度 {worker_id, progress, note}
    POST /v1/worker/jobs/{id}/complete       提交结果 {worker_id, result}
    POST /v1/worker/jobs/{id}/fail           报错 {worker_id, error, retryable}

公开：
    GET  /healthz                    存活检查（不含敏感信息）
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import tempfile
import time
from typing import Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from . import __version__
from .config import GatewayConfig
from .queue_store import JobNotFound, JobQueue, LeaseLost, TERMINAL
from .resources import assert_lightweight_process, snapshot

logger = logging.getLogger("music_cognition.runtime.gateway")

_SAFE_NAME = re.compile(r"[^\w.\- ]+", re.UNICODE)
_CHUNK = 64 * 1024
MAX_JSON_BODY = 64 * 1024


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def _err(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _check_bearer(request: Request, expected: str) -> None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(), expected):
        raise ApiError(401, "unauthorized")


async def _json_body(request: Request) -> dict:
    raw = b""
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_JSON_BODY:
            raise ApiError(413, "json body too large")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise ApiError(400, "invalid json")
    if not isinstance(data, dict):
        raise ApiError(400, "json body must be an object")
    return data


def _int_param(value, name: str, default: int, lo: int, hi: int) -> int:
    if value in (None, ""):
        return default
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be an integer")
    return max(lo, min(hi, v))


def dir_size_bytes(path: str) -> int:
    total = 0
    with contextlib.suppress(FileNotFoundError):
        for entry in os.scandir(path):
            with contextlib.suppress(OSError):
                if entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
    return total


class Gateway:
    def __init__(self, cfg: GatewayConfig):
        self.cfg = cfg
        os.makedirs(cfg.spool_dir, exist_ok=True)
        self.queue = JobQueue(cfg.db_path, lease_seconds=cfg.lease_seconds,
                              max_attempts=cfg.max_attempts)
        self._upload_lock = asyncio.Lock()

    # ------------------------------------------------------------ uploads
    def _memory_ok(self) -> bool:
        if self.cfg.memory_soft_limit_mb <= 0:
            return True
        rss = snapshot().process_rss_bytes
        return rss is None or rss < self.cfg.memory_soft_limit_mb * 1048576

    async def _spool_upload(self, request: Request) -> tuple[str, int, str]:
        """把请求体流式写到暂存区：边写边算 sha256，超限即中止。内存占用恒定 ~64 KB。"""
        limit = self.cfg.max_upload_mb * 1048576
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise ApiError(413, f"audio larger than {self.cfg.max_upload_mb} MB")
        spool_free = self.cfg.spool_max_mb * 1048576 - dir_size_bytes(self.cfg.spool_dir)
        if spool_free <= 0 or (declared and declared.isdigit() and int(declared) > spool_free):
            raise ApiError(507, "spool full; try again later")
        fd, tmp = tempfile.mkstemp(prefix=".upload-", dir=self.cfg.spool_dir)
        h = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "wb") as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > limit:
                        raise ApiError(413, f"audio larger than {self.cfg.max_upload_mb} MB")
                    if size > spool_free:
                        raise ApiError(507, "spool full; try again later")
                    h.update(chunk)
                    f.write(chunk)
            if size == 0:
                raise ApiError(400, "empty body")
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        return tmp, size, h.hexdigest()

    # -------------------------------------------------------------- client
    async def submit(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.api_token)
        ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype == "application/json":
            body = await _json_body(request)
            kind = str(body.get("kind", "")).strip()
            payload = body.get("payload") or {}
            if not isinstance(payload, dict):
                raise ApiError(400, "payload must be an object")
            job, created = self.queue.enqueue(
                kind, payload,
                priority=_int_param(body.get("priority"), "priority", 0, -100, 100),
                dedupe_key=(str(body["dedupe_key"])[:200] if body.get("dedupe_key") else None))
            return JSONResponse({"job": job.public_dict(), "created": created},
                                status_code=201 if created else 200)

        # 原始音频上传
        if not self._memory_ok():
            raise ApiError(503, "gateway under memory pressure; retry later")
        q = request.query_params
        kind = (q.get("kind") or "").strip()
        if not kind:
            raise ApiError(400, "query param kind is required")
        payload_raw = request.headers.get("x-job-payload", "")
        try:
            payload = json.loads(payload_raw) if payload_raw else {}
        except json.JSONDecodeError:
            raise ApiError(400, "X-Job-Payload must be JSON")
        if not isinstance(payload, dict):
            raise ApiError(400, "X-Job-Payload must be a JSON object")
        filename = _SAFE_NAME.sub("_", q.get("filename") or "audio.bin")[:120]
        priority = _int_param(q.get("priority"), "priority", 0, -100, 100)

        async with self._upload_lock:  # 同一时间只写一个上传，防止磁盘/内存突刺
            tmp, size, digest = await self._spool_upload(request)
        dedupe = q.get("dedupe_key") or (None if q.get("dedupe") in ("0", "false")
                                         else f"{kind}:{digest}")
        final = os.path.join(self.cfg.spool_dir, f"{digest[:2]}-{digest}")
        if os.path.exists(final):
            os.unlink(tmp)  # 内容寻址：同一首歌只存一份
        else:
            os.replace(tmp, final)
        job, created = self.queue.enqueue(
            kind, payload, priority=priority, dedupe_key=dedupe,
            input_path=final, input_name=filename, input_bytes=size, input_sha256=digest)
        return JSONResponse({"job": job.public_dict(), "created": created},
                            status_code=201 if created else 200)

    async def get_job(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.api_token)
        return JSONResponse({"job": self.queue.get(request.path_params["job_id"]).public_dict()})

    async def list_jobs(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.api_token)
        status = request.query_params.get("status") or None
        limit = _int_param(request.query_params.get("limit"), "limit", 50, 1, 500)
        return JSONResponse({"jobs": [j.public_dict() for j in self.queue.list(status=status, limit=limit)]})

    async def cancel(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.api_token)
        job = self.queue.cancel(request.path_params["job_id"])
        return JSONResponse({"job": job.public_dict()})

    async def stats(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.api_token)
        return JSONResponse({
            "queue": self.queue.stats(),
            "memory_mb": snapshot().as_mb(),
            "spool_mb": round(dir_size_bytes(self.cfg.spool_dir) / 1048576, 1),
            "spool_max_mb": self.cfg.spool_max_mb,
        })

    async def healthz(self, request: Request) -> Response:
        try:
            q = self.queue.stats()
        except Exception as exc:  # pragma: no cover - 只在磁盘坏掉时发生
            logger.error("healthz failed: %s", exc)
            return JSONResponse({"ok": False}, status_code=503)
        return JSONResponse({"ok": True, "version": __version__,
                             "queued": q["queued"], "running": q["running"]})

    # -------------------------------------------------------------- worker
    async def claim(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.worker_token)
        body = await _json_body(request)
        worker_id = str(body.get("worker_id") or "").strip()[:128]
        if not worker_id:
            raise ApiError(400, "worker_id is required")
        kinds = body.get("kinds") or ["*"]
        if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
            raise ApiError(400, "kinds must be a list of strings")
        job = self.queue.claim(worker_id, kinds[:32])
        if job is None:
            return Response(status_code=204)
        logger.info("job %s (%s) claimed by %s, attempt %d", job.id, job.kind, worker_id, job.attempts)
        return JSONResponse({"job": job.public_dict(), "lease_seconds": self.cfg.lease_seconds})

    def _worker_job(self, request: Request, worker_id: str):
        job = self.queue.get(request.path_params["job_id"])
        if job.status != "running" or job.lease_owner != worker_id:
            raise LeaseLost("lease not held")
        return job

    async def download_input(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.worker_token)
        worker_id = request.headers.get("x-worker-id", "")
        job = self._worker_job(request, worker_id)
        if not job.input_path or not os.path.exists(job.input_path):
            raise ApiError(404, "job has no input")
        return FileResponse(job.input_path, media_type="application/octet-stream",
                            headers={"X-Input-Sha256": job.input_sha256 or ""})

    async def heartbeat(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.worker_token)
        body = await _json_body(request)
        progress = body.get("progress")
        if progress is not None and not isinstance(progress, (int, float)):
            raise ApiError(400, "progress must be a number")
        job = self.queue.heartbeat(request.path_params["job_id"], str(body.get("worker_id", "")),
                                   progress=progress,
                                   note=str(body["note"]) if body.get("note") else None)
        return JSONResponse({"job": job.public_dict(), "lease_seconds": self.cfg.lease_seconds})

    async def complete(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.worker_token)
        raw = b""
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > self.cfg.max_result_kb * 1024:
                raise ApiError(413, f"result larger than {self.cfg.max_result_kb} KB")
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            raise ApiError(400, "invalid json")
        result = body.get("result")
        if not isinstance(result, dict):
            raise ApiError(400, "result must be an object")
        job = self.queue.complete(request.path_params["job_id"], str(body.get("worker_id", "")), result)
        if not self.cfg.keep_inputs_after_success:
            self._drop_input_if_unused(job.input_path)
        logger.info("job %s succeeded", job.id)
        return JSONResponse({"job": job.public_dict()})

    async def fail(self, request: Request) -> Response:
        _check_bearer(request, self.cfg.worker_token)
        body = await _json_body(request)
        job = self.queue.fail(request.path_params["job_id"], str(body.get("worker_id", "")),
                              str(body.get("error") or "unknown error"),
                              retryable=bool(body.get("retryable", True)))
        logger.warning("job %s failed (status now %s): %s", job.id, job.status, job.error)
        return JSONResponse({"job": job.public_dict()})

    # --------------------------------------------------------- maintenance
    def _drop_input_if_unused(self, path: Optional[str]) -> None:
        if not path:
            return
        # 同一文件可能被多个任务（不同 kind）引用，只有全部结束才删
        active = [j for j in self.queue.list(limit=500)
                  if j.input_path == path and j.status not in TERMINAL]
        if not active:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)

    def maintenance_once(self) -> dict:
        requeued = self.queue.requeue_expired()
        purged = self.queue.purge_finished(self.cfg.job_ttl_hours * 3600)
        referenced = self.queue.referenced_inputs()
        removed = 0
        now = time.time()
        with contextlib.suppress(FileNotFoundError):
            for entry in os.scandir(self.cfg.spool_dir):
                if entry.path in referenced or not entry.is_file(follow_symlinks=False):
                    continue
                # 未被引用的文件（中断的上传、已清理任务的音频）超过 1 小时就删
                with contextlib.suppress(OSError):
                    if now - entry.stat().st_mtime > 3600:
                        os.unlink(entry.path)
                        removed += 1
        if requeued or purged or removed:
            logger.info("maintenance: requeued=%d purged=%d spool_removed=%d",
                        requeued, len(purged), removed)
        return {"requeued": requeued, "purged": len(purged), "spool_removed": removed}

    async def maintenance_loop(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.maintenance_interval_s)
            try:
                await asyncio.to_thread(self.maintenance_once)
            except Exception:  # pragma: no cover
                logger.exception("maintenance failed")


def create_app(cfg: Optional[GatewayConfig] = None, *, run_maintenance: bool = True) -> Starlette:
    cfg = cfg or GatewayConfig.from_env()
    cfg.validate()
    assert_lightweight_process()
    gw = Gateway(cfg)

    def wrap(fn):
        async def handler(request: Request) -> Response:
            try:
                return await fn(request)
            except ApiError as e:
                return _err(e.status, e.message)
            except JobNotFound:
                return _err(404, "job not found")
            except LeaseLost as e:
                return _err(409, str(e))
            except ValueError as e:
                return _err(400, str(e))
        return handler

    routes = [
        Route("/healthz", wrap(gw.healthz), methods=["GET"]),
        Route("/v1/stats", wrap(gw.stats), methods=["GET"]),
        Route("/v1/jobs", wrap(gw.submit), methods=["POST"]),
        Route("/v1/jobs", wrap(gw.list_jobs), methods=["GET"]),
        Route("/v1/jobs/{job_id}", wrap(gw.get_job), methods=["GET"]),
        Route("/v1/jobs/{job_id}/cancel", wrap(gw.cancel), methods=["POST"]),
        Route("/v1/worker/claim", wrap(gw.claim), methods=["POST"]),
        Route("/v1/worker/jobs/{job_id}/input", wrap(gw.download_input), methods=["GET"]),
        Route("/v1/worker/jobs/{job_id}/heartbeat", wrap(gw.heartbeat), methods=["POST"]),
        Route("/v1/worker/jobs/{job_id}/complete", wrap(gw.complete), methods=["POST"]),
        Route("/v1/worker/jobs/{job_id}/fail", wrap(gw.fail), methods=["POST"]),
    ]

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(gw.maintenance_loop()) if run_maintenance else None
        try:
            yield
        finally:
            if task:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.gateway = gw
    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=os.environ.get("MUSIC_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = GatewayConfig.from_env()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, workers=1,
                limit_concurrency=cfg.max_concurrency, timeout_keep_alive=5,
                access_log=False, proxy_headers=True, server_header=False)


if __name__ == "__main__":
    main()
