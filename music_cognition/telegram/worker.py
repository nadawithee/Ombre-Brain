"""The compute-side half: claim a job, fetch the audio, run the analyzer.

Runs anywhere — on the VPS with a low concurrency, or on a stronger machine
that talks to the VPS through :mod:`music_cognition.telegram.queue_api`. Both stores
(:class:`~music_cognition.telegram.jobs.JobStore` and
:class:`~music_cognition.telegram.remote.RemoteJobStore`) expose the same five worker
methods: ``claim``, ``heartbeat``, ``complete``, ``fail`` and (for remote)
``fetch_audio``.

The analyzer is pluggable (``OMCE_ANALYZER=package.module:callable``) so the
audio model can be replaced without touching the queue. Contract::

    async def analyze(audio_path: Path, job: dict, progress: Progress) -> dict | AnalysisResult

``progress(pct, stage, detail="")`` reports to the user and extends the lease;
it raises :class:`~music_cognition.telegram.jobs.LeaseLost` when the user cancelled, so
the analyzer stops at its next checkpoint.
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import os
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

import httpx

from .jobs import LeaseLost
from .schema import AnalysisResult

log = logging.getLogger("omce.worker")

Progress = Callable[..., Awaitable[None]]
Analyzer = Callable[[Path, dict[str, Any], Progress], Awaitable[Any]]


class PermanentError(Exception):
    """Do not retry (unsupported file, too large, analyzer rejected input)."""


class AudioFetcher(Protocol):
    async def fetch(self, job: dict[str, Any], dest_dir: Path) -> Path: ...


class TelegramFetcher:
    """Downloads directly from the Bot API. Needs the bot token, so use it only
    when the worker runs on the same trusted host as the bot."""

    def __init__(self, token: str, *, api_base: str = "https://api.telegram.org",
                 client: httpx.AsyncClient | None = None, max_bytes: int = 20 * 1024 * 1024):
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=15))
        self.max_bytes = max_bytes

    async def fetch(self, job: dict[str, Any], dest_dir: Path) -> Path:
        r = await self.client.get(f"{self.api_base}/bot{self.token}/getFile", params={"file_id": job["file_id"]})
        data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if r.status_code == 400 or not data.get("ok", r.is_success):
            desc = data.get("description", r.text[:200])
            if "too big" in desc.lower():
                raise PermanentError("文件超过 Telegram Bot API 的 20MB 下载上限")
            if r.status_code < 500:
                raise PermanentError(f"Telegram getFile 失败：{desc}")
            r.raise_for_status()
        file_path = data["result"]["file_path"]
        dest = dest_dir / _safe_name(job, file_path)
        await _stream_to(self.client, f"{self.api_base}/file/bot{self.token}/{file_path}", dest, self.max_bytes)
        return dest


def _safe_name(job: dict[str, Any], fallback_path: str = "") -> str:
    name = job.get("file_name") or Path(fallback_path).name or f"job{job['id']}.bin"
    keep = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)
    while ".." in keep:
        keep = keep.replace("..", "_")
    keep = keep[-120:]
    return f"{job['id']}_{keep or 'audio'}"


async def _stream_to(client: httpx.AsyncClient, url: str, dest: Path, max_bytes: int,
                     headers: dict[str, str] | None = None) -> None:
    size = 0
    async with client.stream("GET", url, headers=headers) as resp:
        if resp.status_code in (400, 403, 404, 413):
            raise PermanentError(f"下载失败 HTTP {resp.status_code}")
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            async for chunk in resp.aiter_bytes(64 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise PermanentError("音频文件过大")
                fh.write(chunk)
    if size == 0:
        raise PermanentError("下载到的文件是空的")


# ------------------------------------------------------------------ analyzer
async def ffprobe_analyzer(audio_path: Path, job: dict[str, Any], progress: Progress) -> dict[str, Any]:
    """Fallback analyzer: container metadata only, all of it *detected*.

    Lets the whole Telegram → queue → worker → Telegram loop run end to end
    before the feature-extraction and model modules are plugged in."""
    await progress(30, "features", "读取音频元数据")
    if not shutil.which("ffprobe"):
        raise PermanentError("worker 上没有安装 ffprobe")
    proc = await asyncio.create_subprocess_exec(
        "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(audio_path),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise PermanentError(f"无法识别的音频格式：{err.decode(errors='replace')[:200]}")
    import json

    info = json.loads(out or b"{}")
    fmt = info.get("format", {})
    stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    if not stream:
        raise PermanentError("文件里没有音频轨")
    duration = float(fmt.get("duration") or stream.get("duration") or 0) or None
    src = "ffprobe"
    detected = [
        {"label": "时长", "value": f"{duration:.1f} 秒" if duration else "未知", "source": src},
        {"label": "编码", "value": stream.get("codec_long_name") or stream.get("codec_name", "?"), "source": src},
        {"label": "采样率", "value": f"{stream.get('sample_rate', '?')} Hz", "source": src},
        {"label": "声道", "value": str(stream.get("channels", "?")), "source": src},
    ]
    if fmt.get("bit_rate"):
        detected.append({"label": "码率", "value": f"{int(fmt['bit_rate']) // 1000} kbps", "source": src})
    await progress(90, "render")
    return {
        "detected": detected,
        "warnings": ["目前只接入了基础元数据分析；音乐特征、模型聆听和审美模块接入后会显示更多内容。"],
        "meta": {"duration": duration, "models": [src]},
    }


def load_analyzer(spec: str | None) -> Analyzer:
    if not spec:
        return ffprobe_analyzer
    module, _, attr = spec.partition(":")
    fn = getattr(importlib.import_module(module), attr or "analyze")
    return fn


# -------------------------------------------------------------------- loop
class Worker:
    def __init__(
        self,
        store: Any,
        fetcher: AudioFetcher,
        analyzer: Analyzer = ffprobe_analyzer,
        *,
        worker_id: str | None = None,
        work_dir: str | Path | None = None,
        job_timeout: float = 30 * 60,
        idle_sleep: float = 3.0,
        heartbeat_interval: float = 30.0,
    ):
        self.store = store
        self.fetcher = fetcher
        self.analyzer = analyzer
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
        self.work_dir = Path(work_dir or tempfile.gettempdir()) / "omce-jobs"
        self.job_timeout = job_timeout
        self.idle_sleep = idle_sleep
        self.heartbeat_interval = heartbeat_interval
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def _call(self, fn, *args, **kwargs):
        res = fn(*args, **kwargs)
        return await res if asyncio.iscoroutine(res) else res

    async def run(self) -> None:
        log.info("worker %s started", self.worker_id)
        while not self._stop.is_set():
            try:
                did = await self.run_once()
            except Exception:
                log.exception("worker iteration failed")
                did = False
            if not did:
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.idle_sleep)
                except asyncio.TimeoutError:
                    pass

    async def run_once(self) -> bool:
        job = await self._call(self.store.claim, self.worker_id)
        if job is None:
            return False
        await self.process(job)
        return True

    async def process(self, job: dict[str, Any]) -> None:
        jid = job["id"]
        job_dir = self.work_dir / str(jid)
        job_dir.mkdir(parents=True, exist_ok=True)

        async def progress(pct: float, stage: str, detail: str = "") -> None:
            await self._call(self.store.heartbeat, jid, self.worker_id, progress=pct, stage=stage, detail=detail)

        async def keepalive() -> None:
            # Extends the lease even when the analyzer is silent for a while.
            while True:
                await asyncio.sleep(self.heartbeat_interval)
                await self._call(self.store.heartbeat, jid, self.worker_id)

        hb = asyncio.create_task(keepalive())
        try:
            await progress(5, "download", "从 Telegram 取文件")
            audio = await self.fetcher.fetch(job, job_dir)
            await progress(15, "convert")
            run = asyncio.ensure_future(self.analyzer(audio, job, progress))
            # A cancel raised by keepalive must stop the analyzer too.
            done, _ = await asyncio.wait({run, hb}, timeout=self.job_timeout, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                run.cancel()
                raise TimeoutError(f"分析超过 {self.job_timeout / 60:.0f} 分钟，已中止")
            if hb in done and run not in done:
                run.cancel()
                hb.result()  # re-raise LeaseLost / store error
            raw = run.result()
            result = AnalysisResult.from_dict(raw).to_dict()
            await self._call(self.store.complete, jid, self.worker_id, result)
            log.info("job #%s done", jid)
        except LeaseLost:
            log.info("job #%s cancelled or lease lost; dropping", jid)
        except PermanentError as exc:
            await self._safe_fail(jid, str(exc), retryable=False)
        except (httpx.TransportError, httpx.HTTPStatusError, TimeoutError, OSError) as exc:
            await self._safe_fail(jid, f"{type(exc).__name__}: {exc}", retryable=True)
        except Exception as exc:  # analyzer bug or bad output: retry, attempts are bounded
            log.exception("job #%s failed", jid)
            await self._safe_fail(jid, f"{type(exc).__name__}: {exc}", retryable=True)
        finally:
            hb.cancel()
            shutil.rmtree(job_dir, ignore_errors=True)

    async def _safe_fail(self, jid: int, error: str, *, retryable: bool) -> None:
        try:
            status = await self._call(self.store.fail, jid, self.worker_id, error, retryable=retryable)
            log.warning("job #%s failed (%s): %s", jid, status, error)
        except LeaseLost:
            pass
