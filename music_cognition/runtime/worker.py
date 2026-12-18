"""
拉取式计算 worker
=================

跑在有算力的机器上（家里的 Windows/Mac/Linux、临时云主机、第二台 VPS），
**只发出站 HTTPS 请求**到 VPS 网关，不需要开放任何端口，NAT 后面也能用。

每个任务默认在独立子进程（spawn）里执行，跑完子进程退出：
librosa / essentia / ONNX 模型占用的内存随之全部归还给系统，
不会像常驻进程那样越跑越胖；子进程被 OOM kill 也只影响当前任务，
任务会被标记为可重试失败。

用法：
    MUSIC_GATEWAY_URL=https://music.example.com MUSIC_WORKER_TOKEN=... \\
    MUSIC_WORKER_HANDLER=music_cognition.features:handle \\
    python -m music_cognition.runtime.worker
"""

from __future__ import annotations

import importlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import signal
import tempfile
import threading
import time
import traceback
from typing import Callable, Optional

import httpx

from .config import WorkerConfig
from .resources import MemoryPressure, ensure_available

logger = logging.getLogger("music_cognition.runtime.worker")


def load_handler(spec: str) -> Callable:
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"handler 格式应为 'package.module:function'，收到 {spec!r}")
    fn = getattr(importlib.import_module(module_name), attr)
    if not callable(fn):
        raise TypeError(f"{spec} 不是可调用对象")
    return fn


def _write_json_atomic(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def run_handler_to_files(handler_spec: str, job: dict, input_path: Optional[str],
                         progress_path: str, result_path: str) -> None:
    """在子进程（或线程）中执行 handler，结果/进度都写文件，跨进程无需共享内存。"""
    from .handlers import PermanentJobError

    def report(progress: float, note: str = "") -> None:
        _write_json_atomic(progress_path, {"progress": float(progress), "note": str(note)[:300]})

    try:
        handler = load_handler(handler_spec)
        result = handler(job, input_path, report)
        if not isinstance(result, dict):
            raise TypeError(f"handler 必须返回 dict，实际是 {type(result).__name__}")
        json.dumps(result)  # 提前暴露不可序列化的问题
        _write_json_atomic(result_path, {"ok": True, "result": result})
    except PermanentJobError as e:
        _write_json_atomic(result_path, {"ok": False, "permanent": True, "error": str(e)})
    except BaseException as e:  # noqa: BLE001 - 需要兜住一切错误回报给网关
        _write_json_atomic(result_path, {
            "ok": False, "permanent": False,
            "error": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"})


class GatewayClient:
    def __init__(self, cfg: WorkerConfig, transport: Optional[httpx.BaseTransport] = None):
        self.cfg = cfg
        self.http = httpx.Client(
            base_url=cfg.gateway_url, timeout=cfg.request_timeout_s, transport=transport,
            headers={"Authorization": f"Bearer {cfg.worker_token}",
                     "X-Worker-Id": cfg.worker_id})

    def close(self) -> None:
        self.http.close()

    def claim(self) -> Optional[dict]:
        r = self.http.post("/v1/worker/claim",
                           json={"worker_id": self.cfg.worker_id, "kinds": self.cfg.kinds})
        if r.status_code == 204:
            return None
        r.raise_for_status()
        return r.json()["job"]

    def download(self, job_id: str, dest: str) -> None:
        with self.http.stream("GET", f"/v1/worker/jobs/{job_id}/input") as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(64 * 1024):
                    f.write(chunk)

    def heartbeat(self, job_id: str, progress: Optional[float], note: Optional[str]) -> bool:
        """返回 False 表示租约已丢失（409），应立刻放弃该任务。"""
        r = self.http.post(f"/v1/worker/jobs/{job_id}/heartbeat",
                           json={"worker_id": self.cfg.worker_id, "progress": progress, "note": note})
        if r.status_code == 409:
            return False
        r.raise_for_status()
        return True

    def complete(self, job_id: str, result: dict) -> None:
        r = self.http.post(f"/v1/worker/jobs/{job_id}/complete",
                           json={"worker_id": self.cfg.worker_id, "result": result})
        if r.status_code != 409:
            r.raise_for_status()

    def fail(self, job_id: str, error: str, retryable: bool) -> None:
        r = self.http.post(f"/v1/worker/jobs/{job_id}/fail",
                           json={"worker_id": self.cfg.worker_id, "error": error[:4000],
                                 "retryable": retryable})
        if r.status_code != 409:
            r.raise_for_status()


class Worker:
    def __init__(self, cfg: WorkerConfig, client: Optional[GatewayClient] = None):
        if not cfg.worker_token:
            raise ValueError("必须设置 MUSIC_WORKER_TOKEN")
        self.cfg = cfg
        self.client = client or GatewayClient(cfg)
        self.stop = threading.Event()
        os.makedirs(cfg.work_dir, exist_ok=True)
        load_handler(cfg.handler)  # 启动即校验 handler 可导入（隔离模式下子进程会再导入一次）

    # ----------------------------------------------------------- lifecycle
    def install_signal_handlers(self) -> None:
        def _stop(signum, _frame):
            logger.info("received signal %s, finishing up", signum)
            self.stop.set()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _stop)
            except (ValueError, OSError):  # 非主线程 / Windows 部分信号
                pass

    def run(self) -> None:
        delay = self.cfg.poll_interval_s
        while not self.stop.is_set():
            try:
                ensure_available(self.cfg.min_free_memory_mb)
            except MemoryPressure as e:
                logger.warning("暂停领取任务：%s", e)
                self.stop.wait(self.cfg.max_poll_interval_s)
                continue
            try:
                job = self.client.claim()
            except httpx.HTTPError as e:
                logger.warning("claim failed: %s", e)
                job = None
                delay = min(delay * 2, self.cfg.max_poll_interval_s)
                self.stop.wait(delay)
                continue
            if job is None:
                if self.cfg.once:
                    return
                self.stop.wait(delay)
                delay = min(delay * 1.5, self.cfg.max_poll_interval_s)
                continue
            delay = self.cfg.poll_interval_s
            self.process(job)
            if self.cfg.once:
                return

    # ------------------------------------------------------------- one job
    def process(self, job: dict) -> str:
        """处理单个任务，返回最终动作：complete / fail / retry / lost。"""
        job_id = job["id"]
        job_dir = tempfile.mkdtemp(prefix=f"job-{job_id[:8]}-", dir=self.cfg.work_dir)
        try:
            input_path = None
            if job.get("has_input"):
                ext = os.path.splitext(job.get("input_name") or "")[1][:10]
                input_path = os.path.join(job_dir, "input" + ext)
                self.client.download(job_id, input_path)
            progress_path = os.path.join(job_dir, "progress.json")
            result_path = os.path.join(job_dir, "result.json")
            outcome = self._run_and_watch(job, input_path, progress_path, result_path)
            return self._report(job_id, outcome)
        except httpx.HTTPError as e:
            logger.warning("job %s: gateway error %s", job_id, e)
            try:
                self.client.fail(job_id, f"worker transport error: {e}", retryable=True)
            except httpx.HTTPError:
                pass  # 网关不可达：租约过期后会自动回队
            return "retry"
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    def _run_and_watch(self, job: dict, input_path: Optional[str], progress_path: str,
                       result_path: str) -> dict:
        args = (self.cfg.handler, job, input_path, progress_path, result_path)
        if self.cfg.isolate:
            ctx = mp.get_context("spawn")
            proc = ctx.Process(target=run_handler_to_files, args=args, daemon=True)
        else:
            proc = threading.Thread(target=run_handler_to_files, args=args, daemon=True)
        proc.start()
        started = time.monotonic()
        last_hb = 0.0
        last_progress: Optional[dict] = None
        while True:
            proc.join(timeout=0.5)
            if not proc.is_alive():
                break
            now = time.monotonic()
            if self.stop.is_set():
                self._kill(proc)
                return {"ok": False, "permanent": False, "error": "worker shutting down"}
            if now - started > self.cfg.job_timeout_s:
                self._kill(proc)
                return {"ok": False, "permanent": False,
                        "error": f"timeout after {self.cfg.job_timeout_s}s"}
            prog = _read_json(progress_path)
            if now - last_hb >= self.cfg.heartbeat_interval_s or (prog and prog != last_progress
                                                                  and now - last_hb >= 2):
                last_hb = now
                last_progress = prog
                try:
                    alive = self.client.heartbeat(job["id"], prog and prog.get("progress"),
                                                  prog and prog.get("note"))
                except httpx.HTTPError as e:
                    logger.warning("heartbeat failed: %s", e)
                    alive = True  # 暂时断网：继续算，租约内恢复即可
                if not alive:
                    self._kill(proc)
                    return {"ok": False, "lost": True, "error": "lease lost"}
        outcome = _read_json(result_path)
        if outcome is None:
            code = getattr(proc, "exitcode", None)
            return {"ok": False, "permanent": False,
                    "error": f"handler process exited without result (exitcode={code}; "
                             "常见原因：内存不足被 OOM kill)"}
        return outcome

    @staticmethod
    def _kill(proc) -> None:
        if isinstance(proc, threading.Thread):
            return  # 线程无法强杀；非隔离模式仅用于开发调试
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)

    def _report(self, job_id: str, outcome: dict) -> str:
        if outcome.get("lost"):
            logger.warning("job %s: lease lost, dropped", job_id)
            return "lost"
        if outcome.get("ok"):
            self.client.complete(job_id, outcome["result"])
            logger.info("job %s done", job_id)
            return "complete"
        retryable = not outcome.get("permanent", False)
        self.client.fail(job_id, outcome.get("error", "unknown"), retryable=retryable)
        logger.warning("job %s failed (retryable=%s): %s", job_id, retryable,
                       outcome.get("error", "")[:200])
        return "retry" if retryable else "fail"


def main() -> None:
    logging.basicConfig(level=os.environ.get("MUSIC_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = WorkerConfig.from_env()
    worker = Worker(cfg)
    worker.install_signal_handlers()
    logger.info("worker %s polling %s (kinds=%s, handler=%s, isolate=%s)",
                cfg.worker_id, cfg.gateway_url, cfg.kinds, cfg.handler, cfg.isolate)
    try:
        worker.run()
    finally:
        worker.client.close()


if __name__ == "__main__":
    main()
