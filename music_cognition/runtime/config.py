"""
环境变量配置。所有变量以 ``MUSIC_`` 开头，完整说明见 deploy/music/README.md。
"""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是整数，收到 {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} 必须是数字，收到 {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _env_list(name: str, default: str) -> list[str]:
    raw = os.environ.get(name, default)
    return [p.strip() for p in raw.split(",") if p.strip()]


@dataclass
class GatewayConfig:
    data_dir: str = "/data/music"
    host: str = "0.0.0.0"
    port: int = 8100
    # 客户端（Telegram bot / Ombre Brain MCP）提交任务用的令牌
    api_token: str = ""
    # 远端 worker 领取任务用的令牌（与 api_token 分开，泄露一个不影响另一个）
    worker_token: str = ""
    lease_seconds: int = 300
    max_attempts: int = 3
    max_upload_mb: int = 25
    # 暂存区总上限，超过后拒绝新上传（保护 VPS 小磁盘）
    spool_max_mb: int = 512
    # 已结束任务及其音频的保留时长
    job_ttl_hours: int = 72
    max_result_kb: int = 1024
    # 单个 uvicorn 进程能同时处理的连接数
    max_concurrency: int = 32
    # 网关自身的内存软上限：超过后拒绝新的上传（返回 503），避免 OOM
    memory_soft_limit_mb: int = 0
    maintenance_interval_s: int = 30
    # 任务成功后立即删除暂存音频（VPS 磁盘小，默认删；缓存由 worker 侧负责）
    keep_inputs_after_success: bool = False

    @property
    def db_path(self) -> str:
        return os.path.join(self.data_dir, "queue.sqlite3")

    @property
    def spool_dir(self) -> str:
        return os.path.join(self.data_dir, "spool")

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        return cls(
            data_dir=os.environ.get("MUSIC_DATA_DIR", cls.data_dir),
            host=os.environ.get("MUSIC_GATEWAY_HOST", cls.host),
            port=_env_int("MUSIC_GATEWAY_PORT", cls.port),
            api_token=os.environ.get("MUSIC_API_TOKEN", ""),
            worker_token=os.environ.get("MUSIC_WORKER_TOKEN", ""),
            lease_seconds=_env_int("MUSIC_LEASE_SECONDS", cls.lease_seconds),
            max_attempts=_env_int("MUSIC_MAX_ATTEMPTS", cls.max_attempts),
            max_upload_mb=_env_int("MUSIC_MAX_UPLOAD_MB", cls.max_upload_mb),
            spool_max_mb=_env_int("MUSIC_SPOOL_MAX_MB", cls.spool_max_mb),
            job_ttl_hours=_env_int("MUSIC_JOB_TTL_HOURS", cls.job_ttl_hours),
            max_result_kb=_env_int("MUSIC_MAX_RESULT_KB", cls.max_result_kb),
            max_concurrency=_env_int("MUSIC_MAX_CONCURRENCY", cls.max_concurrency),
            memory_soft_limit_mb=_env_int("MUSIC_GATEWAY_MEMORY_SOFT_LIMIT_MB", 0),
            maintenance_interval_s=_env_int("MUSIC_MAINTENANCE_INTERVAL_S", 30),
            keep_inputs_after_success=_env_bool("MUSIC_KEEP_INPUTS_AFTER_SUCCESS", False),
        )

    def validate(self) -> None:
        if not self.api_token or not self.worker_token:
            raise ValueError("必须同时设置 MUSIC_API_TOKEN 与 MUSIC_WORKER_TOKEN")
        if self.api_token == self.worker_token:
            raise ValueError("MUSIC_API_TOKEN 与 MUSIC_WORKER_TOKEN 不能相同")
        if len(self.worker_token) < 24 or len(self.api_token) < 24:
            raise ValueError("令牌长度至少 24 个字符（建议 `openssl rand -hex 32`）")


@dataclass
class WorkerConfig:
    gateway_url: str = "http://localhost:8100"
    worker_token: str = ""
    worker_id: str = field(default_factory=lambda: f"{socket.gethostname()}-{os.getpid()}")
    kinds: list[str] = field(default_factory=lambda: ["*"])
    # "模块:函数"，由音频分析线程提供；默认是只做文件探测的轻量 handler
    handler: str = "music_cognition.runtime.handlers:probe"
    work_dir: str = "/tmp/music-worker"
    poll_interval_s: float = 5.0
    max_poll_interval_s: float = 60.0
    heartbeat_interval_s: float = 30.0
    # 每个任务在独立子进程中运行，跑完即退出，彻底释放 librosa/模型占用的内存
    isolate: bool = True
    # 任务硬超时（秒），超时杀掉子进程并标记可重试失败
    job_timeout_s: int = 1800
    # 领取新任务前要求的最小可用内存（MB）；不足时暂停领取
    min_free_memory_mb: int = 768
    request_timeout_s: float = 60.0
    once: bool = False

    @classmethod
    def from_env(cls) -> "WorkerConfig":
        d = cls()
        return cls(
            gateway_url=os.environ.get("MUSIC_GATEWAY_URL", d.gateway_url).rstrip("/"),
            worker_token=os.environ.get("MUSIC_WORKER_TOKEN", ""),
            # 始终追加主机名和 pid：同一 ID 多开（--scale）时租约也不会串
            worker_id=(f"{os.environ['MUSIC_WORKER_ID']}:{d.worker_id}"
                       if os.environ.get("MUSIC_WORKER_ID") else d.worker_id),
            kinds=_env_list("MUSIC_WORKER_KINDS", "*"),
            handler=os.environ.get("MUSIC_WORKER_HANDLER", d.handler),
            work_dir=os.environ.get("MUSIC_WORKER_DIR", d.work_dir),
            poll_interval_s=_env_float("MUSIC_POLL_INTERVAL_S", d.poll_interval_s),
            max_poll_interval_s=_env_float("MUSIC_MAX_POLL_INTERVAL_S", d.max_poll_interval_s),
            heartbeat_interval_s=_env_float("MUSIC_HEARTBEAT_INTERVAL_S", d.heartbeat_interval_s),
            isolate=_env_bool("MUSIC_WORKER_ISOLATE", True),
            job_timeout_s=_env_int("MUSIC_JOB_TIMEOUT_S", d.job_timeout_s),
            min_free_memory_mb=_env_int("MUSIC_MIN_FREE_MEMORY_MB", d.min_free_memory_mb),
            request_timeout_s=_env_float("MUSIC_REQUEST_TIMEOUT_S", d.request_timeout_s),
            once=_env_bool("MUSIC_WORKER_ONCE", False),
        )
