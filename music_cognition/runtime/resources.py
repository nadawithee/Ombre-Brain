"""
内存探测与护栏
==============

- 优先读 cgroup（容器 mem_limit），其次 /proc/meminfo，最后放弃（返回 None）。
- 只用标准库，网关和 worker 都能用；Windows 上运行 worker 时自动降级为「未知」。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, asdict
from typing import Optional

# 这些模块一旦出现在网关进程里，就说明有人把重计算塞进了 VPS
HEAVY_MODULES = (
    "librosa", "essentia", "torch", "tensorflow", "jax", "numba",
    "transformers", "onnxruntime", "basic_pitch", "whale_listen", "scipy", "sklearn", "madmom", "demucs",
)

_UNLIMITED = 1 << 60


def _read(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="ascii") as f:
            return f.read().strip()
    except (OSError, UnicodeDecodeError):
        return None


def _parse_int(raw: Optional[str]) -> Optional[int]:
    if raw is None or raw == "max":
        return None
    try:
        v = int(raw)
    except ValueError:
        return None
    return None if v >= _UNLIMITED else v


def cgroup_memory_limit_bytes(root: str = "/sys/fs/cgroup") -> Optional[int]:
    """容器内存上限；没有限制时返回 None。"""
    v2 = _parse_int(_read(os.path.join(root, "memory.max")))
    if v2 is not None:
        return v2
    return _parse_int(_read(os.path.join(root, "memory", "memory.limit_in_bytes")))


def cgroup_memory_usage_bytes(root: str = "/sys/fs/cgroup") -> Optional[int]:
    v2 = _parse_int(_read(os.path.join(root, "memory.current")))
    if v2 is not None:
        return v2
    return _parse_int(_read(os.path.join(root, "memory", "memory.usage_in_bytes")))


def meminfo(path: str = "/proc/meminfo") -> dict[str, int]:
    """返回 /proc/meminfo 中的字段（字节）。"""
    raw = _read(path)
    out: dict[str, int] = {}
    if not raw:
        return out
    for line in raw.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            mult = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
            out[key.strip()] = int(parts[0]) * mult
    return out


def process_rss_bytes(path: str = "/proc/self/status") -> Optional[int]:
    raw = _read(path)
    if raw:
        for line in raw.splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    try:  # macOS / 其它 Unix 兜底
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024
    except Exception:
        return None


@dataclass
class MemorySnapshot:
    limit_bytes: Optional[int]
    used_bytes: Optional[int]
    available_bytes: Optional[int]
    process_rss_bytes: Optional[int]

    def as_mb(self) -> dict[str, Optional[float]]:
        return {k: (round(v / 1048576, 1) if v is not None else None)
                for k, v in asdict(self).items()}


def snapshot(cgroup_root: str = "/sys/fs/cgroup", meminfo_path: str = "/proc/meminfo",
             status_path: str = "/proc/self/status") -> MemorySnapshot:
    limit = cgroup_memory_limit_bytes(cgroup_root)
    used = cgroup_memory_usage_bytes(cgroup_root)
    mi = meminfo(meminfo_path)
    host_avail = mi.get("MemAvailable")
    if limit is not None and used is not None:
        avail = max(0, limit - used)
        if host_avail is not None:
            avail = min(avail, host_avail)
    else:
        avail = host_avail
        if limit is None and mi.get("MemTotal") and host_avail is not None:
            used = mi["MemTotal"] - host_avail
            limit = mi["MemTotal"]
    return MemorySnapshot(limit, used, avail, process_rss_bytes(status_path))


class MemoryPressure(RuntimeError):
    pass


def ensure_available(required_mb: int, snap: Optional[MemorySnapshot] = None) -> None:
    """可用内存不足 required_mb 时抛 MemoryPressure；无法探测时放行。"""
    if required_mb <= 0:
        return
    snap = snap or snapshot()
    if snap.available_bytes is None:
        return
    if snap.available_bytes < required_mb * 1048576:
        raise MemoryPressure(
            f"可用内存 {snap.available_bytes // 1048576} MB < 需要的 {required_mb} MB")


def loaded_heavy_modules() -> list[str]:
    return sorted(m for m in HEAVY_MODULES if m in sys.modules)


def assert_lightweight_process() -> None:
    """网关启动时调用：发现重依赖就拒绝启动，防止把 VPS 拖垮。"""
    heavy = loaded_heavy_modules()
    if heavy:
        raise RuntimeError(
            "网关进程加载了计算密集依赖 " + ", ".join(heavy)
            + "；这些应该只在 worker 里使用（见 deploy/music/README.md）")
