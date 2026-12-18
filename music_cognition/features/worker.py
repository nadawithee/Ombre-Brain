"""Run extraction in a child process so a crash, hang or OOM never takes
down the caller (Telegram bot, queue consumer, MCP server)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from typing import Optional

from .config import FeatureConfig


class FeatureWorkerError(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind  # "timeout" | "oom_or_killed" | "decode" | "crash"


def run_isolated(path: str, cfg: Optional[FeatureConfig] = None, timeout_s: float = 600,
                 memory_limit_mb: Optional[int] = None) -> dict:
    """Analyse ``path`` in a subprocess and return the report dict.

    ``memory_limit_mb`` sets RLIMIT_AS in the child (POSIX only); numpy/BLAS
    reserve virtual memory up front, so keep it generous (>= 1500).
    """
    cfg = cfg or FeatureConfig()
    cmd = [sys.executable, "-m", "music_cognition.features", "analyze", path,
           "--config-json", json.dumps(asdict(cfg)), "--compact"]
    preexec = None
    if memory_limit_mb and os.name == "posix":
        def preexec():  # pragma: no cover - runs in child
            import resource
            lim = int(memory_limit_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    env = dict(os.environ)
    # Keep BLAS from spawning one thread per core on a shared box.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env.setdefault(var, "1")
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                              env=env, preexec_fn=preexec)
    except subprocess.TimeoutExpired as exc:
        raise FeatureWorkerError("timeout", f"analysis exceeded {timeout_s}s") from exc
    if proc.returncode == 0:
        return json.loads(proc.stdout)
    err = (proc.stderr or "").strip().splitlines()
    tail = err[-1] if err else f"exit code {proc.returncode}"
    if proc.returncode == 3:
        raise FeatureWorkerError("decode", tail)
    if proc.returncode < 0 or "MemoryError" in (proc.stderr or ""):
        raise FeatureWorkerError("oom_or_killed", tail)
    raise FeatureWorkerError("crash", tail)
