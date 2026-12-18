"""
Worker handler 约定
===================

handler 签名::

    def handler(job: dict, input_path: str | None, report: Callable[[float, str], None]) -> dict

- ``job``         : 网关返回的任务（public_dict），含 kind / payload。
- ``input_path``  : 已下载到 worker 本地的音频（无输入时为 None）。
- ``report``      : 上报进度 report(0.0~1.0, "说明")，会随心跳发回网关 → Telegram 进度条。
- 返回值          : JSON 可序列化 dict，建议按三层组织，严格区分来源：

      {
        "detected": {...},   # 实际测量（librosa/essentia/指纹），可复现
        "inferred": {...},   # 模型推断（原生音频理解模型），附置信度与时间戳证据
        "opinion":  {...},   # 主观审美评价（AI 独立审美系统）
      }

- 抛 ``PermanentJobError`` 表示重试也没用（文件损坏、格式不支持），任务直接失败；
  其它异常视为可重试。

真正的分析 handler 由 music_cognition 其它子模块提供，部署时用
``MUSIC_WORKER_HANDLER=music_cognition.xxx:handle`` 注入。本文件里的 ``probe``
只做文件层面的探测，用来在没有重依赖的环境里验证整条链路。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from typing import Callable, Optional


class PermanentJobError(Exception):
    """不可重试的失败。"""


Report = Callable[[float, str], None]


def probe(job: dict, input_path: Optional[str], report: Report) -> dict:
    report(0.1, "probing input")
    detected: dict = {"has_input": bool(input_path)}
    if input_path:
        h = hashlib.sha256()
        with open(input_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        detected["bytes"] = os.path.getsize(input_path)
        detected["sha256"] = h.hexdigest()
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            report(0.5, "running ffprobe")
            proc = subprocess.run(
                [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                 input_path], capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                raise PermanentJobError(f"ffprobe 无法解析输入: {proc.stderr.strip()[:300]}")
            info = json.loads(proc.stdout or "{}")
            fmt = info.get("format", {})
            audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
            detected.update({
                "format": fmt.get("format_name"),
                "duration_s": float(fmt["duration"]) if fmt.get("duration") else None,
                "codec": audio.get("codec_name"),
                "sample_rate": int(audio["sample_rate"]) if audio.get("sample_rate") else None,
                "channels": audio.get("channels"),
            })
    report(1.0, "done")
    return {"detected": detected, "inferred": {}, "opinion": {},
            "meta": {"handler": "probe", "kind": job.get("kind")}}


def sleep_for_test(job: dict, input_path: Optional[str], report: Report) -> dict:
    """测试用：按 payload.seconds 睡眠，模拟长任务。"""
    import time
    seconds = float(job.get("payload", {}).get("seconds", 1))
    steps = max(1, int(seconds * 4))
    for i in range(steps):
        time.sleep(seconds / steps)
        report((i + 1) / steps, f"step {i + 1}/{steps}")
    if job.get("payload", {}).get("fail") == "permanent":
        raise PermanentJobError("asked to fail")
    if job.get("payload", {}).get("fail") == "retry":
        raise RuntimeError("transient failure")
    return {"detected": {"slept_s": seconds}, "inferred": {}, "opinion": {}}
