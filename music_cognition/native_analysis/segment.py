"""Plan analysis windows and cut them into small mono clips with ffmpeg.

Acquisition/format conversion of the *source* belongs to ``music_cognition.acquisition``;
this only cuts already-local files into model-sized clips. The cutter is injectable so
tests and other backends (e.g. a remote compute worker) can replace it.
"""
from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Window:
    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start


def plan_windows(start: float, end: float, max_clip: float, overlap: float = 2.0,
                 min_clip: float = 5.0) -> list[Window]:
    """Split [start, end) into windows of at most ``max_clip`` seconds with a small overlap."""
    if end - start <= 0:
        return []
    if max_clip <= overlap:
        raise ValueError("max_clip must exceed overlap")
    windows: list[Window] = []
    t = start
    while t < end:
        w_end = min(end, t + max_clip)
        if windows and w_end - t < min_clip:
            # fold a tiny tail into the previous window if it still fits, else keep it short
            prev = windows[-1]
            if end - prev.start <= max_clip:
                windows[-1] = Window(prev.start, end)
                break
        windows.append(Window(t, w_end))
        if w_end >= end:
            break
        t = w_end - overlap
    return windows


class Cutter(Protocol):
    async def duration(self, path: str) -> float | None: ...
    async def cut(self, path: str, window: Window, dest: Path) -> Path: ...


class FfmpegCutter:
    """Mono 22.05 kHz 64 kbps mp3: small enough to send inline, plenty for listening."""

    def __init__(self, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe", timeout: float = 60.0):
        self.ffmpeg, self.ffprobe, self.timeout = ffmpeg, ffprobe, timeout

    def available(self) -> bool:
        return bool(shutil.which(self.ffmpeg) and shutil.which(self.ffprobe))

    async def _run(self, *argv: str) -> tuple[int, bytes, bytes]:
        proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE,
                                                    stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), self.timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise
        return proc.returncode or 0, out, err

    async def duration(self, path: str) -> float | None:
        code, out, _ = await self._run(self.ffprobe, "-v", "error", "-show_entries", "format=duration",
                                       "-of", "csv=p=0", path)
        try:
            return float(out.decode().strip()) if code == 0 else None
        except ValueError:
            return None

    async def cut(self, path: str, window: Window, dest: Path) -> Path:
        out = dest / f"seg_{int(window.start * 1000):09d}.mp3"
        code, _, err = await self._run(self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                                       "-ss", f"{window.start:.3f}", "-t", f"{window.seconds:.3f}",
                                       "-i", path, "-vn", "-ac", "1", "-ar", "22050", "-b:a", "64k", str(out))
        if code != 0 or not out.is_file() or out.stat().st_size < 1000:
            raise RuntimeError("ffmpeg cut failed: " + err.decode("utf-8", "replace")[-200:])
        return out
