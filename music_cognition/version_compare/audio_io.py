"""
Minimal audio loading for the version comparison engine.
版本比较引擎的最小音频加载层。

Acquisition, download, caching and format conversion belong to the
acquisition module (thread 1). This file only turns *a local file* into a
mono float32 array, so the engine stays runnable on its own:

  * .wav  -> stdlib ``wave`` (no extra dependency)
  * other -> ``ffmpeg`` subprocess (decodes + resamples + downmixes)

Memory: one mono float32 track at 22.05 kHz costs ~5.3 MB per minute.
``max_duration_s`` caps it so a bad upload cannot exhaust a small VPS.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_SR = 22050
DEFAULT_MAX_DURATION_S = 20 * 60


class AudioLoadError(RuntimeError):
    pass


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resample_linear(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Cheap linear resampler. Good enough for chroma/loudness analysis;
    use ffmpeg for anything that needs to be heard."""
    if sr_in == sr_out or len(y) == 0:
        return y.astype(np.float32, copy=False)
    n_out = int(round(len(y) * sr_out / sr_in))
    x_old = np.arange(len(y), dtype=np.float64) / sr_in
    x_new = np.arange(n_out, dtype=np.float64) / sr_out
    return np.interp(x_new, x_old, y).astype(np.float32)


def _load_wav(path: Path, sr: int, max_duration_s: float) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        width = wf.getsampwidth()
        sr_in = wf.getframerate()
        n_frames = min(wf.getnframes(), int(max_duration_s * sr_in))
        raw = wf.readframes(n_frames)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise AudioLoadError(f"unsupported wav sample width {width}")
    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)
    return resample_linear(data, sr_in, sr)


def _load_ffmpeg(path: Path, sr: int, max_duration_s: float) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioLoadError("ffmpeg not found; install it or pass a .wav file")
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-i", str(path),
        "-t", str(max_duration_s), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise AudioLoadError(proc.stderr.decode("utf-8", "replace")[-500:])
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(
    path: str | Path,
    sr: int = DEFAULT_SR,
    max_duration_s: Optional[float] = DEFAULT_MAX_DURATION_S,
) -> np.ndarray:
    """Load ``path`` as mono float32 at ``sr``."""
    p = Path(path)
    if not p.is_file():
        raise AudioLoadError(f"no such file: {p}")
    max_d = float(max_duration_s or 10 ** 6)
    if p.suffix.lower() == ".wav":
        try:
            y = _load_wav(p, sr, max_d)
        except (wave.Error, AudioLoadError):
            y = _load_ffmpeg(p, sr, max_d)   # e.g. float / extensible wav
    else:
        y = _load_ffmpeg(p, sr, max_d)
    if y.size == 0:
        raise AudioLoadError(f"decoded zero samples from {p}")
    return y
