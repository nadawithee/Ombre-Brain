# ============================================================
# music_memory.audio_io — decode audio to a canonical PCM stream
# 音频解码：统一转换为 11025 Hz 单声道 PCM，供指纹与描述子使用
#
# Uses the ffmpeg CLI (streamed through a pipe, never loads the original
# container into Python). Falls back to the stdlib ``wave`` module for plain
# PCM WAV when ffmpeg is unavailable.
# 优先使用 ffmpeg 管道解码；没有 ffmpeg 时仅支持 PCM WAV。
# ============================================================

from __future__ import annotations

import hashlib
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

# Canonical analysis rate. Low enough to keep memory small on a VPS,
# high enough for landmark fingerprints (content up to ~5.5 kHz).
# 统一分析采样率：低内存友好，足以覆盖指纹所需频段。
CANONICAL_SR = 11025


class AudioDecodeError(RuntimeError):
    """Raised when an audio file cannot be decoded. 音频无法解码时抛出。"""


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of the raw file bytes (container-level identity)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pcm_sha256(samples: np.ndarray) -> str:
    """
    SHA-256 of the canonical int16 PCM. Two files with identical audio but
    different containers/tags hash the same.
    规范化 PCM 的哈希：同一音频不同封装/标签得到同一值。
    """
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return hashlib.sha256((pcm * 32767.0).astype("<i2").tobytes()).hexdigest()


def load_audio(
    path: str | Path,
    sr: int = CANONICAL_SR,
    max_seconds: float | None = 900.0,
    start_seconds: float = 0.0,
) -> np.ndarray:
    """
    Decode ``path`` to mono float32 in [-1, 1] at ``sr`` Hz.
    ``max_seconds`` bounds memory use (900 s at 11025 Hz ≈ 40 MB float32).
    解码为单声道 float32；max_seconds 限制内存占用。
    """
    path = Path(path)
    if not path.exists():
        raise AudioDecodeError(f"file not found: {path}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-v", "error"]
        if start_seconds > 0:
            cmd += ["-ss", f"{start_seconds:.3f}"]
        cmd += ["-i", str(path)]
        if max_seconds is not None:
            cmd += ["-t", f"{max_seconds:.3f}"]
        cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-acodec", "pcm_s16le", "-"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=600, check=False)
        except subprocess.TimeoutExpired as e:  # pragma: no cover - defensive
            raise AudioDecodeError(f"ffmpeg timed out on {path}") from e
        if proc.returncode != 0:
            raise AudioDecodeError(
                f"ffmpeg failed ({proc.returncode}) on {path}: "
                f"{proc.stderr.decode(errors='replace')[:400]}"
            )
        data = np.frombuffer(proc.stdout, dtype="<i2")
        if data.size == 0:
            raise AudioDecodeError(f"no audio stream decoded from {path}")
        return (data.astype(np.float32) / 32768.0)

    return _load_wav_fallback(path, sr, max_seconds, start_seconds)


def _load_wav_fallback(path: Path, sr: int, max_seconds, start_seconds) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as w:
            n_ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if width != 2:
                raise AudioDecodeError("WAV fallback supports 16-bit PCM only; install ffmpeg")
            start = int(start_seconds * rate)
            w.setpos(min(start, n))
            count = n - start if max_seconds is None else min(n - start, int(max_seconds * rate))
            raw = w.readframes(max(count, 0))
    except wave.Error as e:
        raise AudioDecodeError(f"cannot decode {path} without ffmpeg: {e}") from e
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return resample_linear(x, rate, sr)


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Cheap linear-interpolation resampler (good enough for fingerprints)."""
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32, copy=False)
    n_out = int(round(x.size * sr_out / sr_in))
    t_out = np.arange(n_out, dtype=np.float64) * (sr_in / sr_out)
    return np.interp(t_out, np.arange(x.size), x).astype(np.float32)


def write_wav(path: str | Path, samples: np.ndarray, sr: int = CANONICAL_SR) -> None:
    """Write mono float32 samples as 16-bit WAV (used by tests and tooling)."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
