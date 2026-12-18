"""Thin, timeout-guarded wrappers around ffprobe / ffmpeg.

Audio is streamed between files by ffmpeg; Python never holds decoded samples,
which keeps memory flat regardless of track length.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from .config import AcquisitionConfig
from .errors import InvalidAudio, PermanentError, ToolMissing, ToolTimeout, TransientError
from .models import ProbeInfo


def _resolve(binary: str) -> str:
    path = shutil.which(binary)
    if not path:
        raise ToolMissing(f"{binary} not found on PATH")
    return path


def _run(argv: list[str], timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ToolTimeout(f"{Path(argv[0]).name} exceeded {timeout:.0f}s") from exc


def _stderr_tail(proc: subprocess.CompletedProcess, limit: int = 300) -> str:
    text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
    return text[-limit:]


def probe(path: Path, cfg: AcquisitionConfig) -> ProbeInfo:
    argv = [
        _resolve(cfg.ffprobe_bin), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-select_streams", "a:0", str(path),
    ]
    proc = _run(argv, timeout=60)
    if proc.returncode != 0:
        raise InvalidAudio(_stderr_tail(proc) or "ffprobe failed")
    try:
        data = json.loads(proc.stdout or b"{}")
    except ValueError as exc:
        raise InvalidAudio("ffprobe returned invalid JSON") from exc
    streams = data.get("streams") or []
    if not streams:
        raise InvalidAudio("no audio stream")
    stream = streams[0]
    fmt = data.get("format") or {}
    duration = stream.get("duration") or fmt.get("duration")
    try:
        duration_f = float(duration)
    except (TypeError, ValueError):
        raise InvalidAudio("unknown duration") from None
    if duration_f <= 0:
        raise InvalidAudio("zero-length audio")
    bit_rate = stream.get("bit_rate") or fmt.get("bit_rate")
    tags = {str(k).lower(): str(v)[:200] for k, v in (fmt.get("tags") or {}).items()}
    return ProbeInfo(
        duration_seconds=round(duration_f, 3),
        codec=str(stream.get("codec_name") or ""),
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        bit_rate=int(bit_rate) if str(bit_rate or "").isdigit() else None,
        format_name=str(fmt.get("format_name") or ""),
        tags=tags,
    )


def _atomic_ffmpeg(args: list[str], dest: Path, cfg: AcquisitionConfig, timeout: float) -> None:
    """Run ffmpeg into a temp file next to ``dest`` and rename on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part{dest.suffix}")
    argv = [
        _resolve(cfg.ffmpeg_bin), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-threads", str(cfg.ffmpeg_threads), *args, str(tmp),
    ]
    try:
        proc = _run(argv, timeout=timeout)
        if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            detail = _stderr_tail(proc) or "ffmpeg produced no output"
            # Decoder errors on a local file will not fix themselves on retry.
            if any(s in detail for s in ("Invalid data", "could not find codec", "does not contain any stream")):
                raise InvalidAudio(detail)
            raise TransientError(detail, code="ffmpeg_failed")
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def normalize(src: Path, dest: Path, cfg: AcquisitionConfig, *, max_seconds: float | None = None) -> None:
    """Decode ``src`` to canonical mono PCM WAV at ``cfg.sample_rate``."""
    limit = cfg.max_duration_seconds if max_seconds is None else max_seconds
    args = ["-i", str(src), "-vn", "-sn", "-dn", "-map", "0:a:0"]
    if limit:
        args += ["-t", f"{limit:.3f}"]
    args += ["-ac", str(cfg.channels), "-ar", str(cfg.sample_rate), "-c:a", "pcm_s16le", "-f", "wav"]
    _atomic_ffmpeg(args, dest, cfg, cfg.ffmpeg_timeout_seconds)


def cut(src: Path, dest: Path, start: float, duration: float, cfg: AcquisitionConfig) -> None:
    """Export one segment as a compressed file (for model upload)."""
    fmt = cfg.segment_format
    codec = {"mp3": "libmp3lame", "ogg": "libvorbis", "opus": "libopus", "flac": "flac", "wav": "pcm_s16le"}.get(fmt)
    if codec is None:
        raise PermanentError(f"unsupported segment_format {fmt!r}", code="bad_config")
    args = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(src), "-c:a", codec]
    if fmt not in {"wav", "flac"}:
        args += ["-b:a", cfg.segment_bitrate]
    args += ["-f", {"opus": "ogg"}.get(fmt, fmt)]
    _atomic_ffmpeg(args, dest, cfg, min(cfg.ffmpeg_timeout_seconds, 120))


def fetch_stream(url: str, dest: Path, cfg: AcquisitionConfig, *, start: float = 0, seconds: float | None = None) -> None:
    """Let ffmpeg pull (part of) a remote stream directly, copying the codec.

    Used for sources such as NetEase where only a window of the song is needed:
    seeking on the server side avoids downloading the whole file. The URL is never
    included in error messages.
    """
    args = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    if start:
        args += ["-ss", f"{start:.3f}"]
    if seconds:
        args += ["-t", f"{seconds:.3f}"]
    args += ["-i", url, "-vn", "-map", "0:a:0", "-c:a", "copy"]
    try:
        _atomic_ffmpeg(args, dest, cfg, cfg.download_timeout_seconds)
    except TransientError as exc:
        raise TransientError("stream fetch failed", code="download_failed") from exc
