"""Audio sources. Each one knows how to put the raw bytes into a staging file.

A source has a stable ``key`` (used to skip re-downloading things already in the
cache) and a ``fetch`` method. Sources never put URLs, tokens or cookies into
errors, logs or the stored :class:`~.models.SourceInfo`.

Add a new source (YouTube, Bilibili, local library, ...) by implementing the
:class:`AudioSource` protocol; nothing else in the pipeline needs to change.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

from . import ffmpeg
from .config import AcquisitionConfig
from .errors import DownloadFailed, PermanentError, SourceTooLarge, SourceUnavailable, TransientError
from .models import SourceInfo


@runtime_checkable
class AudioSource(Protocol):
    key: str

    def fetch(self, dest_dir: Path, cfg: AcquisitionConfig) -> tuple[Path, SourceInfo]:
        """Write the source's audio into ``dest_dir`` and describe it."""
        ...

    def describe(self) -> dict[str, Any]:
        """JSON-safe description used by the recovery journal to rebuild the source."""
        ...


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------
@dataclass
class LocalFileSource:
    path: Path

    def __post_init__(self):
        self.path = Path(self.path).expanduser().resolve()

    @property
    def key(self) -> str:
        st = self.path.stat()
        return f"file:{self.path}:{st.st_size}:{int(st.st_mtime)}"

    def fetch(self, dest_dir: Path, cfg: AcquisitionConfig) -> tuple[Path, SourceInfo]:
        if not self.path.is_file():
            raise SourceUnavailable("file not found", code="file_not_found")
        size = self.path.stat().st_size
        if size > cfg.max_source_bytes:
            raise SourceTooLarge(f"{size} bytes > {cfg.max_source_bytes}")
        dest = dest_dir / ("original" + (self.path.suffix.lower() or ".bin"))
        shutil.copyfile(self.path, dest)
        return dest, SourceInfo(kind="file", key=f"file:{self.path.name}", title=self.path.stem)

    def describe(self) -> dict[str, Any]:
        return {"kind": "file", "path": str(self.path)}


# ---------------------------------------------------------------------------
# HTTP(S)
# ---------------------------------------------------------------------------
_PERMANENT_HTTP = {400, 401, 403, 404, 410, 451}


def _redact(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    return f"{p.scheme}://{p.hostname or ''}{p.path}"


def http_download(url: str, dest: Path, cfg: AcquisitionConfig, *, headers: dict[str, str] | None = None) -> None:
    """Stream ``url`` into ``dest`` with a size cap. Never logs the URL."""
    req = urllib.request.Request(url, headers={"User-Agent": "ombre-music/1.0", **(headers or {})})
    tmp = dest.with_name(f".{dest.name}.part")
    try:
        with urllib.request.urlopen(req, timeout=cfg.download_timeout_seconds) as resp:
            length = resp.headers.get("Content-Length")
            if length and length.isdigit() and int(length) > cfg.max_source_bytes:
                raise SourceTooLarge(f"{length} bytes > {cfg.max_source_bytes}")
            written = 0
            with open(tmp, "wb") as out:
                while chunk := resp.read(1 << 16):
                    written += len(chunk)
                    if written > cfg.max_source_bytes:
                        raise SourceTooLarge(f"> {cfg.max_source_bytes} bytes")
                    out.write(chunk)
        if written == 0:
            raise DownloadFailed("empty response")
        os.replace(tmp, dest)
    except urllib.error.HTTPError as exc:
        if exc.code in _PERMANENT_HTTP:
            raise SourceUnavailable(f"HTTP {exc.code}") from None
        raise DownloadFailed(f"HTTP {exc.code}") from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
        raise DownloadFailed(type(getattr(exc, "reason", exc)).__name__) from None
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class HttpSource:
    url: str
    title: str | None = None

    @property
    def key(self) -> str:
        return f"http:{self.url}"

    def fetch(self, dest_dir: Path, cfg: AcquisitionConfig) -> tuple[Path, SourceInfo]:
        suffix = Path(urllib.parse.urlsplit(self.url).path).suffix.lower()[:6] or ".bin"
        dest = dest_dir / f"original{suffix}"
        http_download(self.url, dest, cfg)
        return dest, SourceInfo(kind="http", key=_redact(self.url), title=self.title)

    def describe(self) -> dict[str, Any]:
        return {"kind": "http", "url": self.url, "title": self.title}


# ---------------------------------------------------------------------------
# Telegram (bot API)
# ---------------------------------------------------------------------------
@dataclass
class TelegramFileSource:
    """A Telegram ``audio`` / ``voice`` / ``document`` attachment.

    ``file_unique_id`` is stable across bots and re-sends, so the same upload is
    fetched once. The bot API only serves files up to 20 MB.
    """

    file_id: str
    file_unique_id: str
    file_name: str | None = None
    title: str | None = None
    performer: str | None = None
    bot_token: str | None = field(default=None, repr=False)
    api_base: str = "https://api.telegram.org"

    @property
    def key(self) -> str:
        return f"telegram:{self.file_unique_id}"

    def _token(self) -> str:
        token = self.bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        if not token:
            raise PermanentError("TELEGRAM_BOT_TOKEN not set", code="telegram_not_configured")
        return token

    def fetch(self, dest_dir: Path, cfg: AcquisitionConfig) -> tuple[Path, SourceInfo]:
        token = self._token()
        q = urllib.parse.urlencode({"file_id": self.file_id})
        meta_path = dest_dir / "getfile.json"
        http_download(f"{self.api_base}/bot{token}/getFile?{q}", meta_path, cfg)
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        finally:
            meta_path.unlink(missing_ok=True)
        file_path = (meta.get("result") or {}).get("file_path")
        if not meta.get("ok") or not file_path:
            raise SourceUnavailable("telegram getFile returned no file_path (file > 20 MB?)")
        suffix = Path(file_path).suffix.lower() or Path(self.file_name or "").suffix.lower() or ".bin"
        dest = dest_dir / f"original{suffix}"
        http_download(f"{self.api_base}/file/bot{token}/{file_path}", dest, cfg)
        return dest, SourceInfo(
            kind="telegram", key=self.key, title=self.title or (Path(self.file_name).stem if self.file_name else None),
            artists=self.performer, external_id=self.file_unique_id,
        )

    def describe(self) -> dict[str, Any]:
        # The token is intentionally not persisted; it is re-read from the environment.
        return {"kind": "telegram", "file_id": self.file_id, "file_unique_id": self.file_unique_id,
                "file_name": self.file_name, "title": self.title, "performer": self.performer}


# ---------------------------------------------------------------------------
# NetEase Cloud Music
# ---------------------------------------------------------------------------
NETEASE_DEFAULT_LISTEN_SECONDS = 120
NETEASE_MAX_LISTEN_SECONDS = 180
NETEASE_MIN_LISTEN_SECONDS = 10


@dataclass(frozen=True)
class NeteaseTrack:
    """What a resolver returns. ``url`` is short-lived and never persisted."""

    song_id: int
    url: str | None
    title: str | None = None
    artists: str | None = None
    album: str | None = None
    duration_seconds: float = 0.0
    # freeTrialInfo from /song/enhance/player/url/v1 (seconds), when only a preview is served.
    trial_start: float | None = None
    trial_end: float | None = None
    file_ext: str = ".mp3"


@dataclass(frozen=True)
class ListenWindow:
    start: float
    seconds: float
    trial_only: bool
    limited_by: str | None


def plan_listen_window(track: NeteaseTrack, start: float = 0, seconds: float | None = None) -> ListenWindow:
    """Choose which part of a NetEase song to fetch.

    Default is two minutes (enough to hear a verse and a chorus before the bot shares a
    song). Requests are clamped to 10-180 s. When NetEase only serves a free-trial
    preview (VIP song on an anonymous/non-VIP account) the stream *is* the preview,
    so we start at 0 and report ``limited_by="netease_free_trial"``; logging in with
    a VIP account is the only way to hear more.
    """
    want = NETEASE_DEFAULT_LISTEN_SECONDS if not seconds else seconds
    want = float(max(NETEASE_MIN_LISTEN_SECONDS, min(NETEASE_MAX_LISTEN_SECONDS, want)))
    total = float(track.duration_seconds or 0)
    if track.trial_start is not None or track.trial_end is not None:
        trial_len = max(0.0, float(track.trial_end or 0) - float(track.trial_start or 0))
        got = min(want, trial_len) if trial_len else want
        return ListenWindow(0.0, got, True, "netease_free_trial" if trial_len and trial_len < want else None)
    start = max(0.0, float(start or 0))
    if total:
        if start > max(0.0, total - NETEASE_MIN_LISTEN_SECONDS):
            start = max(0.0, total - want)
        if start + want > total:
            # Slide back so the full window still fits instead of cutting it short.
            start = max(0.0, total - want)
            if total < want:
                return ListenWindow(0.0, total, False, "song_end")
    return ListenWindow(round(start, 3), want, False, None)


NeteaseResolver = Callable[[int], NeteaseTrack]


@dataclass
class NeteaseSource:
    """A window of a NetEase song, fetched via an injected ``resolver``.

    The resolver isolates the NetEase client and its cookie (see
    :mod:`.netease_bridge` for one that reuses the existing NetEase MCP
    client in a subprocess). Only the window is downloaded, by ffmpeg seeking on
    the stream, so a 2-minute listen of a 5-minute song moves ~2 MB.
    """

    song_id: int
    resolver: NeteaseResolver = field(repr=False)
    start: float = 0
    seconds: float | None = None

    @property
    def key(self) -> str:
        s = int(self.seconds or NETEASE_DEFAULT_LISTEN_SECONDS)
        return f"netease:{int(self.song_id)}:{int(self.start or 0)}:{s}"

    def fetch(self, dest_dir: Path, cfg: AcquisitionConfig) -> tuple[Path, SourceInfo]:
        track = self.resolver(int(self.song_id))
        if not track.url:
            raise SourceUnavailable("no playable audio (copyright, VIP or region restriction)")
        win = plan_listen_window(track, self.start, self.seconds)
        dest = dest_dir / f"original{track.file_ext or '.mp3'}"
        ffmpeg.fetch_stream(track.url, dest, cfg, start=win.start, seconds=win.seconds)
        return dest, SourceInfo(
            kind="netease", key=f"netease:{int(self.song_id)}", title=track.title, artists=track.artists,
            album=track.album, external_id=str(int(self.song_id)), trial_only=win.trial_only,
            limited_by=win.limited_by,
            extra={"window_start_seconds": win.start, "window_requested_seconds": win.seconds,
                   "song_seconds": track.duration_seconds},
        )

    def describe(self) -> dict[str, Any]:
        return {"kind": "netease", "song_id": int(self.song_id), "start": self.start, "seconds": self.seconds}


def source_from_description(desc: dict[str, Any], *, netease_resolver: NeteaseResolver | None = None) -> AudioSource:
    """Rebuild a source from :meth:`AudioSource.describe` output (used by recovery)."""
    kind = desc.get("kind")
    if kind == "file":
        return LocalFileSource(Path(desc["path"]))
    if kind == "http":
        return HttpSource(desc["url"], desc.get("title"))
    if kind == "telegram":
        return TelegramFileSource(desc["file_id"], desc["file_unique_id"], desc.get("file_name"),
                                  desc.get("title"), desc.get("performer"))
    if kind == "netease":
        if netease_resolver is None:
            raise PermanentError("netease resolver not configured", code="netease_not_configured")
        return NeteaseSource(int(desc["song_id"]), netease_resolver, desc.get("start", 0), desc.get("seconds"))
    raise PermanentError(f"unknown source kind {kind!r}", code="unknown_source")
