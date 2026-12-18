"""NetEase resolver that reuses an existing NetEase MCP server client.

It keeps the isolation rule of the bot's existing listen helper: the NetEase client and its
cookie are only ever loaded in a short-lived subprocess with a minimal
environment. The parent process receives the song metadata and a short-lived
stream URL on stdout, uses it immediately, and never stores it.

Run directly (this is what the subprocess executes)::

    python -m music_cognition.acquisition.netease_bridge <song_id>

Env: ``NETEASE_MCP_SERVER_DIR`` (required: directory containing the NetEase MCP ``server.py``),
``NETEASE_LISTEN_MUSIC_U`` (optional login cookie value; anonymous otherwise),
``NETEASE_MCP_TOKEN`` (passed to the client as ``MCP_AUTH_TOKEN``).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass

from .errors import PermanentError, SourceUnavailable, ToolTimeout, TransientError
from .sources import NeteaseTrack

DEFAULT_SERVER_DIR = ""
_PASS_ENV = ("PATH", "HOME", "LANG", "NETEASE_MCP_SERVER_DIR", "NETEASE_LISTEN_MUSIC_U")


def _resolve_in_process(song_id: int) -> dict:
    music_u = os.environ.get("NETEASE_LISTEN_MUSIC_U", "").strip()
    if music_u:
        os.environ["NETEASE_COOKIE"] = music_u
    if not os.environ.get("MCP_AUTH_TOKEN", "").strip():
        return {"error": "netease_auth_not_configured"}
    server_dir = os.environ.get("NETEASE_MCP_SERVER_DIR", DEFAULT_SERVER_DIR)
    if not server_dir:
        return {"error": "netease_auth_not_configured", "detail": "NETEASE_MCP_SERVER_DIR not set"}
    sys.path.insert(0, server_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        import server  # type: ignore  # the NetEase MCP's own client
    detail = server.netease_request("/api/v3/song/detail", data={"c": json.dumps([{"id": song_id}])})
    songs = (detail or {}).get("songs") or []
    if not songs:
        return {"error": "song_not_found"}
    song = songs[0]
    r = server.netease_weapi("/song/enhance/player/url/v1",
                             {"ids": json.dumps([song_id]), "level": "standard", "encodeType": "mp3"})
    item = ((r or {}).get("data") or [{}])[0]
    trial = item.get("freeTrialInfo") or None
    return {
        "song_id": song_id,
        "url": item.get("url"),
        "title": song.get("name"),
        "artists": ", ".join(a.get("name", "?") for a in song.get("ar") or []),
        "album": (song.get("al") or {}).get("name"),
        "duration_seconds": round((song.get("dt") or 0) / 1000, 3),
        "trial_start": trial.get("start") if isinstance(trial, dict) else None,
        "trial_end": trial.get("end") if isinstance(trial, dict) else None,
        "file_ext": "." + str(item.get("type") or "mp3").lower(),
        "logged_in": bool(music_u),
    }


@dataclass
class SubprocessNeteaseResolver:
    """Callable resolver: ``resolver(song_id) -> NeteaseTrack``."""

    python: str = sys.executable
    timeout_seconds: float = 45

    def __call__(self, song_id: int) -> NeteaseTrack:
        env = {k: os.environ[k] for k in _PASS_ENV if os.environ.get(k)}
        token = os.environ.get("NETEASE_MCP_TOKEN", "").strip()
        if token:
            env["MCP_AUTH_TOKEN"] = token
        env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
        try:
            proc = subprocess.run(
                [self.python, "-m", "music_cognition.acquisition.netease_bridge", str(int(song_id))],
                env=env, capture_output=True, timeout=self.timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired:
            raise ToolTimeout("netease resolver timed out") from None
        try:
            data = json.loads(proc.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise TransientError("netease resolver returned no JSON", code="netease_failed") from None
        err = data.get("error")
        if err == "song_not_found":
            raise SourceUnavailable("song not found", code="song_not_found")
        if err == "netease_auth_not_configured":
            raise PermanentError("NETEASE_MCP_TOKEN not set", code="netease_not_configured")
        if err:
            raise TransientError(str(data.get("detail") or err), code="netease_failed")
        return NeteaseTrack(
            song_id=int(data["song_id"]), url=data.get("url"), title=data.get("title"),
            artists=data.get("artists"), album=data.get("album"),
            duration_seconds=float(data.get("duration_seconds") or 0),
            trial_start=data.get("trial_start"), trial_end=data.get("trial_end"),
            file_ext=data.get("file_ext") or ".mp3",
        )


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    try:
        result = _resolve_in_process(int(argv[0]))
    except Exception as exc:  # never leak cookies/URLs: type only
        result = {"error": "failed", "detail": type(exc).__name__}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
