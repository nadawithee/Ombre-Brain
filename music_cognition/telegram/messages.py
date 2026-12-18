"""Decide whether a Telegram message is a music-analysis request, and pull
out the audio file it refers to.

The existing bot already transcribes voice notes and passes audio into the
conversation, so music analysis is opt-in by default:

* an ``audio`` message (or an audio ``document``) whose caption starts with a
  listen command (``/listen``, ``/music``, ``#听``, ``#听歌``), or
* a listen command sent as a *reply* to an audio message, or
* any audio file when ``auto_audio`` is enabled.

Voice notes (speech) are only accepted when replied to with a command.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

AUDIO_EXTENSIONS = (".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".ape", ".alac")
LISTEN_COMMANDS = ("/listen", "/music", "#听歌", "#听")
STATUS_COMMANDS = ("/music_status", "/music_jobs")
CANCEL_COMMANDS = ("/music_cancel",)
RETRY_COMMANDS = ("/music_retry",)

_RANGE = re.compile(r"(?:(\d+):)?(\d+(?:\.\d+)?)\s*[-–~到]\s*(?:(\d+):)?(\d+(?:\.\d+)?)")
_FLAG_FORCE = re.compile(r"(?:^|\s)(?:--force|重新|重听)(?:\s|$)")
_FLAG_FULL = re.compile(r"(?:^|\s)(?:--full|完整|全曲)(?:\s|$)")


@dataclass
class AudioRef:
    file_id: str
    file_unique_id: str | None = None
    file_name: str | None = None
    mime_type: str | None = None
    file_size: int | None = None
    duration: float | None = None
    title: str | None = None
    performer: str | None = None
    kind: str = "audio"  # audio | document | voice | video_note
    message_id: int | None = None


@dataclass
class MusicRequest:
    audio: AudioRef
    options: dict[str, Any] = field(default_factory=dict)
    command: str = ""


def _first_word(text: str) -> str:
    word = (text or "").strip().split(maxsplit=1)
    return word[0].split("@", 1)[0].lower() if word else ""


def command_of(message: dict[str, Any]) -> str:
    return _first_word(message.get("text") or message.get("caption") or "")


def _seconds(minutes: str | None, seconds: str) -> float:
    return (int(minutes) * 60 if minutes else 0) + float(seconds)


def parse_options(text: str) -> dict[str, Any]:
    """``/listen 1:10-2:30 --force`` → ``{"start": 70, "end": 150, "force": True}``."""
    opts: dict[str, Any] = {}
    body = (text or "").strip()
    parts = body.split(maxsplit=1)
    rest = parts[1] if len(parts) > 1 else ""
    m = _RANGE.search(rest)
    if m:
        start, end = _seconds(m.group(1), m.group(2)), _seconds(m.group(3), m.group(4))
        if end > start:
            opts["start"], opts["end"] = start, end
    if _FLAG_FORCE.search(" " + rest + " "):
        opts["force"] = True
    if _FLAG_FULL.search(" " + rest + " "):
        opts["full"] = True
    return opts


def audio_ref(message: dict[str, Any]) -> AudioRef | None:
    """Return the audio carried by ``message`` itself, if any."""
    mid = message.get("message_id")
    if isinstance(message.get("audio"), dict):
        a = message["audio"]
        return AudioRef(
            file_id=a["file_id"], file_unique_id=a.get("file_unique_id"), file_name=a.get("file_name"),
            mime_type=a.get("mime_type"), file_size=a.get("file_size"), duration=a.get("duration"),
            title=a.get("title"), performer=a.get("performer"), kind="audio", message_id=mid,
        )
    doc = message.get("document")
    if isinstance(doc, dict):
        mime = (doc.get("mime_type") or "").lower()
        name = (doc.get("file_name") or "").lower()
        if mime.startswith("audio/") or name.endswith(AUDIO_EXTENSIONS):
            return AudioRef(
                file_id=doc["file_id"], file_unique_id=doc.get("file_unique_id"), file_name=doc.get("file_name"),
                mime_type=doc.get("mime_type"), file_size=doc.get("file_size"), kind="document", message_id=mid,
            )
    for kind in ("voice", "video_note"):
        v = message.get(kind)
        if isinstance(v, dict):
            return AudioRef(
                file_id=v["file_id"], file_unique_id=v.get("file_unique_id"), mime_type=v.get("mime_type"),
                file_size=v.get("file_size"), duration=v.get("duration"), kind=kind, message_id=mid,
            )
    return None


def music_request(message: dict[str, Any], *, auto_audio: bool = False) -> MusicRequest | None:
    """Return a request when this message asks for music analysis."""
    text = message.get("text") or message.get("caption") or ""
    cmd = _first_word(text)
    is_listen = cmd in LISTEN_COMMANDS
    own = audio_ref(message)
    if own is not None:
        if is_listen:
            return MusicRequest(own, parse_options(text), cmd)
        if auto_audio and own.kind in ("audio", "document"):
            return MusicRequest(own, {}, "auto")
        return None
    if is_listen and isinstance(message.get("reply_to_message"), dict):
        replied = audio_ref(message["reply_to_message"])
        if replied is not None:
            return MusicRequest(replied, parse_options(text), cmd)
    return None


def is_bare_listen_command(message: dict[str, Any]) -> bool:
    """``/listen`` with no audio attached or replied to — show usage."""
    return command_of(message) in LISTEN_COMMANDS and music_request(message) is None
