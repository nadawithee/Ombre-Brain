import sys
import wave
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from music_cognition.telegram.jobs import JobStore  # noqa: E402


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


class FakeTelegram:
    """Records Bot API calls and hands out increasing message ids."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.next_id = 500
        self.fail_parse_once = False

    async def __call__(self, method: str, **params):
        self.calls.append((method, params))
        if self.fail_parse_once and params.get("parse_mode"):
            self.fail_parse_once = False
            raise RuntimeError("Bad Request: can't parse entities")
        if method == "sendMessage":
            self.next_id += 1
            return {"ok": True, "result": {"message_id": self.next_id}}
        return {"ok": True, "result": True}

    def sent(self, method: str = "sendMessage") -> list[dict]:
        return [p for m, p in self.calls if m == method]


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    s = JobStore(tmp_path / "jobs.db", lease_seconds=60, clock=clock)
    yield s
    s.close()


@pytest.fixture
def tg():
    return FakeTelegram()


def make_wav(path: Path, seconds: float = 1.0, rate: int = 8000) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


def audio_message(mid=10, chat=42, caption=None, **audio):
    a = {"file_id": "FILE", "file_unique_id": "UNIQ", "file_name": "song.mp3", "mime_type": "audio/mpeg",
         "file_size": 3_000_000, "duration": 200, "title": "Clair de Lune", "performer": "Debussy"}
    a.update(audio)
    msg = {"message_id": mid, "chat": {"id": chat}, "from": {"id": 7}, "audio": a}
    if caption is not None:
        msg["caption"] = caption
    return msg
