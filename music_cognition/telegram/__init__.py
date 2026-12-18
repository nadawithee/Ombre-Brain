"""Telegram front end for the music cognition engine (module 7).

* :class:`MusicBridge` — bot side: accepts audio, keeps a progress card
  updated, delivers results split into 实际检测 / 模型推断 / 主观审美.
* :class:`JobStore` — SQLite queue with leases, retries and crash recovery.
* :class:`Worker` — compute side, runs the pluggable analyzer.

The bot side imports only stdlib + httpx, so it is safe to load in the
existing low-memory bot process.
"""
from .bot_bridge import MusicBridge
from .jobs import JobStore, LeaseLost, QueueFull
from .schema import AnalysisResult, Evidence, Finding
from .worker import PermanentError, Worker

__all__ = [
    "AnalysisResult", "Evidence", "Finding", "JobStore", "LeaseLost", "MusicBridge",
    "PermanentError", "QueueFull", "Worker", "bridge_from_env",
]


def bridge_from_env(tg_call, *, allowed_chat_ids=None, on_result=None) -> MusicBridge:
    """Build a bridge from ``OMCE_*`` env vars (see docs/music_cognition/TELEGRAM.md)."""
    import os

    def flag(name: str, default: str) -> bool:
        return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")

    store = JobStore(os.environ.get("OMCE_QUEUE_DB", "./data/music_jobs.db"),
                     lease_seconds=float(os.environ.get("OMCE_LEASE_SECONDS", "120")))
    return MusicBridge(
        store, tg_call,
        allowed_chat_ids=allowed_chat_ids,
        auto_audio=flag("OMCE_TG_AUTO_AUDIO", "true"),
        accept_voice=flag("OMCE_TG_ACCEPT_VOICE", "true"),
        max_active_per_chat=int(os.environ.get("OMCE_MAX_ACTIVE_PER_CHAT", "5")),
        on_result=on_result,
    )
