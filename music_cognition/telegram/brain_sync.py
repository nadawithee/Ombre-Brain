"""Report Telegram listens to Ombre Brain (``POST /api/music/listen``).

Contract from docs/music/BRAIN_MCP.md §8 (module 8): Telegram sends a
``ListeningEventIn`` with the user's own words in ``user_reaction``, so the
user's taste stays in its own channel and never mixes into Rei's aesthetics.
Analysis results themselves are pushed by the analyzers via ``/api/music/ingest``.

Usage as the bridge's ``on_result`` hook (combine with other hooks via
:func:`chain`)::

    reporter = BrainListenReporter(os.environ["OMBRE_MUSIC_URL"], os.environ["OMBRE_MUSIC_TOKEN"])
    bridge = bridge_from_env(tg, on_result=chain(save_history, reporter))
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import httpx

from . import messages as m

log = logging.getLogger("omce.brain_sync")

Hook = Callable[[dict[str, Any], dict[str, Any]], Awaitable[None]]


def _reaction(caption: str | None) -> str:
    """Caption minus the /listen command and its options."""
    text = (caption or "").strip()
    if m._first_word(text) in m.LISTEN_COMMANDS:
        text = text.split(maxsplit=1)[1] if len(text.split(maxsplit=1)) > 1 else ""
        text = m._RANGE.sub("", text)
        for flag in ("--force", "重新", "重听", "--full", "完整", "全曲"):
            text = text.replace(flag, "")
    return " ".join(text.split())[:2000]


def listening_event(job: dict[str, Any], result: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = (result or {}).get("meta") or {}
    identifiers: dict[str, str] = {}
    if job.get("file_unique_id"):
        identifiers["telegram"] = str(job["file_unique_id"])
    for key in ("sha256", "chromaprint", "netease", "isrc"):
        if meta.get(key):
            identifiers[key] = str(meta[key])
    track = {
        "title": (job.get("title") or job.get("file_name") or "")[:300],
        "artist": (job.get("performer") or "")[:300],
        "duration_sec": meta.get("duration") or job.get("duration"),
        "identifiers": identifiers,
    }
    rng = meta.get("analyzed_range")
    listened = None
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        try:
            listened = max(0.0, float(rng[1]) - float(rng[0]))
        except (TypeError, ValueError):
            listened = None
    when = job.get("created_at")
    return {
        "track": track,
        "source": "telegram",
        "context": f"Telegram 音乐分析任务 #{job['id']}",
        "user_reaction": _reaction(job.get("caption")),
        "listened_sec": listened,
        "listened_at": datetime.fromtimestamp(when, timezone.utc).isoformat() if when else None,
    }


class BrainListenReporter:
    def __init__(self, base_url: str, token: str, *, client: httpx.AsyncClient | None = None):
        self.url = base_url.rstrip("/") + "/api/music/listen"
        self.headers = {"Authorization": f"Bearer {token}"}
        self.client = client or httpx.AsyncClient(timeout=20)

    async def __call__(self, job: dict[str, Any], result: dict[str, Any]) -> None:
        try:
            r = await self.client.post(self.url, json=listening_event(job, result), headers=self.headers)
            if r.status_code >= 400:
                log.warning("brain listen for job #%s rejected: %s %s", job["id"], r.status_code, r.text[:300])
        except httpx.HTTPError as exc:  # memory sync must never break delivery
            log.warning("brain listen for job #%s failed: %s", job["id"], exc)


def chain(*hooks: Hook | None) -> Hook:
    async def run(job: dict[str, Any], result: dict[str, Any]) -> None:
        for hook in hooks:
            if hook is None:
                continue
            try:
                await hook(job, result)
            except Exception:
                log.exception("on_result hook %r failed", hook)
    return run
