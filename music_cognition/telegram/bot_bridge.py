"""The lightweight, bot-side half: accept requests, show progress, deliver results.

Nothing here downloads or decodes audio. The bot only writes a row into the
job store and keeps one Telegram message per job up to date, so it costs a
few kilobytes of RAM and one SQLite query every couple of seconds.

Integration with an existing long-polling bot is two calls::

    bridge = MusicBridge(store, tg_call)          # once at startup
    asyncio.create_task(bridge.run_pump())        # progress/result loop

    # in the update loop, before the normal media handling:
    if await bridge.handle_message(msg):
        continue                                  # consumed by the music queue

``tg_call(method, **params)`` must POST to the Bot API and return the parsed
JSON (raising on HTTP errors), which is exactly what ``rei_bot.tg`` does once
``client`` is bound.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

from . import messages as m
from .jobs import CANCELLED, DONE, FAILED, JobStore, QueueFull
from .render import USAGE, render_job_list, render_progress, render_result

log = logging.getLogger("omce.telegram")

TelegramCall = Callable[..., Awaitable[dict[str, Any]]]
ResultHook = Callable[[dict[str, Any], dict[str, Any]], Awaitable[None]]

TG_MAX_DOWNLOAD = 20 * 1024 * 1024  # Bot API getFile limit


def _is_not_modified(exc: Exception) -> bool:
    return "message is not modified" in _error_text(exc)


def _is_parse_error(exc: Exception) -> bool:
    return "can't parse entities" in _error_text(exc)


def _error_text(exc: Exception) -> str:
    resp = getattr(exc, "response", None)
    try:
        body = resp.text if resp is not None else ""
    except Exception:  # pragma: no cover - defensive
        body = ""
    return f"{exc} {body}".lower()


def _strip_html(text: str) -> str:
    import html
    import re

    return html.unescape(re.sub(r"<[^>]+>", "", text))


class MusicBridge:
    def __init__(
        self,
        store: JobStore,
        tg_call: TelegramCall,
        *,
        allowed_chat_ids: set[int] | None = None,
        auto_audio: bool = False,
        accept_voice: bool = True,
        max_active_per_chat: int = 5,
        max_file_bytes: int = TG_MAX_DOWNLOAD,
        edit_interval: float = 4.0,
        poll_interval: float = 2.0,
        on_result: ResultHook | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.store = store
        self.tg = tg_call
        self.allowed = allowed_chat_ids
        self.auto_audio = auto_audio
        self.accept_voice = accept_voice
        self.max_active = max_active_per_chat
        self.max_file_bytes = max_file_bytes
        self.edit_interval = edit_interval
        self.poll_interval = poll_interval
        self.on_result = on_result
        self._clock = clock
        self._last_edit: dict[int, float] = {}
        self._stopping = asyncio.Event()

    # ------------------------------------------------------------- incoming
    async def handle_message(self, message: dict[str, Any]) -> bool:
        """Return True when the message was a music request or command and
        has been handled; False to let the normal bot pipeline see it."""
        chat_id = (message.get("chat") or {}).get("id")
        if chat_id is None or (self.allowed is not None and chat_id not in self.allowed):
            return False
        cmd = m.command_of(message)
        if cmd in m.STATUS_COMMANDS:
            await self._send(chat_id, render_job_list(self.store.list_for_chat(chat_id)))
            return True
        if cmd in m.CANCEL_COMMANDS or cmd in m.RETRY_COMMANDS:
            await self._job_command(chat_id, cmd, message)
            return True
        req = m.music_request(message, auto_audio=self.auto_audio)
        if req is None:
            if m.is_bare_listen_command(message):
                await self._send(chat_id, USAGE, reply_to=message.get("message_id"))
                return True
            return False
        return await self._enqueue(chat_id, message, req)

    async def _enqueue(self, chat_id: int, message: dict[str, Any], req: m.MusicRequest) -> bool:
        a = req.audio
        reply_to = message.get("message_id")
        if a.kind in ("voice", "video_note") and not self.accept_voice:
            await self._send(chat_id, "这是语音消息，不是音乐文件，所以没有放进听歌队列。", reply_to=reply_to)
            return True
        if a.file_size and a.file_size > self.max_file_bytes:
            mb = a.file_size / 1024 / 1024
            await self._send(
                chat_id,
                f"这个文件 {mb:.1f} MB，超过 Telegram Bot 能下载的 {self.max_file_bytes / 1024 / 1024:.0f} MB 上限。"
                "可以压成 mp3/opus 再发，或者只截一段。",
                reply_to=reply_to,
            )
            return True
        try:
            job = self.store.enqueue(
                chat_id=chat_id,
                user_id=(message.get("from") or {}).get("id"),
                source_message_id=a.message_id or reply_to,
                file_id=a.file_id,
                file_unique_id=a.file_unique_id,
                file_name=a.file_name,
                mime_type=a.mime_type,
                file_size=a.file_size,
                duration=a.duration,
                title=a.title,
                performer=a.performer,
                caption=(message.get("caption") or message.get("text") or "")[:1000] or None,
                options=req.options,
                max_active_per_chat=self.max_active,
            )
        except QueueFull:
            await self._send(
                chat_id, f"已经有 {self.max_active} 首在排队了，等前面的听完再发吧。/music_status 可以看进度。",
                reply_to=reply_to,
            )
            return True
        text = render_progress(job, queue_position=self.store.queue_position(job["id"]))
        sent = await self._send(chat_id, text, reply_to=a.message_id or reply_to)
        mid = ((sent or {}).get("result") or {}).get("message_id")
        if mid:
            self.store.set_progress_message(job["id"], mid)
            self._last_edit[job["id"]] = self._clock()
        # Leave shown_at at 0 so the pump picks up cached (already done) jobs
        # and anything that changed while we were sending.
        log.info("music job #%s queued (chat %s, %s)", job["id"], chat_id, a.kind)
        return True

    async def _job_command(self, chat_id: int, cmd: str, message: dict[str, Any]) -> None:
        text = (message.get("text") or "").split()
        job_id = None
        if len(text) > 1 and text[1].lstrip("#").isdigit():
            job_id = int(text[1].lstrip("#"))
        elif cmd in m.CANCEL_COMMANDS:
            active = self.store.list_for_chat(chat_id, limit=1, active_only=True)
            job_id = active[0]["id"] if active else None
        if job_id is None:
            await self._send(chat_id, f"用法：<code>{cmd} 编号</code>（编号见 /music_status）")
            return
        if cmd in m.CANCEL_COMMANDS:
            ok = self.store.cancel(job_id, chat_id=chat_id)
            await self._send(chat_id, f"已取消 #{job_id}。" if ok else f"#{job_id} 不在进行中，无法取消。")
        else:
            ok = self.store.retry(job_id, chat_id=chat_id)
            await self._send(chat_id, f"#{job_id} 已重新排队。" if ok else f"#{job_id} 不是失败或已取消的任务。")

    # ----------------------------------------------------------------- pump
    async def run_pump(self) -> None:
        """Forever: push job state changes to Telegram. Errors are logged and
        the loop keeps going, so a Telegram hiccup never kills the bot."""
        while not self._stopping.is_set():
            try:
                await self.pump_once()
            except Exception:  # pragma: no cover - logged, loop survives
                log.exception("music pump iteration failed")
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=self.poll_interval)
            except asyncio.TimeoutError:
                pass

    def stop(self) -> None:
        self._stopping.set()

    async def pump_once(self) -> int:
        handled = 0
        now = self._clock()
        for job in self.store.pending_updates():
            final = job["status"] in (DONE, FAILED, CANCELLED)
            if not final and now - self._last_edit.get(job["id"], 0) < self.edit_interval:
                continue  # throttle edits; we'll come back next tick
            await self._show(job)
            handled += 1
        return handled

    async def _show(self, job: dict[str, Any]) -> None:
        jid = job["id"]
        seen_at = job["updated_at"]
        pos = self.store.queue_position(jid)
        await self._edit_progress(job, render_progress(job, queue_position=pos))
        self._last_edit[jid] = self._clock()
        if job["status"] == DONE:
            await self._deliver(job)
            self._last_edit.pop(jid, None)
            self.store.mark_shown(jid, at=seen_at, delivered=True)
        elif job["status"] in (FAILED, CANCELLED):
            self._last_edit.pop(jid, None)
            self.store.mark_shown(jid, at=seen_at, delivered=True)
        else:
            self.store.mark_shown(jid, at=seen_at)

    async def _deliver(self, job: dict[str, Any]) -> None:
        result = job.get("result") or {}
        try:
            chunks = render_result(job, result)
        except Exception as exc:
            log.exception("could not render result for job #%s", job["id"])
            chunks = [f"#{job['id']} 分析完成，但结果格式无法显示：{exc}"]
        reply_to = job.get("source_message_id")
        for i, chunk in enumerate(chunks):
            await self._send(job["chat_id"], chunk, reply_to=reply_to if i == 0 else None)
        if self.on_result is not None:
            try:
                await self.on_result(job, result)
            except Exception:
                log.exception("on_result hook failed for job #%s", job["id"])

    # ------------------------------------------------------------- telegram
    async def _send(self, chat_id: int, text: str, *, reply_to: int | None = None) -> dict[str, Any] | None:
        params: dict[str, Any] = {"chat_id": chat_id, "text": text, "parse_mode": "HTML",
                                  "disable_web_page_preview": True}
        if reply_to:
            params["reply_parameters"] = {"message_id": reply_to, "allow_sending_without_reply": True}
        try:
            return await self.tg("sendMessage", **params)
        except Exception as exc:
            if _is_parse_error(exc):
                params.pop("parse_mode")
                params["text"] = _strip_html(text)
                try:
                    return await self.tg("sendMessage", **params)
                except Exception:
                    pass
            log.warning("sendMessage failed: %s", exc)
            return None

    async def _edit_progress(self, job: dict[str, Any], text: str) -> None:
        mid = job.get("progress_message_id")
        if not mid:
            return
        try:
            await self.tg("editMessageText", chat_id=job["chat_id"], message_id=mid, text=text,
                          parse_mode="HTML", disable_web_page_preview=True)
        except Exception as exc:
            if not _is_not_modified(exc):
                log.warning("editMessageText for job #%s failed: %s", job["id"], exc)
