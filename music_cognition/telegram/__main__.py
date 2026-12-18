"""CLI: ``python -m music_cognition.telegram {worker,queue-api,test-bot,stats}``.

All settings come from env vars so the same image works on the VPS and on a
separate compute box. See docs/music_cognition/TELEGRAM.md.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys


def _env(name: str, default: str | None = None, *, required: bool = False) -> str | None:
    value = os.environ.get(name, default)
    if required and not value:
        sys.exit(f"missing env var {name}")
    return value


async def _run_worker(args) -> None:
    from .jobs import JobStore
    from .worker import TelegramFetcher, Worker, load_analyzer

    analyzer = load_analyzer(_env("OMCE_ANALYZER"))
    remote_url = _env("OMCE_QUEUE_URL")
    if remote_url:
        from .remote import QueueApiFetcher, RemoteJobStore

        store = RemoteJobStore(remote_url, _env("OMCE_QUEUE_TOKEN", required=True))
        fetcher = QueueApiFetcher(store)
    else:
        store = JobStore(_env("OMCE_QUEUE_DB", "./data/music_jobs.db"),
                         lease_seconds=float(_env("OMCE_LEASE_SECONDS", "120")))
        fetcher = TelegramFetcher(_env("TELEGRAM_BOT_TOKEN", required=True))
    worker = Worker(store, fetcher, analyzer, work_dir=_env("OMCE_WORK_DIR"),
                    job_timeout=float(_env("OMCE_JOB_TIMEOUT", "1800")))
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, worker.stop)
        except NotImplementedError:  # Windows
            pass
    if args.once:
        await worker.run_once()
    else:
        await worker.run()


def _run_queue_api(args) -> None:
    import uvicorn

    from .jobs import JobStore
    from .queue_api import create_app

    store = JobStore(_env("OMCE_QUEUE_DB", "./data/music_jobs.db"),
                     lease_seconds=float(_env("OMCE_LEASE_SECONDS", "120")))
    app = create_app(store, token=_env("OMCE_QUEUE_TOKEN", required=True),
                     bot_token=_env("TELEGRAM_BOT_TOKEN"))
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


async def _run_test_bot(args) -> None:
    """Standalone long-polling bot for trying the flow with a *separate test
    bot token*. Never point this at the production bot's token: two pollers
    on one token make Telegram return 409 Conflict to both."""
    import httpx

    from . import bridge_from_env

    token = _env("OMCE_TEST_BOT_TOKEN", required=True)
    allowed = {int(x) for x in (_env("OMCE_TEST_ALLOWED_CHAT_IDS", "") or "").split(",") if x.strip()} or None
    api = f"https://api.telegram.org/bot{token}"
    async with httpx.AsyncClient(timeout=70) as client:
        async def tg(method: str, **params):
            r = await client.post(f"{api}/{method}", json=params)
            r.raise_for_status()
            return r.json()

        bridge = bridge_from_env(tg, allowed_chat_ids=allowed)
        pump = asyncio.create_task(bridge.run_pump())
        offset = 0
        logging.info("test bot polling; send an audio file with /listen")
        try:
            while True:
                try:
                    res = await tg("getUpdates", offset=offset, timeout=50, allowed_updates=["message"])
                except httpx.HTTPError as exc:
                    logging.warning("getUpdates failed: %s", exc)
                    await asyncio.sleep(5)
                    continue
                for upd in res.get("result", []):
                    offset = upd["update_id"] + 1
                    msg = upd.get("message")
                    if msg and not await bridge.handle_message(msg):
                        logging.info("ignored non-music message %s", msg.get("message_id"))
        finally:
            bridge.stop()
            pump.cancel()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=os.environ.get("OMCE_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="python -m music_cognition.telegram")
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker", help="run the analysis worker")
    w.add_argument("--once", action="store_true", help="process at most one job and exit")
    q = sub.add_parser("queue-api", help="serve the queue to remote workers")
    q.add_argument("--host", default="127.0.0.1")
    q.add_argument("--port", type=int, default=8765)
    sub.add_parser("test-bot", help="standalone bot for a separate test token")
    sub.add_parser("stats", help="print queue counts")
    args = p.parse_args(argv)
    if args.cmd == "worker":
        asyncio.run(_run_worker(args))
    elif args.cmd == "queue-api":
        _run_queue_api(args)
    elif args.cmd == "test-bot":
        asyncio.run(_run_test_bot(args))
    else:
        from .jobs import JobStore

        print(JobStore(_env("OMCE_QUEUE_DB", "./data/music_jobs.db")).stats())


if __name__ == "__main__":
    main()
