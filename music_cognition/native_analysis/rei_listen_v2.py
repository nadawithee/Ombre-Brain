"""Drop-in successor for the bot's ``rei_music_listen.py describe`` (not deployed automatically).

Same contract as production: subprocess with a minimal env, ONE JSON object on the last stdout
line (``listening_notes`` or ``error``), no audio kept. Goes through the module-9 router, so the
fallback chain, retries, budget and hallucination checks are shared with every other caller.

    python -m music_cognition.native_analysis --song-id 186016 --start 30 --duration 120
    python -m music_cognition.native_analysis --file /tmp/x/audio.mp3 --duration 120   # Telegram audio

Env: REI_BOT_DIR (default ~/rei_bot), REI_GEMINI_BIN, REI_LISTEN_MODEL,
     MUSIC_MODEL_CHAIN (default "agy"; paid adapters stay off unless MUSIC_ALLOW_PAID=1),
     MCE_LISTEN_BUDGET seconds (default 280, below the bot's 300 s MCP tool timeout).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from ..models.errors import AllAdaptersFailed
from ..models.factory import build_router, register_adapter
from ..models.schema import AnalysisRequest, ObjectiveFeatures
from .compat import to_listen_payload
from .provider import AntigravityCliProvider
from .whale import features_from_whale_listen

MAX_LISTEN_S = 120


def _cleanup_hook(bot_dir: Path):
    try:
        sys.path.insert(0, str(bot_dir))
        from rei_gemini import cleanup_conversation   # production helper, optional
        return cleanup_conversation
    except Exception:
        return None


def _load_features(a) -> ObjectiveFeatures | None:
    if a.features:
        return ObjectiveFeatures.from_dict(json.loads(Path(a.features).read_text("utf-8")))
    if a.whale:
        return features_from_whale_listen(json.loads(Path(a.whale).read_text("utf-8")))
    return None


async def _run(a) -> dict:
    bot_dir = Path(os.environ.get("REI_BOT_DIR", str(Path.home() / "rei_bot")))
    os.environ.setdefault("REI_GEMINI_BIN", str(bot_dir / ".antigravity-runtime/agy"))
    register_adapter("agy", AntigravityCliProvider, replace=True)
    router = build_router(os.environ.get("MUSIC_MODEL_CHAIN", "agy"))
    router.cfg.deadline_s = float(os.environ.get("MCE_LISTEN_BUDGET", "280"))
    router.cfg.max_retries = 1
    for ad in router.adapters:
        if isinstance(ad, AntigravityCliProvider):
            ad.cleanup = _cleanup_hook(bot_dir)
    start, seconds = float(a.start), float(a.duration)
    req = AnalysisRequest(audio_path=a.file or "", segment_start_s=start, segment_end_s=start + seconds,
                          features=_load_features(a), language="zh",
                          source_ids={"netease_id": str(a.song_id)} if a.song_id else {})
    info = {"song_id": a.song_id} if a.song_id else {}
    try:
        va = await asyncio.wait_for(router.analyze(req), router.cfg.deadline_s + 10)
    except AllAdaptersFailed as exc:
        return to_listen_payload(None, start=start, end=start, info=info, attempts=exc.attempts)
    except asyncio.TimeoutError:
        return dict(info, error="listen_failed", attempts=[{"adapter": "router", "error_type": "Deadline"}])
    finally:
        for ad in router.adapters:
            await ad.aclose()
    native = next((ad.capabilities.native_audio for ad in router.adapters if ad.name == va.provider), False)
    times = [t for c in va.claims for t in (c.claim.start_s, c.claim.end_s) if t is not None]
    heard = next((w for w in va.warnings if w.startswith("heard ")), None)
    if heard:
        lo, hi = (float(x) for x in heard.split()[1].rstrip("s").split("-"))
    else:
        lo, hi = start, max([start + seconds] + times)
    return to_listen_payload(va, start=lo, end=hi, info=info, native_audio=native)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="music_cognition.native_analysis")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--song-id", type=int)
    src.add_argument("--file")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--duration", type=int, default=MAX_LISTEN_S)
    p.add_argument("--features", help="ObjectiveFeatures JSON from the feature extractor")
    p.add_argument("--whale", help="whale-listen notes JSON (used as detected evidence)")
    a = p.parse_args(argv)
    a.duration = max(10, min(MAX_LISTEN_S, a.duration))
    try:
        out = asyncio.run(_run(a))
    except Exception as exc:   # never leak cookies/URLs: type only
        out = {"error": "failed", "detail": type(exc).__name__}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not out.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
