"""Drop-in successor for the bot's ``rei_music_listen.py describe`` (not deployed automatically).

Same contract as production: run as a subprocess with a minimal env, print ONE JSON object
on the last stdout line (``listening_notes`` or ``error``), never keep audio.

    # NetEase song (reuses production rei_music_listen.fetch_clip for the download)
    python -m music_cognition.native_analysis.rei_listen_v2 --song-id 186016 --start 30 --duration 120
    # A local file, e.g. an audio file the user sent on Telegram (the path that failed before)
    python -m music_cognition.native_analysis.rei_listen_v2 --file /tmp/x/voice.mp3 --duration 120

Env: REI_BOT_DIR (where rei_music_listen.py lives, default ~/rei_bot), REI_GEMINI_BIN,
REI_LISTEN_MODEL, MCE_LISTEN_BUDGET (seconds, default 280 < MCP_TOOL_TIMEOUT 300).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from .adapters.antigravity_cli import AntigravityCliAdapter
from .compat import to_listen_payload
from .engine import EngineConfig, NativeAnalysisEngine


def _cleanup_hook(bot_dir: Path):
    try:
        sys.path.insert(0, str(bot_dir))
        from rei_gemini import cleanup_conversation   # production helper, optional
        return cleanup_conversation
    except Exception:
        return None


def _fetch_netease(bot_dir: Path, song_id: int, start: int, seconds: int, dest: Path) -> dict:
    sys.path.insert(0, str(bot_dir))
    import rei_music_listen as legacy
    legacy.MAX_SECONDS = max(legacy.MAX_SECONDS, seconds)   # production caps at 90 s
    return legacy.fetch_clip(song_id, start, seconds, dest)


async def _run(a) -> dict:
    bot_dir = Path(os.environ.get("REI_BOT_DIR", str(Path.home() / "rei_bot")))
    cfg = EngineConfig(total_budget=float(os.environ.get("MCE_LISTEN_BUDGET", "280")))
    adapter = AntigravityCliAdapter(
        binary=os.environ.get("REI_GEMINI_BIN") or str(bot_dir / ".antigravity-runtime/agy"),
        cleanup=_cleanup_hook(bot_dir))
    engine = NativeAnalysisEngine([adapter], cfg)
    work = Path(tempfile.mkdtemp(prefix="rei_listen2_", dir="/tmp"))
    try:
        work.chmod(0o700)
        info: dict = {}
        if a.song_id:
            clip = await asyncio.to_thread(_fetch_netease, bot_dir, a.song_id, a.start, a.duration, work)
            if clip.get("error"):
                return clip
            path = clip.pop("path")
            info = clip
            offset = float(clip.get("clip_start") or 0)
            # The clip already starts at `offset`; analyse it whole, then report song time.
            result = await engine.analyze(path, start=0, duration=a.duration,
                                          forbidden_terms=[t for t in (clip.get("title"), clip.get("artists")) if t])
            for seg in result.segments:
                seg.start += offset
                seg.end += offset
                for e in seg.evidence:
                    e.start += offset
                    e.end += offset
            result.analysed_start += offset
            result.analysed_end += offset
        else:
            result = await engine.analyze(a.file, start=a.start, duration=a.duration)
        return to_listen_payload(result, info)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--song-id", type=int)
    src.add_argument("--file")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--duration", type=int, default=120)
    a = p.parse_args(argv)
    a.duration = max(10, min(240, a.duration))
    try:
        out = asyncio.run(_run(a))
    except Exception as exc:   # never leak cookies/URLs: type only
        out = {"error": "failed", "detail": type(exc).__name__}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not out.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
