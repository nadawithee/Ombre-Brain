"""Command line: analyse a local audio file. Prints ONE JSON object as the last stdout line.

    python -m music_cognition.native_analysis song.mp3 --start 30 --duration 120 --adapter agy
    python -m music_cognition.native_analysis song.mp3 --adapter mock          # offline demo
    python -m music_cognition.native_analysis song.mp3 --detected whale.json   # cross-check

``--format listen`` prints the legacy rei_music_listen shape for drop-in use by the bot.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .adapters.base import AudioModelAdapter
from .adapters.mock import MockAdapter
from .compat import to_listen_payload
from .engine import EngineConfig, NativeAnalysisEngine
from .schema import DetectedContext


def build_adapters(names: list[str]) -> list[AudioModelAdapter]:
    adapters: list[AudioModelAdapter] = []
    for name in names:
        if name == "mock":
            adapters.append(MockAdapter())
        elif name in ("agy", "antigravity_cli"):
            from .adapters.antigravity_cli import AntigravityCliAdapter
            adapters.append(AntigravityCliAdapter())
        elif name in ("gemini-api", "gemini_api"):
            from .adapters.gemini_api import GeminiApiAdapter
            adapters.append(GeminiApiAdapter())
        else:
            raise SystemExit(f"unknown adapter: {name}")
    return adapters


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="music_cognition.native_analysis")
    p.add_argument("audio")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--adapter", action="append", default=None,
                   help="adapter chain in fallback order (repeatable): agy, gemini-api, mock")
    p.add_argument("--allow-billable", action="store_true")
    p.add_argument("--detected", help="whale-listen notes JSON for cross-checking")
    p.add_argument("--forbid", action="append", default=[], help="title/artist the model must not 'know'")
    p.add_argument("--language", default="Chinese")
    p.add_argument("--budget", type=float, default=None, help="total seconds (default 280)")
    p.add_argument("--format", choices=["full", "listen"], default="full")
    a = p.parse_args(argv)
    cfg = EngineConfig(allow_billable=a.allow_billable, language=a.language)
    if a.budget:
        cfg.total_budget = a.budget
    detected = None
    if a.detected:
        with open(a.detected, encoding="utf-8") as f:
            detected = DetectedContext.from_whale_listen(json.load(f))
    engine = NativeAnalysisEngine(build_adapters(a.adapter or ["agy"]), cfg)
    try:
        result = asyncio.run(engine.analyze(a.audio, start=a.start, duration=a.duration,
                                            detected=detected, forbidden_terms=a.forbid))
        out = to_listen_payload(result) if a.format == "listen" else result.to_dict()
    except Exception as exc:   # never leak paths/secrets: type only
        out = {"error": "failed", "detail": type(exc).__name__}
    print(json.dumps(out, ensure_ascii=False))
    return 0 if not out.get("error") and out.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
