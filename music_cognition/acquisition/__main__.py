"""Command line entry point.

    python -m music_cognition.acquisition acquire song.flac [--export-segments]
    python -m music_cognition.acquisition acquire https://example.com/a.mp3
    python -m music_cognition.acquisition netease 123456 [--start 30] [--seconds 120]
    python -m music_cognition.acquisition resume
    python -m music_cognition.acquisition gc

Prints one JSON object. Exit code 0 on success, 2 on permanent, 3 on transient failure.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import AcquisitionConfig
from .errors import AcquisitionError
from .pipeline import AudioPipeline
from .sources import HttpSource, LocalFileSource, NeteaseSource


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m music_cognition.acquisition")
    ap.add_argument("--cache-dir")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("acquire")
    a.add_argument("source", help="local path or http(s) URL")
    a.add_argument("--export-segments", action="store_true")
    a.add_argument("--no-cache", action="store_true")
    n = sub.add_parser("netease")
    n.add_argument("song_id", type=int)
    n.add_argument("--start", type=float, default=0)
    n.add_argument("--seconds", type=float, default=None, help="default 120, max 180")
    n.add_argument("--export-segments", action="store_true")
    sub.add_parser("resume")
    sub.add_parser("gc")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, stream=sys.stderr)

    overrides = {}
    if args.cache_dir:
        overrides["cache_dir"] = args.cache_dir
    if getattr(args, "export_segments", False):
        overrides["export_segments"] = True
    cfg = AcquisitionConfig.from_env(**overrides)

    resolver = None
    if args.cmd in {"netease", "resume"}:
        from .netease_bridge import SubprocessNeteaseResolver
        resolver = SubprocessNeteaseResolver()
    pipe = AudioPipeline(cfg, netease_resolver=resolver)

    try:
        if args.cmd == "acquire":
            src = HttpSource(args.source) if args.source.startswith(("http://", "https://")) else LocalFileSource(args.source)
            out = pipe.acquire(src, use_cache=not args.no_cache).to_dict()
        elif args.cmd == "netease":
            out = pipe.acquire(NeteaseSource(args.song_id, resolver, args.start, args.seconds)).to_dict()
        elif args.cmd == "resume":
            out = {"resumed": [{"job_id": j, **(r.to_dict() if isinstance(r, AcquisitionError) else {"content_id": r.content_id})}
                               for j, r in pipe.resume_pending()]}
        else:
            out = pipe.gc()
    except AcquisitionError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False))
        return 3 if exc.transient else 2
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
