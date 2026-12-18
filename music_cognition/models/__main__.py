"""
命令行：python -m music_cognition.models --audio song.mp3 --features features.json [--chain features_only]

不带 GEMINI_API_KEY 时自动降级到 features_only，不会发起任何外部请求。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .factory import build_router
from .schema import AnalysisRequest, ObjectiveFeatures


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="music_cognition.models")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--features", help="ombre.music.features/v1 JSON 文件")
    ap.add_argument("--chain", help="覆盖 MUSIC_MODEL_CHAIN，例如 features_only")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    features = None
    if args.features:
        with open(args.features, encoding="utf-8") as fh:
            features = ObjectiveFeatures.from_dict(json.load(fh))
    req = AnalysisRequest(audio_path=args.audio, features=features,
                          duration_s=features.duration_s if features else None)

    async def run():
        router = build_router(args.chain)
        try:
            return await router.analyze(req)
        finally:
            await router.aclose()

    result = asyncio.run(run())
    json.dump(result.to_dict(), sys.stdout, ensure_ascii=False, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
