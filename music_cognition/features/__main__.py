"""CLI: ``python -m music_cognition.features analyze song.mp3 [--summary]``.

Exit codes: 0 ok, 2 usage error, 3 audio could not be decoded, 1 other error.
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import FeatureConfig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="music_cognition.features",
                                description="Objective music feature extraction (实际检测结果)")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="analyse one audio file, print JSON")
    a.add_argument("path")
    a.add_argument("--offset", type=float, default=None, help="start at this many seconds")
    a.add_argument("--duration", type=float, default=None, help="analyse at most this many seconds")
    a.add_argument("--max-duration", type=float, default=None)
    a.add_argument("--no-essentia", action="store_true")
    a.add_argument("--no-hpss", action="store_true")
    a.add_argument("--prefer", choices=["essentia", "librosa"], default=None)
    a.add_argument("--notes", action="store_true", help="also transcribe notes with basic-pitch")
    a.add_argument("--basic-pitch-python", default=None, help="interpreter with basic-pitch installed")
    a.add_argument("--spectrogram", default=None, metavar="PNG", help="write log spectrogram PNG")
    a.add_argument("--config-json", default=None, help="full FeatureConfig as JSON")
    a.add_argument("--summary", action="store_true", help="print human summary instead of JSON")
    a.add_argument("--compact", action="store_true", help="single-line JSON")
    a.add_argument("-o", "--output", default=None, help="write JSON to this file")
    args = p.parse_args(argv)

    cfg = FeatureConfig(**json.loads(args.config_json)) if args.config_json else FeatureConfig()
    if args.offset is not None:
        cfg.offset_s = args.offset
    if args.duration is not None:
        cfg.duration_s = args.duration
    if args.max_duration is not None:
        cfg.max_duration_s = args.max_duration
    if args.no_essentia:
        cfg.use_essentia = "no"
    if args.no_hpss:
        cfg.compute_hpss = False
    if args.notes:
        cfg.transcribe_notes = True
    if args.basic_pitch_python:
        cfg.basic_pitch_python = args.basic_pitch_python
    if args.spectrogram:
        cfg.spectrogram_png = args.spectrogram
    if args.prefer:
        cfg.prefer = args.prefer

    from .extractor import AudioLoadError, extract_features
    try:
        report = extract_features(args.path, cfg)
    except AudioLoadError as exc:
        print(f"AudioLoadError: {exc}", file=sys.stderr)
        return 3
    if args.summary:
        print("\n".join(report.summary_lines()))
        for w in report.warnings:
            print(f"! {w}")
        return 0
    text = json.dumps(report.to_dict(), ensure_ascii=False,
                      indent=None if args.compact else 2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
