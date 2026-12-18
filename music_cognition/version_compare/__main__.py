"""
CLI:  python -m music_cognition.version_compare REF CAND [CAND ...] [options]

Examples
  python -m music_cognition.version_compare gould1955.flac gould1981.flac
  python -m music_cognition.version_compare a.mp3 b.mp3 c.mp3 --json out.json --db vc.sqlite
"""

from __future__ import annotations

import argparse
import json
import sys

from .compare import CompareOptions
from .engine import compare_files, compare_many
from .features import FeatureParams
from .render import render_markdown


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="version_compare", description="比较同一作品的不同演奏版本")
    ap.add_argument("files", nargs="+", help="first file is the reference")
    ap.add_argument("--json", help="write full report JSON here")
    ap.add_argument("--db", help="SQLite path to store features and findings")
    ap.add_argument("--work-id", help="group these recordings under one work id")
    ap.add_argument("--segment-s", type=float, default=15.0)
    ap.add_argument("--sections", help="comma-separated section starts in reference seconds")
    ap.add_argument("--frame-rate", type=float, default=10.0, help="analysis fps (lower = less memory)")
    ap.add_argument("--max-duration", type=float, default=20 * 60)
    ap.add_argument("--alignment", action="store_true", help="include the alignment path in JSON")
    args = ap.parse_args(argv)
    if len(args.files) < 2:
        ap.error("need at least two files")

    opts = CompareOptions(
        segment_s=args.segment_s, include_alignment=args.alignment,
        segment_bounds_s=[float(x) for x in args.sections.split(",")] if args.sections else None)
    fp = FeatureParams(frame_rate=args.frame_rate)
    store = None
    if args.db:
        from .store import VersionStore
        store = VersionStore(args.db)
    kw = dict(options=opts, feature_params=fp, store=store, work_id=args.work_id,
              max_duration_s=args.max_duration)
    if len(args.files) == 2:
        rep = compare_files(args.files[0], args.files[1], **kw)
        sys.stdout.write(render_markdown(rep))
        payload = rep.to_dict(include_alignment=args.alignment)
    else:
        multi = compare_many(args.files, 0, **kw)
        for r in multi.reports:
            sys.stdout.write(render_markdown(r) + "\n")
        payload = multi.to_dict()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
