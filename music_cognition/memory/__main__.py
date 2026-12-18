# ============================================================
# python -m music_cognition.memory <command>
#
#   analyze  AUDIO -o packet.json         (worker: heavy, no DB)
#   ingest   packet.json|AUDIO [--title ...] (VPS: light; AUDIO analyzes locally)
#   identify packet.json|AUDIO            (who is this?)
#   similar  RECORDING_ID [-k N]
#   recall   RECORDING_ID
#   observe  RECORDING_ID KIND ASPECT TEXT --source S [--confidence C] [--t START END]
#   remember RECORDING_ID TEXT [--salience S]
#   stats
#
# Data dir: --data or $MUSIC_MEMORY_DIR (default ./data/music_memory)
# ============================================================

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .fingerprint import AnalysisPacket, analyze_file
from .store import MusicMemoryStore, RecordingMeta


def _packet(arg: str) -> AnalysisPacket:
    p = Path(arg)
    if p.suffix.lower() == ".json":
        return AnalysisPacket.from_dict(json.loads(p.read_text(encoding="utf-8")))
    return analyze_file(p)


def _dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="music_cognition.memory")
    ap.add_argument("--data", default=os.environ.get("MUSIC_MEMORY_DIR", "data/music_memory"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze")
    a.add_argument("audio")
    a.add_argument("-o", "--out")
    a.add_argument("--max-seconds", type=float, default=900.0)

    i = sub.add_parser("ingest")
    i.add_argument("packet")
    for f in ("title", "artist", "performer", "album", "source", "source_ref", "work_title", "composer"):
        i.add_argument(f"--{f.replace('_', '-')}", dest=f)
    i.add_argument("--listener", help="also record a listening event by this listener")

    d = sub.add_parser("identify")
    d.add_argument("packet")
    d.add_argument("-k", type=int, default=5)

    s = sub.add_parser("similar")
    s.add_argument("recording_id", type=int)
    s.add_argument("-k", type=int, default=10)

    r = sub.add_parser("recall")
    r.add_argument("recording_id", type=int)
    r.add_argument("--ombre", action="store_true", help="print the Ombre Brain payload instead")

    o = sub.add_parser("observe")
    o.add_argument("recording_id", type=int)
    o.add_argument("kind", choices=["detected", "inferred", "aesthetic"])
    o.add_argument("aspect")
    o.add_argument("text")
    o.add_argument("--source", required=True)
    o.add_argument("--confidence", type=float)
    o.add_argument("--t", nargs=2, type=float, metavar=("START", "END"))

    m = sub.add_parser("remember")
    m.add_argument("recording_id", type=int)
    m.add_argument("text")
    m.add_argument("--salience", type=float, default=0.5)

    sub.add_parser("stats")

    args = ap.parse_args(argv)

    if args.cmd == "analyze":
        pk = analyze_file(args.audio, max_seconds=args.max_seconds)
        js = json.dumps(pk.to_dict(), ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(js, encoding="utf-8")
            print(f"wrote {args.out}: {len(pk.fingerprint)} hashes, {pk.duration_s:.1f}s", file=sys.stderr)
        else:
            print(js)
        return 0

    store = MusicMemoryStore(args.data)
    try:
        if args.cmd == "ingest":
            meta = RecordingMeta(**{f: getattr(args, f) for f in
                                    ("title", "artist", "performer", "album", "source", "source_ref",
                                     "work_title", "composer")})
            res = store.ingest_packet(_packet(args.packet), meta)
            if args.listener:
                store.add_listening_event(res.recording_id, listener=args.listener, channel=meta.source)
            _dump(res.to_dict())
        elif args.cmd == "identify":
            _dump(store.identify(_packet(args.packet).fingerprint, top_k=args.k))
        elif args.cmd == "similar":
            _dump(store.similar(args.recording_id, k=args.k))
        elif args.cmd == "recall":
            _dump(store.ombre_payload(args.recording_id) if args.ombre else store.recall(args.recording_id))
        elif args.cmd == "observe":
            oid = store.add_observation(args.recording_id, args.kind, args.aspect, args.text,
                                        source=args.source, confidence=args.confidence,
                                        t_start=args.t[0] if args.t else None,
                                        t_end=args.t[1] if args.t else None)
            _dump({"observation_id": oid})
        elif args.cmd == "remember":
            _dump({"memory_id": store.add_memory(args.text, recording_id=args.recording_id,
                                                 salience=args.salience)})
        elif args.cmd == "stats":
            _dump(store.stats())
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
