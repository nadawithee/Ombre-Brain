"""CLI: python -m music_cognition.aesthetics {demo|profile|reflect|versions} [--db PATH]"""

from __future__ import annotations

import argparse
import json

from . import tools
from .engine import AestheticEngine


def _demo(db: str) -> None:
    eng = AestheticEngine(db)
    tools._engine = eng
    print(json.dumps(tools.ingest_analysis({
        "track_id": "demo:nocturne", "title": "Nocturne (demo)", "artist": "Ombre",
        "signal": {"source": "librosa", "source_version": "0.10",
                   "features": {"loudness_lufs": -18, "dynamic_range_db": 16, "beat_regularity": 0.55,
                                "onset_rate": 2.5, "chroma_entropy": 3.2, "key_strength": 0.7,
                                "spectral_centroid_hz": 1600, "mfcc_std_mean": 22,
                                "novelty_peak_mean": 0.6, "self_similarity_mean": 0.45,
                                "onset_timing_dev_ms": 28, "clipping_ratio": 0.0}},
        "model": {"source": "demo-audio-llm", "items": [
            {"descriptor": "tension_arc", "value": 0.8, "confidence": 0.7, "t_start": 95, "t_end": 140,
             "note": "第二段逐渐堆叠，在 2:20 释放"},
            {"descriptor": "valence", "value": 0.35, "confidence": 0.6}]},
    }), ensure_ascii=False, indent=1))
    print(tools.evaluate_track("demo:nocturne", as_text=True)["text"])


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m music_cognition.aesthetics")
    ap.add_argument("cmd", choices=["demo", "profile", "reflect", "versions"])
    ap.add_argument("--db", default=":memory:")
    a = ap.parse_args()
    if a.cmd == "demo":
        return _demo(a.db)
    eng = AestheticEngine(a.db)
    out = {"profile": eng.taste_profile, "reflect": eng.reflect, "versions": eng.versions}[a.cmd]()
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
