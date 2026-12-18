"""Stand-alone basic-pitch note transcription runner.

Adapted from whale-listen (https://github.com/migratorywhale/whale-listen,
``whale_listen.py`` @ ffc2985, MIT License, Copyright (c) 2026 migratorywhale).

This file imports nothing from ``music_cognition`` so that it can run under a
*different* Python interpreter (``FeatureConfig.basic_pitch_python``), e.g. a
Python 3.11 venv that holds basic-pitch + onnxruntime while the main worker
runs a newer Python.

Usage::

    python _basic_pitch_runner.py audio.wav  > notes.json

Prints ``{"model": ..., "basic_pitch": ..., "notes": [...]}`` on stdout.
"""

from __future__ import annotations

import json
import os
import sys


def _quiet():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import logging
    logging.getLogger().setLevel(logging.ERROR)


def _patch_scipy():
    # basic-pitch uses a legacy scipy path; patch before importing it.
    import scipy.signal
    from scipy.signal.windows import gaussian as _gaussian
    if not hasattr(scipy.signal, "gaussian"):
        scipy.signal.gaussian = _gaussian


def find_model():
    """Prefer the ONNX model bundled with basic-pitch (no TensorFlow needed)."""
    import pathlib
    from basic_pitch import ICASSP_2022_MODEL_PATH
    onnx = pathlib.Path(ICASSP_2022_MODEL_PATH).parent / "nmp.onnx"
    return onnx if onnx.exists() else pathlib.Path(ICASSP_2022_MODEL_PATH)


def transcribe(path: str) -> dict:
    _quiet()
    _patch_scipy()
    import pretty_midi
    from basic_pitch.inference import predict

    model = find_model()
    _, midi_data, _ = predict(str(path), model)
    notes = []
    for inst in midi_data.instruments:
        for note in inst.notes:
            notes.append({
                "pitch": int(note.pitch),
                "note_name": pretty_midi.note_number_to_name(note.pitch),
                "start": round(float(note.start), 3),
                "end": round(float(note.end), 3),
                "duration": round(float(note.end - note.start), 3),
                "velocity": int(note.velocity),
            })
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    try:
        from importlib.metadata import version
        bp_version = version("basic-pitch")
    except Exception:
        bp_version = "unknown"
    return {"model": f"basic-pitch ICASSP-2022 ({model.name})", "basic_pitch": bp_version,
            "notes": notes}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: _basic_pitch_runner.py AUDIO", file=sys.stderr)
        return 2
    if not os.path.isfile(argv[0]):
        print(f"not found: {argv[0]}", file=sys.stderr)
        return 3
    # basic-pitch / TF may print to stdout; keep stdout for our JSON only.
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        result = transcribe(argv[0])
    finally:
        sys.stdout = real_stdout
    json.dump(result, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
