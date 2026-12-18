"""Optional note-level transcription (basic-pitch) and its structural analysis.

Ideas and analysis adapted from whale-listen
(https://github.com/migratorywhale/whale-listen, MIT License,
Copyright (c) 2026 migratorywhale): MIDI-like note JSON, note density map,
pitch contour, simultaneous-note "chords" and silence gaps.

basic-pitch is a small neural *transcription* model (audio -> notes). Its
output is still a detection of what is in the signal, not an interpretation,
so it stays under ``provenance = "detected"``; but because it is model-based,
the report names the detector and the downstream verifier (item 3) should
treat it as noisier than DSP features: polyphonic mixes, drums and vocals
produce spurious notes.

basic-pitch always runs in a child process (it may pull TensorFlow, and is
heavy). The child can use a different interpreter, because basic-pitch
currently installs cleanly only on Python <= 3.11.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from typing import Optional

import numpy as np

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_basic_pitch_runner.py")
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class TranscriptionUnavailable(RuntimeError):
    pass


def basic_pitch_python(cfg_python: Optional[str] = None) -> str:
    return cfg_python or os.environ.get("BASIC_PITCH_PYTHON") or sys.executable


def available(cfg_python: Optional[str] = None) -> bool:
    py = basic_pitch_python(cfg_python)
    try:
        r = subprocess.run([py, "-c", "import basic_pitch, pretty_midi"], capture_output=True,
                           timeout=120)
        return r.returncode == 0
    except Exception:
        return False


def transcribe(wav_path: str, python: Optional[str] = None, timeout_s: float = 600) -> dict:
    """Run basic-pitch on ``wav_path`` in a child process; returns runner JSON."""
    py = basic_pitch_python(python)
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "1")
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        r = subprocess.run([py, "-I", RUNNER, wav_path], capture_output=True, text=True,
                           timeout=timeout_s, env=env)
    except FileNotFoundError as exc:
        raise TranscriptionUnavailable(f"interpreter not found: {py}") from exc
    except subprocess.TimeoutExpired as exc:
        raise TranscriptionUnavailable(f"basic-pitch exceeded {timeout_s}s") from exc
    if r.returncode != 0:
        tail = (r.stderr or "").strip().splitlines()
        msg = tail[-1] if tail else f"exit {r.returncode}"
        if "No module named" in (r.stderr or ""):
            raise TranscriptionUnavailable(f"basic-pitch not installed for {py}: {msg}")
        raise TranscriptionUnavailable(f"basic-pitch failed: {msg}")
    return json.loads(r.stdout)


def shift_notes(notes: list, offset_s: float) -> list:
    if not offset_s:
        return notes
    out = []
    for n in notes:
        n = dict(n)
        n["start"] = round(n["start"] + offset_s, 3)
        n["end"] = round(n["end"] + offset_s, 3)
        out.append(n)
    return out


def analyze_notes(notes: list, duration_s: float, start_s: float = 0.0,
                  density_window_s: float = 10.0, contour_window_s: float = 15.0,
                  chord_tolerance_s: float = 0.05, min_gap_s: float = 0.5,
                  max_chords: int = 200) -> dict:
    """Structured version of whale-listen's ``analyze()`` report.

    All times are absolute (seconds in the source file).
    """
    end_s = start_s + duration_s
    if not notes:
        return {"total_notes": 0, "notes_per_second": 0.0}
    pitches = np.array([n["pitch"] for n in notes])
    vel = np.array([n["velocity"] for n in notes])
    dur = np.array([n["duration"] for n in notes])
    lo, hi = min(notes, key=lambda n: n["pitch"]), max(notes, key=lambda n: n["pitch"])

    pc_hist = np.bincount(pitches % 12, weights=dur, minlength=12)
    pc_hist = pc_hist / pc_hist.sum() if pc_hist.sum() > 0 else pc_hist

    density = []
    t = start_s
    while t < end_s:
        c = int(sum(1 for n in notes if t <= n["start"] < t + density_window_s))
        density.append({"start": round(t, 2), "end": round(min(t + density_window_s, end_s), 2),
                         "notes": c})
        t += density_window_s

    contour = []
    t = start_s
    while t < end_s:
        seg = [n["pitch"] for n in notes if t <= n["start"] < t + contour_window_s]
        if seg:
            contour.append({"start": round(t, 2), "end": round(min(t + contour_window_s, end_s), 2),
                            "avg_pitch": round(float(np.mean(seg)), 1), "min_pitch": int(min(seg)),
                            "max_pitch": int(max(seg)), "n": len(seg)})
        t += contour_window_s

    # Simultaneous onsets (within tolerance) -> "chords".
    chords = []
    i = 0
    while i < len(notes):
        cluster = [notes[i]]
        j = i + 1
        while j < len(notes) and abs(notes[j]["start"] - notes[i]["start"]) < chord_tolerance_s:
            cluster.append(notes[j])
            j += 1
        if len(cluster) >= 2:
            chords.append({"t": cluster[0]["start"],
                           "notes": [n["note_name"] for n in sorted(cluster, key=lambda n: n["pitch"])]})
        i = max(j, i + 1)

    # Gaps between consecutive notes (silence in the note layer, not the audio).
    gaps = []
    latest_end = notes[0]["end"]
    if notes[0]["start"] - start_s > min_gap_s:
        gaps.append({"start": round(start_s, 3), "end": notes[0]["start"],
                     "duration": round(notes[0]["start"] - start_s, 3)})
    for n in notes[1:]:
        if n["start"] - latest_end > min_gap_s:
            gaps.append({"start": round(latest_end, 3), "end": n["start"],
                         "duration": round(n["start"] - latest_end, 3)})
        latest_end = max(latest_end, n["end"])
    gaps.sort(key=lambda g: -g["duration"])

    return {
        "total_notes": len(notes),
        "notes_per_second": round(len(notes) / max(duration_s, 1e-6), 3),
        "pitch_range": {"low": lo["note_name"], "low_midi": lo["pitch"],
                        "high": hi["note_name"], "high_midi": hi["pitch"]},
        "most_common": [{"note": k, "count": v} for k, v in
                        Counter(n["note_name"] for n in notes).most_common(5)],
        "pitch_class_histogram": {pc: round(float(v), 4) for pc, v in zip(PITCH_CLASSES, pc_hist)},
        "velocity": {"min": int(vel.min()), "max": int(vel.max()), "mean": round(float(vel.mean()), 1)},
        "note_duration_s": {"min": round(float(dur.min()), 3), "max": round(float(dur.max()), 3),
                            "mean": round(float(dur.mean()), 3)},
        "density": {"window_s": density_window_s, "windows": density},
        "pitch_contour": {"window_s": contour_window_s, "windows": contour},
        "chords": {"count": len(chords), "items": chords[:max_chords],
                   "truncated": len(chords) > max_chords},
        "gaps": gaps[:20],
    }
