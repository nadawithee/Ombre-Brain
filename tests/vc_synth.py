"""Synthetic performances for version-comparison tests (deterministic)."""

import numpy as np

SR = 22050


def piece(n_sections=4, notes_per_section=16, seed=7):
    """A 'score': list of sections, each a list of (midi_notes, beats)."""
    rng = np.random.default_rng(seed)
    roots = [60, 65, 67, 57, 62, 64, 69, 59]
    score = []
    for s in range(n_sections):
        sec = []
        root = roots[s % len(roots)]
        for i in range(notes_per_section):
            third = 4 if rng.random() > 0.4 else 3
            mel = root + 12 + int(rng.choice([0, 2, 4, 5, 7, 9, 11]))
            sec.append(([root - 12, root + third, root + 7, mel], 1.0))
            if i % 4 == 3:
                root = int(rng.choice(roots))
        score.append(sec)
    return score


def render(score, bpm=120.0, transpose=0, a4=440.0, gain=0.3, sections=None,
           tempo_curve=None, brightness=1.0, noise=0.002, seed=1):
    """Render ``score`` to mono audio. ``sections`` picks/reorders sections.
    ``tempo_curve(beat_position)`` -> multiplier on bpm."""
    rng = np.random.default_rng(seed)
    order = range(len(score)) if sections is None else sections
    events = []
    t, beat = 0.0, 0.0
    for si in order:
        for notes, beats in score[si]:
            mult = tempo_curve(beat) if tempo_curve else 1.0
            dur = beats * 60.0 / (bpm * mult)
            events.append((t, dur, notes))
            t += dur
            beat += beats
    total = t + 0.5
    y = np.zeros(int(total * SR) + 1, np.float32)
    n_h = 6
    for start, dur, notes in events:
        n = int(dur * SR)
        tt = np.arange(n) / SR
        env = np.minimum(1.0, tt / 0.01) * np.exp(-2.5 * tt)
        sig = np.zeros(n)
        for m in notes:
            f0 = a4 * 2 ** ((m + transpose - 69) / 12)
            for h in range(1, n_h + 1):
                if f0 * h > SR / 2:
                    break
                sig += (h ** -(1.6 / brightness)) * np.sin(2 * np.pi * f0 * h * tt)
        i0 = int(start * SR)
        y[i0:i0 + n] += (gain * env * sig / len(notes)).astype(np.float32)
    y += noise * rng.standard_normal(len(y)).astype(np.float32)
    return y
