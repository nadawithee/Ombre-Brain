"""Log-frequency spectrogram picture for vision-capable models.

Adapted from whale-see (``whale_see.py`` in
https://github.com/migratorywhale/whale-listen @ ffc2985, MIT License,
Copyright (c) 2026 migratorywhale). Glides, hums and voices that have no
discrete notes show up as slanted or flat lines that an image model can read.

Requires Pillow (optional dependency). Time 0 on the picture is the start of
the analysed window; the axis labels show absolute file time.
"""

from __future__ import annotations

import numpy as np


def available() -> bool:
    try:
        import PIL  # noqa: F401
        return True
    except Exception:
        return False


def spectrogram_db(y, sr, n_fft=4096, hop=256, max_columns=4000):
    """Magnitude spectrogram in dB -> (db[freq, time], freqs).

    Frames are computed one column at a time in blocks so memory stays bounded
    for long files; at most ``max_columns`` columns are kept (enough for any
    picture width), which caps memory regardless of duration.
    """
    win = np.hanning(n_fft).astype(np.float32)
    pad = np.concatenate([np.zeros(n_fft // 2, np.float32), y.astype(np.float32),
                          np.zeros(n_fft // 2, np.float32)])
    n = max(1, 1 + (len(pad) - n_fft) // hop)
    starts = np.linspace(0, (n - 1) * hop, min(n, max_columns)).astype(int)
    cols = []
    for b in range(0, len(starts), 512):
        idx = np.arange(n_fft)[None, :] + starts[b:b + 512, None]
        cols.append(np.abs(np.fft.rfft(pad[idx] * win, axis=1)).astype(np.float32))
    mag = np.concatenate(cols, axis=0).T
    return 20 * np.log10(mag + 1e-6), np.fft.rfftfreq(n_fft, 1 / sr)


def render(y, sr, out_path, min_hz=40.0, max_hz=6000.0, width=1700, height=520,
           time_offset_s=0.0):
    """Write a PNG. Returns metadata dict."""
    from PIL import Image, ImageDraw

    db, freqs = spectrogram_db(y, sr)
    dur = len(y) / sr
    max_hz = min(max_hz, sr / 2)

    row_hz = np.geomspace(max_hz, min_hz, height)
    rows = np.clip(np.searchsorted(freqs, row_hz), 0, len(freqs) - 1)
    cols = np.clip(np.linspace(0, db.shape[1] - 1, width).astype(int), 0, db.shape[1] - 1)
    img = db[rows][:, cols]

    hi = np.percentile(img, 99.7)
    lo = max(np.percentile(img, 35), hi - 70.0)
    g = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    r = (255 * np.clip(2.2 * g - 1.2, 0, 1)).astype(np.uint8)
    gr = (255 * np.clip(1.6 * g - 0.3, 0, 1)).astype(np.uint8)
    b = (40 + 215 * np.clip(1.3 * g, 0, 1)).astype(np.uint8)

    left, top = 56, 8
    canvas = Image.new("RGB", (width + left + 8, height + top + 26), (8, 10, 24))
    canvas.paste(Image.fromarray(np.dstack([r, gr, b])), (left, top))
    d = ImageDraw.Draw(canvas)
    for hz in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if min_hz <= hz <= max_hz:
            yy = top + int(np.argmin(np.abs(row_hz - hz)))
            d.line([(left, yy), (left + width, yy)], fill=(70, 80, 110), width=1)
            d.text((4, yy - 6), f"{hz}Hz" if hz < 1000 else f"{hz // 1000}kHz", fill=(170, 180, 210))
    step = 1 if dur <= 30 else (5 if dur <= 150 else 30)
    s = 0
    while s <= dur:
        xx = left + int(s / max(dur, 1e-6) * width)
        d.line([(xx, top + height), (xx, top + height + 5)], fill=(170, 180, 210), width=1)
        if (s // step) % 2 == 0:
            d.text((xx - 6, top + height + 8), f"{s + time_offset_s:g}s", fill=(170, 180, 210))
        s += step
    canvas.save(out_path)
    return {"path": str(out_path), "kind": "log_spectrogram_png", "min_hz": min_hz,
            "max_hz": max_hz, "width": canvas.width, "height": canvas.height,
            "start_s": time_offset_s, "end_s": round(time_offset_s + dur, 3),
            "method": "whale-see style log-frequency STFT (n_fft=4096, hop=256)"}
