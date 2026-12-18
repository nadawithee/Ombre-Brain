"""Optional Essentia features, used to cross-check librosa.

Essentia is not required: if ``import essentia`` fails, the extractor runs
librosa only and records that in ``extractors``.
"""

from __future__ import annotations

import numpy as np

from .schema import Measurement

ESSENTIA_SR = 44100


def available() -> bool:
    try:
        import essentia  # noqa: F401
        import essentia.standard  # noqa: F401
        return True
    except Exception:
        return False


def version() -> str | None:
    try:
        import essentia
        return getattr(essentia, "__version__", "unknown")
    except Exception:
        return None


def extract(y_mono: np.ndarray, sr: int) -> dict:
    """Run Essentia rhythm/key/danceability on a mono float signal."""
    import essentia
    import essentia.standard as es

    try:  # Essentia prints INFO lines on import/first use; keep logs clean.
        essentia.log.infoActive = False
    except Exception:
        pass

    if sr != ESSENTIA_SR:
        import librosa
        y = librosa.resample(y_mono, orig_sr=sr, target_sr=ESSENTIA_SR)
    else:
        y = y_mono
    y = np.ascontiguousarray(y, dtype=np.float32)
    g: dict[str, Measurement] = {}
    warnings: list[str] = []
    beats: list[float] = []

    try:
        bpm, ticks, conf, _, _ = es.RhythmExtractor2013(method="multifeature")(y)
        # Essentia's multifeature confidence is in [0, 5.32]; > 3.5 is "excellent".
        g["tempo"] = Measurement(round(float(bpm), 2), "bpm",
                                 "essentia.RhythmExtractor2013(multifeature)",
                                 confidence=round(float(np.clip(conf / 5.32, 0, 1)), 3),
                                 alternatives=[round(float(bpm) / 2, 2), round(float(bpm) * 2, 2)],
                                 notes=f"raw beats confidence {float(conf):.2f} on 0-5.32 scale")
        beats = [round(float(t), 3) for t in ticks]
    except Exception as exc:
        warnings.append(f"essentia: rhythm failed: {exc}")

    for profile in ("bgate", "temperley"):
        try:
            key, scale, strength = es.KeyExtractor(profileType=profile, sampleRate=ESSENTIA_SR)(y)
            g["key"] = Measurement(f"{key} {scale}", "", f"essentia.KeyExtractor({profile})",
                                   confidence=round(float(strength), 3))
            break
        except Exception as exc:
            warnings.append(f"essentia: key ({profile}) failed: {exc}")

    try:
        dance, _ = es.Danceability(sampleRate=ESSENTIA_SR)(y)
        g["danceability"] = Measurement(round(float(dance), 3), "DFA score (0-3)",
                                        "essentia.Danceability (detrended fluctuation analysis)",
                                        notes="signal-level rhythmic regularity, not a taste judgement")
    except Exception as exc:
        warnings.append(f"essentia: danceability failed: {exc}")

    return {"global": g, "beats": beats, "warnings": warnings}
