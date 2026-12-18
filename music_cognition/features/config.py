"""Tunable parameters for feature extraction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class FeatureConfig:
    # Analysis sample rate. 22050 Hz keeps memory low and covers what the
    # features need; loudness is still measured on every original channel.
    sample_rate: int = 22050
    hop_length: int = 512
    n_fft: int = 2048
    # Hard cap on analysed audio, to protect memory on small machines.
    # 600 s of stereo float32 at 22050 Hz is ~106 MB.
    max_duration_s: Optional[float] = 600.0
    offset_s: float = 0.0
    duration_s: Optional[float] = None
    # Width of each timeline window (timestamped evidence), seconds.
    timeline_window_s: float = 1.0
    # Silence detection.
    silence_top_db: float = 50.0
    min_silence_s: float = 0.5
    # Sections: roughly one boundary per N seconds, clamped.
    section_every_s: float = 20.0
    min_sections: int = 2
    max_sections: int = 12
    # Backends. "auto" uses Essentia when importable.
    use_essentia: str = "auto"  # "auto" | "yes" | "no"
    # Which backend's tempo/key goes into ``global``.
    prefer: str = "essentia"  # "essentia" | "librosa"
    # Skip the expensive HPSS step (harmonic/percussive split).
    compute_hpss: bool = True
    # Include per-onset / per-beat time lists in the report.
    include_event_lists: bool = True
    # --- optional whale-listen style backends (heavy; worker only) ---
    # Note transcription with basic-pitch (audio -> MIDI-like notes).
    transcribe_notes: bool = False
    # Interpreter that has basic-pitch installed (falls back to
    # $BASIC_PITCH_PYTHON, then the current interpreter).
    basic_pitch_python: Optional[str] = None
    transcription_timeout_s: float = 600.0
    notes_density_window_s: float = 10.0
    notes_contour_window_s: float = 15.0
    # Write a whale-see style log-frequency spectrogram PNG here (needs Pillow).
    spectrogram_png: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)
