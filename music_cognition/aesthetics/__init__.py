"""AI independent music aesthetics (Ombre Musical Cognition Engine, module 4).

Public surface:

    from music_cognition.aesthetics import AestheticEngine, Observation, Layer

The engine forms its *own* aesthetic judgment from model-agnostic
descriptors, keeps user feedback in a separate, bounded channel, and
evolves its taste through versioned reflection cycles. Every output is
split into three layers: detected facts, model inferences, and the
engine's subjective aesthetic evaluation.
"""

from .descriptors import CANONICAL_DESCRIPTORS, Layer, Observation
from .engine import AestheticEngine, EngineConfig
from .report import format_judgment_text

__all__ = [
    "AestheticEngine",
    "EngineConfig",
    "Observation",
    "Layer",
    "CANONICAL_DESCRIPTORS",
    "format_judgment_text",
]
