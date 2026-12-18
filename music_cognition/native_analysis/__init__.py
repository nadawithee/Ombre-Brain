"""Native audio-understanding analysis with timestamped auditory evidence.

Every claim this package produces is a *model inference* (``Provenance.MODEL_INFERENCE``).
It never emits objective detections or aesthetic judgements; those belong to other
modules. The audio-understanding model sits behind :class:`AudioModelAdapter`, so it
can be swapped without touching stored results (results keep the model id with them).
"""
from .schema import (
    AnalysisResult, Evidence, EvidenceCategory, Provenance, SegmentResult, DetectedContext,
)
from .engine import NativeAnalysisEngine, EngineConfig
from .adapters.base import AudioModelAdapter, AdapterError, AdapterErrorKind, ModelOutput

__all__ = [
    "AnalysisResult", "Evidence", "EvidenceCategory", "Provenance", "SegmentResult",
    "DetectedContext", "NativeAnalysisEngine", "EngineConfig", "AudioModelAdapter",
    "AdapterError", "AdapterErrorKind", "ModelOutput",
]
SCHEMA_VERSION = "1.0"
