"""
music_cognition.models —— 音频理解模型适配层（第 9 项）。

    from music_cognition.models import build_router, AnalysisRequest, ObjectiveFeatures
    router = build_router()
    result = await router.analyze(AnalysisRequest(audio_path, features=ObjectiveFeatures.from_dict(feat_json)))
    result.to_dict()   # detected / inferred / aesthetic 三层分开
"""

from .adapters.base import AudioModelAdapter, Capabilities, CostTier
from .adapters.features_only import FeaturesOnlyAdapter
from .adapters.gemini import GeminiAudioAdapter
from .adapters.mock import MockAudioAdapter
from .adapters.openai_compat import OpenAICompatAudioAdapter
from .confidence import ConfidenceScorer
from .errors import AdapterError, AllAdaptersFailed
from .factory import build_router
from .hallucination import HallucinationDetector
from .router import ModelRouter, RouterConfig
from .schema import (
    SCHEMA_VERSION,
    AnalysisRequest,
    Claim,
    ClaimKind,
    ModelAnalysis,
    ObjectiveFeatures,
    VerifiedAnalysis,
    VerifiedClaim,
    Verdict,
)

__all__ = [n for n in dir() if not n.startswith("_")]
