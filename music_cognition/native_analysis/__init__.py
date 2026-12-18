"""Native audio listening (module 3): the Antigravity CLI ``agy`` provider for the
``music_cognition.models`` router, plus the bot-facing entry point.

Everything here is *model inference*. Fallback, retries, budgets, hallucination checks and
confidence are owned by ``music_cognition.models`` (module 9); this package only listens.

    MUSIC_ADAPTER_MODULES=music_cognition.native_analysis.provider
    MUSIC_MODEL_CHAIN=agy,gemini,features_only
"""
from .provider import AntigravityCliProvider, agy_settings, parse_stream
from .whale import features_from_whale_listen

__all__ = ["AntigravityCliProvider", "agy_settings", "parse_stream", "features_from_whale_listen"]
