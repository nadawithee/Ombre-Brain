# ============================================================
# Package: music_cognition.brain_mcp — Ombre Musical Cognition Engine
#          (Ombre Brain side: MCP interface + memory integration)
# 包：music_cognition —— 音乐感知引擎在 Ombre Brain 侧的部分
#
# This package is deliberately LIGHT: no audio decoding, no
# librosa/essentia, no model calls. Heavy analysis runs in a
# separate worker and pushes results here through the ingest
# contract (schema.AnalysisIngest). This process only stores,
# links and serves those results.
# 本包刻意保持轻量：不解码音频、不跑 librosa/essentia、不调模型。
# 重计算在独立 worker 里完成，通过 ingest 契约推送结果，
# 这里只负责存储、关联记忆和提供 MCP 查询。
# ============================================================

from .schema import (
    SCHEMA_VERSION,
    AnalysisIngest,
    Claim,
    ClaimKind,
    Evidence,
    ListeningEventIn,
    Producer,
    TrackRef,
)
from .store import MusicStore
from .bridge import MusicMemoryBridge
from .service import MusicCognitionService, build_service_from_config

__all__ = [
    "SCHEMA_VERSION",
    "AnalysisIngest",
    "Claim",
    "ClaimKind",
    "Evidence",
    "ListeningEventIn",
    "Producer",
    "TrackRef",
    "MusicStore",
    "MusicMemoryBridge",
    "MusicCognitionService",
    "build_service_from_config",
]
