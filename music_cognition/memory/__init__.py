"""
music_cognition.memory — fingerprinting, similarity search and long-term music memory.
音乐指纹识别、相似性检索与长期音乐记忆。

Split by cost / 按计算成本拆分:
  * worker side (CPU heavy):  ``analyze_file`` / ``analyze_samples`` / ``analyze_asset`` -> ``AnalysisPacket``
  * VPS side (light):         ``MusicMemoryStore.ingest_packet`` / ``identify`` / ``similar`` / ``recall``

Storage never depends on an audio-understanding model: model outputs are
rows with provenance, embeddings live in named spaces.
存储与具体理解模型解耦：模型输出是带来源的行，向量存在命名空间里。
"""

from .fingerprint import (
    DESCRIPTOR_NAMES,
    DESCRIPTOR_SPACE,
    FP_ALGO,
    AnalysisPacket,
    Fingerprint,
    analyze_file,
    analyze_samples,
    fingerprint_samples,
)
from .fp_index import FingerprintIndex, FingerprintMatch
from .store import KINDS, IngestResult, MusicMemoryStore, RecordingMeta
from .adapters import analyze_asset, meta_from_asset

__all__ = [
    "AnalysisPacket", "Fingerprint", "FingerprintIndex", "FingerprintMatch", "IngestResult",
    "MusicMemoryStore", "RecordingMeta", "KINDS", "FP_ALGO", "DESCRIPTOR_SPACE", "DESCRIPTOR_NAMES",
    "analyze_file", "analyze_samples", "analyze_asset", "fingerprint_samples", "meta_from_asset",
]
