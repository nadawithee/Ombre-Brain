# ============================================================
# music_cognition.memory.adapters — glue to sibling modules
# 与其它子模块的对接（鸭子类型，不强依赖其实现）
#
# acquisition: ``AudioPipeline.acquire(source) -> AudioAsset``. We only read
# a few attributes so this module keeps working if that class evolves.
# 只读取 AudioAsset 的少数属性，避免与采集模块强耦合。
# ============================================================

from __future__ import annotations

from typing import Any

from .fingerprint import AnalysisPacket, analyze_file
from .store import RecordingMeta

_PATH_ATTRS = ("normalized_path", "wav_path", "path", "local_path", "file_path")


def _first(obj: Any, names: tuple[str, ...]):
    for n in names:
        v = getattr(obj, n, None) if not isinstance(obj, dict) else obj.get(n)
        if v:
            return v
    return None


def analyze_asset(asset: Any, max_seconds: float | None = 900.0) -> AnalysisPacket:
    """
    Run fingerprint + descriptor analysis on an acquisition ``AudioAsset``
    (or any object / dict exposing a local audio path).
    对采集模块产出的 AudioAsset 做指纹与描述子分析。
    """
    path = _first(asset, _PATH_ATTRS)
    if not path:
        raise ValueError("asset has no local audio path attribute "
                         f"(looked for {', '.join(_PATH_ATTRS)})")
    packet = analyze_file(path, max_seconds=max_seconds)
    sha = _first(asset, ("sha256", "content_id"))
    if sha:
        packet.extra["asset_sha256"] = str(sha)
    return packet


def meta_from_asset(asset: Any, **overrides) -> RecordingMeta:
    """Best-effort metadata mapping from an AudioAsset. 尽力从 AudioAsset 映射元数据。"""
    md = _first(asset, ("metadata", "meta", "tags")) or {}
    get = (lambda k: md.get(k)) if isinstance(md, dict) else (lambda k: getattr(md, k, None))
    meta = RecordingMeta(
        title=_first(asset, ("title",)) or get("title"),
        artist=_first(asset, ("artist",)) or get("artist"),
        album=_first(asset, ("album",)) or get("album"),
        source=_first(asset, ("source_kind", "source_type", "origin")),
        source_ref=_first(asset, ("source_ref", "source_id", "file_unique_id")),
    )
    for k, v in overrides.items():
        setattr(meta, k, v)
    return meta
