"""Objective music feature extraction (实际检测结果).

Public API::

    from music_cognition.features import extract_features, FeatureConfig
    report = extract_features("song.wav", FeatureConfig(max_duration_s=300))
    data = report.to_dict()          # JSON-serialisable, schema ombre.music.features/v1

    # Crash/OOM-isolated run (for queue workers):
    from music_cognition.features import run_isolated
    data = run_isolated("song.wav", timeout_s=300)

Heavy imports (librosa, essentia) happen lazily inside the functions, so
importing this package is cheap on the lightweight VPS process.
"""

from .config import FeatureConfig
from .schema import ENGINE_VERSION, PROVENANCE, PROVENANCE_LABEL, SCHEMA_ID, FeatureReport, Measurement


def extract_features(path, cfg=None):
    from .extractor import extract_features as _impl
    return _impl(path, cfg)


def extract_features_from_asset(asset, cfg=None):
    """Analyse an ``AudioAsset`` from ``music_cognition.acquisition``.

    Duck-typed so this package does not import the acquisition module: uses
    the first of ``wav_path`` / ``path`` / ``local_path`` / ``file_path``.
    The asset's own id (if any) is kept in ``report.source["asset_id"]``.
    """
    path = None
    for attr in ("wav_path", "path", "local_path", "file_path"):
        val = getattr(asset, attr, None) if not isinstance(asset, dict) else asset.get(attr)
        if val:
            path = str(val)
            break
    if path is None:
        raise TypeError("asset has no wav_path/path/local_path/file_path")
    report = extract_features(path, cfg)
    asset_id = getattr(asset, "id", None) if not isinstance(asset, dict) else asset.get("id")
    asset_id = asset_id or (getattr(asset, "sha256", None) if not isinstance(asset, dict) else asset.get("sha256"))
    if asset_id:
        report.source["asset_id"] = str(asset_id)
    return report


def to_ingest_payload(report, track=None, analysis_id=None):
    from .brain_payload import to_ingest_payload as _impl
    return _impl(report, track, analysis_id)


def run_isolated(path, cfg=None, timeout_s=600, memory_limit_mb=None):
    from .worker import run_isolated as _impl
    return _impl(path, cfg, timeout_s=timeout_s, memory_limit_mb=memory_limit_mb)


__all__ = [
    "ENGINE_VERSION", "PROVENANCE", "PROVENANCE_LABEL", "SCHEMA_ID",
    "FeatureConfig", "FeatureReport", "Measurement", "extract_features",
    "extract_features_from_asset", "run_isolated", "to_ingest_payload",
]
