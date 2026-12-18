"""
Ombre Musical Cognition Engine — performance version comparison.
不同演奏版本的比较分析。

    from music_cognition.version_compare import compare_files, render_markdown
    report = compare_files("a.flac", "b.flac")
    print(render_markdown(report))

Output is split into three layers (see schema.py):
detected (实测) / inferred (推断) / subjective (主观).
"""

from .compare import CompareOptions, compare_tracks
from .engine import MultiVersionReport, compare_files, compare_many
from .features import FeatureParams, FeatureTrack, extract_features
from .interpret import (InferenceProvider, SubjectiveJudge, apply_rules, run_judge,
                        run_provider, validate_claims)
from .render import render_markdown
from .schema import ENGINE_VERSION, FEATURE_VERSION, ComparisonReport, Finding, RecordingInfo

__all__ = [
    "CompareOptions", "ComparisonReport", "ENGINE_VERSION", "FEATURE_VERSION", "FeatureParams",
    "FeatureTrack", "Finding", "InferenceProvider", "MultiVersionReport", "RecordingInfo",
    "SubjectiveJudge", "apply_rules", "compare_files", "compare_many", "compare_tracks",
    "extract_features", "render_markdown", "run_judge", "run_provider", "validate_claims",
]
