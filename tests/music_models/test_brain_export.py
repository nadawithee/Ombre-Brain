import asyncio

import pytest

from music_cognition.models.adapters.mock import MockAudioAdapter
from music_cognition.models.brain_export import to_ingest_payloads
from music_cognition.models.router import ModelRouter
from music_cognition.models.schema import AnalysisRequest

from .helpers import GOOD, HALLUCINATED


@pytest.fixture
def analysis(audio_file, features):
    script = [{"claims": GOOD["claims"] + HALLUCINATED["claims"][:1] +
               [{"text": "5:00 的尾奏很美", "kind": "aesthetic", "start": "5:00"}]}]
    r = ModelRouter([MockAudioAdapter("gemini", script)])
    return asyncio.run(r.analyze(AnalysisRequest(str(audio_file), features=features)))


def test_payloads_split_by_producer(analysis):
    ps = to_ingest_payloads(analysis, {"title": "t", "identifiers": {"sha256": "abc"}}, analysis_id="job1",
                            segment=(0, 200))
    model, aest = ps
    assert model["producer"] == {"kind": "model", "name": "gemini", "version": "gemini-model"}
    assert model["analysis_id"] == "job1:model" and model["segment"] == {"start_sec": 0.0, "end_sec": 200.0}
    assert all(c["kind"] == "inferred" for c in model["claims"])
    assert aest["producer"]["kind"] == "aesthetic"
    assert all(c["kind"] == "aesthetic" and c["stance"] == "unknown" and "confidence" not in c for c in aest["claims"])
    assert "features" not in model and "features" not in aest


def test_verification_and_attribute_mapping(analysis):
    model, aest = to_ingest_payloads(analysis, {"title": "t"})
    by_stmt = {c["statement"]: c for c in model["claims"]}
    assert by_stmt["速度约 120 BPM"]["attribute"] == "tempo_bpm"
    assert by_stmt["速度约 120 BPM"]["verification"] == "consistent"
    assert by_stmt["速度 95 BPM"]["verification"] == "contradicted"
    assert by_stmt["速度 95 BPM"]["confidence"] < 0.3
    drop = by_stmt["1:01 进入高潮"]
    assert drop["evidence"][0]["start_sec"] == 61.0
    oob = next(c for c in aest["claims"] if c["statement"].startswith("5:00"))
    assert oob["verification"] == "contradicted"


def test_drop_contradicted(analysis):
    model, _ = to_ingest_payloads(analysis, {"title": "t"}, drop_contradicted=True)
    assert all(c["verification"] != "contradicted" for c in model["claims"])


def test_validates_against_brain_schema_if_available(analysis):
    schema = pytest.importorskip("music_cognition.brain_mcp.schema")
    for p in to_ingest_payloads(analysis, {"title": "t", "identifiers": {"sha256": "abc"}}, analysis_id="x"):
        schema.AnalysisIngest.model_validate(p)
