import pytest

from music_cognition.models.errors import InvalidResponse
from music_cognition.models.parsing import extract_json, parse_model_output, parse_timestamp
from music_cognition.models.schema import ClaimKind


@pytest.mark.parametrize("raw,expected", [
    ("1:23", 83.0), ("01:02:03", 3723.0), ("83", 83.0), ("83s", 83.0), ("12.5秒", 12.5),
    (90, 90.0), (None, None), ("null", None), ("soon", None), (-3, None), (True, None),
])
def test_parse_timestamp(raw, expected):
    assert parse_timestamp(raw) == expected


def test_extract_json_from_fence_with_prose():
    text = '好的，以下是分析：\n```json\n{"summary": "x", "claims": [],}\n```\n希望有帮助'
    assert extract_json(text) == {"summary": "x", "claims": []}


def test_extract_json_truncated_output_is_repaired():
    text = '{"summary": "s", "claims": [{"text": "a", "kind": "inferred"}, {"text": "b'
    data = extract_json(text)
    assert data["claims"][0]["text"] == "a"


def test_extract_json_python_literals():
    assert extract_json("{'a': 1}".replace("'", '"').replace("1", "True")) == {"a": True}


@pytest.mark.parametrize("bad", ["", "   ", "no json here at all"])
def test_extract_json_rejects_garbage(bad):
    with pytest.raises(InvalidResponse):
        extract_json(bad)


def test_parse_model_output_normalizes_fields():
    text = """{"summary": "一首小调抒情曲", "claims": [
      {"text": "速度大约 120 BPM", "kind": "inferred", "attribute": "BPM", "value": "约120", "confidence": 85},
      {"text": "副歌令人心碎", "kind": "Aesthetic", "start": "1:05", "end": "0:50", "evidence": "弦乐铺底"},
      {"description": "钢琴开场", "attribute": "乐器", "value": "piano", "time": "0:00"},
      {"kind": "inferred"},
      42
    ]}"""
    summary, claims, warns = parse_model_output(text)
    assert summary == "一首小调抒情曲"
    assert len(claims) == 3
    tempo, aes, inst = claims
    assert tempo.attribute == "tempo" and tempo.model_confidence == pytest.approx(0.85)
    assert aes.kind == ClaimKind.AESTHETIC and (aes.start_s, aes.end_s) == (50.0, 65.0)
    assert inst.attribute == "instrument" and inst.start_s == 0.0
    assert any("swapped" in w for w in warns)
    assert sum("ignored" in w for w in warns) == 2


def test_parse_model_output_accepts_bare_list():
    _, claims, _ = parse_model_output('[{"text": "a"}, "b"]')
    assert [c.text for c in claims] == ["a", "b"]
