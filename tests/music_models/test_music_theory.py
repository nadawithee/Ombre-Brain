import pytest

from music_cognition.models.music_theory import (
    key_relation, parse_key, parse_time_signature, tempo_relation, time_signature_relation,
)


@pytest.mark.parametrize("text,expected", [
    ("A minor", (9, "minor")), ("Am", (9, "minor")), ("F#大调", (6, "major")), ("B♭", (10, None)),
    ("Eb major", (3, "major")), ("C 小调", (0, "minor")), ("A song in E minor", (4, "minor")),
    ("", None), ("没有调性", None),
])
def test_parse_key(text, expected):
    assert parse_key(text) == expected


@pytest.mark.parametrize("a,b,rel", [
    ((9, "minor"), (9, "minor"), "same"),
    ((0, "major"), (9, "minor"), "relative"),
    ((9, "major"), (9, "minor"), "parallel"),
    ((4, "minor"), (9, "minor"), "fifth"),
    ((2, "minor"), (9, "minor"), "fifth"),
    ((1, "major"), (9, "minor"), "different"),
    ((9, None), (9, "minor"), "same_tonic_unknown_mode"),
])
def test_key_relation(a, b, rel):
    assert key_relation(a, b) == rel


@pytest.mark.parametrize("claimed,rel", [(120, "same"), (124, "same"), (60, "octave"), (240, "octave"),
                                         (80, "triplet"), (180, "triplet"), (100, "different")])
def test_tempo_relation(claimed, rel):
    assert tempo_relation(claimed, 120)[0] == rel


def test_time_signature():
    assert time_signature_relation(parse_time_signature("3/4"), parse_time_signature("6/8")) == "related"
    assert time_signature_relation((4, 4), (3, 4)) == "different"
    assert parse_time_signature("大概是四四拍") is None
