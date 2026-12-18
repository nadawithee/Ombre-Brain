import pytest

from music_cognition.models.hallucination import HallucinationDetector
from music_cognition.models.schema import Claim, ClaimKind, ObjectiveFeatures, Verdict

det = HallucinationDetector()


def v(claim, features):
    return det.verify([claim], features)[0]


@pytest.mark.parametrize("value,verdict", [
    (120, Verdict.SUPPORTED), ("约 118 BPM", Verdict.SUPPORTED),
    (60, Verdict.PARTIAL), (240, Verdict.PARTIAL), (95, Verdict.CONTRADICTED),
])
def test_tempo(features, value, verdict):
    assert v(Claim("速度", attribute="tempo", value=value), features).verdict == verdict


def test_tempo_inferred_from_text_without_attribute(features):
    r = v(Claim("这首歌大约 90 BPM，节奏舒缓"), features)
    assert r.verdict == Verdict.CONTRADICTED
    assert "BPM" in r.reasons[0]


@pytest.mark.parametrize("value,verdict", [
    ("A minor", Verdict.SUPPORTED), ("Am", Verdict.SUPPORTED), ("C major", Verdict.PARTIAL),
    ("E minor", Verdict.PARTIAL), ("C# major", Verdict.CONTRADICTED),
])
def test_key(features, value, verdict):
    assert v(Claim("调性", attribute="key", value=value), features).verdict == verdict


def test_key_from_chinese_text(features):
    assert v(Claim("整首歌在 A 小调上"), features).verdict == Verdict.SUPPORTED


def test_mode(features):
    assert v(Claim("小调", attribute="mode", value="minor"), features).verdict == Verdict.SUPPORTED
    assert v(Claim("大调明亮", attribute="mode", value="大调"), features).verdict == Verdict.CONTRADICTED


def test_timestamp_beyond_duration_is_hallucination(features):
    r = v(Claim("4:10 处有吉他独奏", attribute="instrument", value="guitar", start_s=250), features)
    assert r.verdict == Verdict.CONTRADICTED
    assert "越界" in r.reasons[0]


def test_timestamp_within_tolerance_ok(features):
    r = v(Claim("结尾", attribute="section", value="outro", start_s=201.0), features)
    assert r.verdict != Verdict.CONTRADICTED


def test_duration(features):
    assert v(Claim("时长", attribute="duration", value="3:20"), features).verdict == Verdict.SUPPORTED
    assert v(Claim("时长", attribute="duration", value="5:00"), features).verdict == Verdict.CONTRADICTED


@pytest.mark.parametrize("value,start,verdict", [
    ("drop", 61, Verdict.SUPPORTED),          # 高潮段开头
    ("climax", 75, Verdict.SUPPORTED),
    ("climax", 10, Verdict.CONTRADICTED),     # 安静前奏里说高潮
    ("silence", 95, Verdict.SUPPORTED),
    ("silence", 70, Verdict.CONTRADICTED),
    ("drop", 62.5, Verdict.SUPPORTED),        # 时间戳误差在容差内
])
def test_events_against_energy(features, value, start, verdict):
    assert v(Claim("事件", attribute="event", value=value, start_s=start), features).verdict == verdict


def test_event_without_timestamp_unverifiable(features):
    assert v(Claim("有个 drop", attribute="event", value="drop"), features).verdict == Verdict.UNVERIFIABLE


@pytest.mark.parametrize("value,start,end,verdict", [
    ("crescendo", 30, 60, Verdict.SUPPORTED),
    ("decrescendo", 30, 60, Verdict.CONTRADICTED),
    ("decrescendo", 80, 95, Verdict.SUPPORTED),
    ("steady", 110, 190, Verdict.SUPPORTED),
])
def test_dynamics(features, value, start, end, verdict):
    assert v(Claim("力度", attribute="dynamics", value=value, start_s=start, end_s=end), features).verdict == verdict


def test_build_event_routes_to_dynamics(features):
    assert v(Claim("铺垫", attribute="event", value="build", start_s=30, end_s=58), features).verdict == Verdict.SUPPORTED


@pytest.mark.parametrize("start,verdict", [(61, Verdict.SUPPORTED), (66, Verdict.PARTIAL), (45, Verdict.CONTRADICTED)])
def test_section_boundaries(features, start, verdict):
    assert v(Claim("副歌进入", attribute="section", value="chorus", start_s=start), features).verdict == verdict


@pytest.mark.parametrize("value,verdict", [
    ("piano", Verdict.SUPPORTED), ("钢琴", Verdict.SUPPORTED), ("guitar", Verdict.CONTRADICTED),
    ("electric guitar", Verdict.CONTRADICTED), ("theremin", Verdict.UNVERIFIABLE),
])
def test_instruments(features, value, verdict):
    assert v(Claim("乐器", attribute="instrument", value=value), features).verdict == verdict


def test_vocals(features):
    assert v(Claim("有女声主唱", attribute="vocals", value=True), features).verdict == Verdict.SUPPORTED
    assert v(Claim("纯音乐，没有人声", attribute="vocals"), features).verdict == Verdict.CONTRADICTED
    amb = ObjectiveFeatures(vocal_probability=0.5)
    assert v(Claim("有人声", attribute="vocals", value=True), amb).verdict == Verdict.UNVERIFIABLE


def test_missing_features_never_contradict():
    empty = ObjectiveFeatures()
    claims = [Claim("x", attribute=a, value="1", start_s=5) for a in
              ("tempo", "key", "mode", "duration", "time_signature", "vocals", "instrument", "event", "dynamics", "section")]
    assert all(r.verdict == Verdict.UNVERIFIABLE for r in det.verify(claims, empty))
    assert all(r.verdict == Verdict.UNVERIFIABLE for r in det.verify(claims, None))


def test_aesthetic_never_judged_true_false(features):
    grounded = v(Claim("高潮处情绪爆发，极具张力", kind=ClaimKind.AESTHETIC, start_s=70, evidence="鼓组与弦乐齐奏"), features)
    floating = v(Claim("很美", kind=ClaimKind.AESTHETIC), features)
    mismatched = v(Claim("这里温柔安静", kind=ClaimKind.AESTHETIC, start_s=70, evidence="轻柔的钢琴"), features)
    for r in (grounded, floating, mismatched):
        assert r.verdict == Verdict.NOT_APPLICABLE and r.confidence is None
    assert grounded.grounding > mismatched.grounding > floating.grounding - 0.01
    assert grounded.grounding >= 0.9


def test_aesthetic_out_of_bounds_timestamp_zero_grounding(features):
    r = v(Claim("5:00 的尾奏令人难忘", kind=ClaimKind.AESTHETIC, start_s=300), features)
    assert r.grounding == 0.0


def test_detected_claims_pass_through(features):
    assert v(Claim("120 BPM", kind=ClaimKind.DETECTED, attribute="tempo", value=120), features).verdict == Verdict.SUPPORTED


def test_low_feature_confidence_weakens_check(features):
    strong = v(Claim("t", attribute="tempo", value=95), features)
    features.tempo_confidence = 0.1
    weak = v(Claim("t", attribute="tempo", value=95), features)
    assert weak.check_strength < strong.check_strength
