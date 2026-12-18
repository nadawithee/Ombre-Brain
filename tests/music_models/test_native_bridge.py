from music_cognition.models.native_bridge import claim_from_evidence, verify_native_result
from music_cognition.models.schema import Verdict


def ev(cat, obs, start, end=None, conf=0.5, flags=()):
    return {"start": start, "end": end if end is not None else start + 2, "category": cat, "observation": obs,
            "model_confidence": 0.8, "confidence": conf, "flags": list(flags), "provenance": "model_inference"}


def test_mapping():
    assert claim_from_evidence(ev("rhythm", "稳定的 120 BPM 四拍", 0)).attribute == "tempo"
    assert claim_from_evidence(ev("harmony", "转到 A 小调", 0)).attribute == "key"
    c = claim_from_evidence(ev("vocals", "这一段是纯音乐，没有人声", 0))
    assert (c.attribute, c.value) == ("vocals", False)
    c = claim_from_evidence(ev("dynamics", "鼓组进入后爆发 climax", 61))
    assert (c.attribute, c.value) == ("event", "climax")
    c = claim_from_evidence(ev("dynamics", "逐渐渐强", 30, 58))
    assert (c.attribute, c.value) == ("dynamics", "crescendo")
    assert claim_from_evidence(ev("timbre", "温暖的音色", 0)).attribute is None


def test_verify_native_result(features):
    result = {"evidence": [
        ev("rhythm", "大约 120 BPM", 0, conf=0.6),
        ev("dynamics", "这里突然安静 silence", 70, conf=0.7),       # 实际是高潮 → 矛盾
        ev("vocals", "女声主唱", 100),
        ev("timbre", "温暖的音色", 10),
        ev("rhythm", "x", 5, flags=["rejected"]),
    ]}
    verified, rate = verify_native_result(result, features)
    assert len(verified) == 4
    tempo, quiet, vocal, timbre = verified
    assert tempo.verdict == Verdict.SUPPORTED and tempo.confidence > 0.6      # 被证实：取较高者
    assert quiet.verdict == Verdict.CONTRADICTED and quiet.confidence < 0.3   # 被否定：取较低者
    assert vocal.verdict == Verdict.SUPPORTED
    assert timbre.verdict == Verdict.UNVERIFIABLE
    assert 0.3 < rate < 0.4


def test_accepts_plain_list_and_no_features():
    verified, rate = verify_native_result([ev("rhythm", "90 BPM", 0)], None)
    assert verified[0].verdict == Verdict.UNVERIFIABLE and rate == 0.0
