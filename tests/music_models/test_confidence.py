import pytest

from music_cognition.models.agreement import apply_agreement
from music_cognition.models.confidence import ConfidenceScorer
from music_cognition.models.hallucination import HallucinationDetector
from music_cognition.models.schema import Claim, ClaimKind, Verdict, VerifiedClaim

sc = ConfidenceScorer()
det = HallucinationDetector()


def conf(claim, features, prior=0.6, agreement=None):
    vc = det.verify([claim], features)[0]
    vc.agreement = agreement
    return sc.score_claim(vc, prior).confidence


def test_ordering_supported_partial_unverifiable_contradicted(features):
    s = conf(Claim("t", attribute="tempo", value=120, model_confidence=0.7), features)
    p = conf(Claim("t", attribute="tempo", value=60, model_confidence=0.7), features)
    u = conf(Claim("t", attribute="instrument", value="theremin", model_confidence=0.7), features)
    c = conf(Claim("t", attribute="tempo", value=95, model_confidence=0.7), features)
    assert s > p > u > c
    assert s > 0.8 and c < 0.2


def test_overconfident_model_cannot_rescue_contradiction(features):
    assert conf(Claim("t", attribute="tempo", value=95, model_confidence=1.0), features) < 0.3


def test_self_confidence_is_shrunk(features):
    hi = conf(Claim("x", attribute="instrument", value="theremin", model_confidence=0.99), features)
    assert hi < 0.85   # 未经验证的说法，即使模型 99% 自信也不会接近 1


def test_agreement_moves_confidence(features):
    base = Claim("x", attribute="instrument", value="theremin", model_confidence=0.6)
    assert conf(base, features, agreement=1.0) > conf(base, features) > conf(base, features, agreement=0.0)


def test_missing_timestamp_penalty(features):
    with_ts = conf(Claim("x", attribute="section", value="chorus", start_s=61), features)
    without = conf(Claim("x", attribute="section", value="chorus"), features)
    assert with_ts > without


def test_aesthetic_has_no_confidence(features):
    assert conf(Claim("美", kind=ClaimKind.AESTHETIC), features) is None


def test_detected_confidence_uses_feature_conf(features):
    assert conf(Claim("x", kind=ClaimKind.DETECTED, model_confidence=0.42), features) == 0.42
    assert conf(Claim("x", kind=ClaimKind.DETECTED), features) == 0.9


def test_hallucination_rate():
    mk = lambda v, k=ClaimKind.INFERRED, g=None, s=0.5: VerifiedClaim(Claim("x", kind=k), v, None, grounding=g, check_strength=s)
    claims = [mk(Verdict.SUPPORTED), mk(Verdict.CONTRADICTED), mk(Verdict.PARTIAL), mk(Verdict.UNVERIFIABLE),
              mk(Verdict.NOT_APPLICABLE, ClaimKind.AESTHETIC, 0.0, 1.0), mk(Verdict.NOT_APPLICABLE, ClaimKind.AESTHETIC, 0.5)]
    rate, checked = sc.hallucination_rate(claims)
    assert checked == 4
    assert rate == pytest.approx((1 + 0.25 + 1) / 4)
    assert sc.hallucination_rate([]) == (0.0, 0)


def test_overall_penalized_by_hallucination():
    vcs = [VerifiedClaim(Claim("x"), Verdict.SUPPORTED, 0.8)]
    assert sc.overall(vcs, 0.0, True) == pytest.approx(0.8)
    assert sc.overall(vcs, 0.5, True) < 0.8
    assert sc.overall(vcs, 0.0, False) < 0.8
    assert sc.overall([], 0.0, True) == 0.0


def test_apply_agreement_cross_model():
    primary = [VerifiedClaim(Claim("t", attribute="tempo", value=120), Verdict.UNVERIFIABLE, None),
               VerifiedClaim(Claim("k", attribute="key", value="A minor"), Verdict.UNVERIFIABLE, None),
               VerifiedClaim(Claim("e", attribute="event", value="drop", start_s=61), Verdict.UNVERIFIABLE, None),
               VerifiedClaim(Claim("i", attribute="instrument", value="piano"), Verdict.UNVERIFIABLE, None),
               VerifiedClaim(Claim("美", kind=ClaimKind.AESTHETIC), Verdict.NOT_APPLICABLE, None)]
    ref = [Claim("t", attribute="tempo", value=60), Claim("k", attribute="key", value="C major"),
           Claim("e", attribute="event", value="drop", start_s=63), Claim("i", attribute="instrument", value="guitar")]
    out = apply_agreement(primary, ref)
    assert out[0].agreement == 0.6 and out[1].agreement == 0.6 and out[2].agreement == 1.0
    assert out[3].agreement is None and out[4].agreement is None
