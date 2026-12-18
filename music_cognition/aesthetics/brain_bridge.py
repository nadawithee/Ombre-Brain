"""Bridge to the Ombre Brain music contract (``AnalysisIngest`` schema v1.0).

The contract is defined in ``music_cognition/brain_mcp/schema.py`` and
``docs/music/BRAIN_MCP.md``. This file does not import it (so the
aesthetics module keeps zero third-party dependencies); it reads and
produces plain dicts that conform to it. When ``brain_mcp`` is installed,
the tests validate the output against the real pydantic model.

Inbound  (worker -> aesthetics): ``observations_from_ingest``
    producer.kind ``extractor`` -> detected observations (from ``features``
    and from numeric ``detected`` claims); ``model`` -> inferred
    observations. ``aesthetic`` / ``human`` payloads are ignored: someone
    else's taste is never evidence about the music. Claims marked
    ``verification: contradicted`` are dropped.

Outbound (aesthetics -> Ombre Brain): ``judgment_to_ingest``
    One ``producer.kind = "aesthetic"`` analysis per (track, taste version),
    so re-evaluating under the same taste overwrites idempotently and a new
    taste version leaves an auditable trail.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from typing import Any, Optional

from .adapters import SIGNAL_FEATURE_MAP, from_signal_features
from .descriptors import CANONICAL_DESCRIPTORS, Layer, Observation, ObservationError

CONTRACT_VERSION = "1.0"
PRODUCER_NAME = "ombre-aesthetics"
# Order in which identifiers are preferred when minting a local track_id.
IDENTIFIER_PRIORITY = ("netease", "isrc", "chromaprint", "sha256", "telegram_file_unique_id")


# ------------------------------------------------------------------ identity
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    return re.sub(r"[\W_]+", "", s)


def clean_identifiers(identifiers: Optional[dict[str, Any]]) -> dict[str, str]:
    out = {}
    for k, v in (identifiers or {}).items():
        k, v = str(k).strip().lower(), str(v).strip()
        if k and v:
            out[k] = v
    return out


def mint_track_id(track: dict[str, Any]) -> str:
    ids = clean_identifiers(track.get("identifiers"))
    for scheme in IDENTIFIER_PRIORITY:
        if scheme in ids:
            return f"{scheme}:{ids[scheme]}"
    if ids:
        k = sorted(ids)[0]
        return f"{k}:{ids[k]}"
    key = "|".join(_norm(track.get(f, "")) for f in ("artist", "title", "version_label"))
    if not key.strip("|"):
        raise ValueError("track needs at least a title or one identifier")
    return f"name:{key}"


# ------------------------------------------------------------------- inbound
def _claim_value(attribute: str, value: Any) -> Optional[tuple[str, float]]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if attribute in CANONICAL_DESCRIPTORS and 0 <= value <= 1:
        return attribute, float(value)
    if attribute in SIGNAL_FEATURE_MAP:
        desc, fn = SIGNAL_FEATURE_MAP[attribute]
        return desc, fn(value)
    return None


def _first_timestamp(evidence: list[dict]) -> tuple[Optional[float], Optional[float], str]:
    for e in evidence or []:
        if e.get("start_sec") is not None:
            return e.get("start_sec"), e.get("end_sec"), str(e.get("note") or "")
    return None, None, ""


def observations_from_ingest(payload: dict[str, Any]) -> tuple[list[Observation], dict[str, Any]]:
    """Convert one AnalysisIngest dict into observations. Returns (obs, notes)."""
    producer = payload.get("producer") or {}
    pkind = producer.get("kind")
    name = producer.get("name") or "unknown"
    version = producer.get("version", "")
    notes: dict[str, Any] = {"producer_kind": pkind, "skipped_claims": []}

    if pkind in ("aesthetic", "human"):
        notes["ignored"] = "aesthetic/human payloads are never used as evidence"
        return [], notes
    if pkind not in ("extractor", "model"):
        raise ValueError(f"unsupported producer.kind {pkind!r}")
    layer = Layer.DETECTED if pkind == "extractor" else Layer.INFERRED
    expected_kind = "detected" if pkind == "extractor" else "inferred"

    obs: list[Observation] = []
    if pkind == "extractor" and payload.get("features"):
        seg = payload.get("segment") or {}
        o, ignored = from_signal_features(payload["features"], name, version)
        if seg:
            o = [Observation(**{**x.to_dict(), "t_start": seg.get("start_sec"), "t_end": seg.get("end_sec")})
                 for x in o]
        obs += o
        notes["ignored_feature_keys"] = ignored

    for i, c in enumerate(payload.get("claims") or []):
        if c.get("kind") != expected_kind:
            notes["skipped_claims"].append(f"{i}: kind {c.get('kind')!r} not allowed for {pkind}")
            continue
        if c.get("verification") == "contradicted":
            notes["skipped_claims"].append(f"{i}: contradicted")
            continue
        mapped = _claim_value(c.get("attribute") or "", c.get("value"))
        if mapped is None:
            notes["skipped_claims"].append(f"{i}: attribute {c.get('attribute')!r} has no numeric descriptor mapping")
            continue
        desc, val = mapped
        t0, t1, ev_note = _first_timestamp(c.get("evidence") or [])
        conf = c.get("confidence")
        if conf is None:
            conf = 1.0 if layer is Layer.DETECTED else 0.5
        try:
            obs.append(Observation(
                descriptor=desc, value=val, layer=layer, source=name, source_version=version,
                confidence=conf, t_start=t0, t_end=t1,
                note=(c.get("statement") or ev_note or "")[:500],
                extra={"attribute": c.get("attribute"), "raw_value": c.get("value"),
                       "analysis_id": payload.get("analysis_id")},
            ))
        except ObservationError as e:
            notes["skipped_claims"].append(f"{i}: {e}")
    return obs, notes


# ------------------------------------------------------------------ outbound
def stance_from_rating(score: float, rating: Optional[float]) -> str:
    """Relation of the engine's judgment to the user's own rating of the track.

    No rating yet -> ``independent`` (the judgment was formed blind).
    """
    if rating is None:
        return "independent"
    gap = abs(score - rating)
    if gap <= 0.15:
        return "agree"
    if gap >= 0.35:
        return "disagree"
    return "independent"


def _evidence_from_cites(cites: list[dict]) -> list[dict[str, Any]]:
    out = []
    for c in cites:
        e: dict[str, Any] = {"feature": c["descriptor"], "value": c["value"]}
        if c.get("t_start") is not None:
            e["start_sec"] = float(c["t_start"])
            if c.get("t_end") is not None:
                e["end_sec"] = float(c["t_end"])
        tag = "实测" if c["layer"] == "detected" else "模型推断"
        e["note"] = (f"[{tag}·{c['source']}] " + (c.get("note") or ""))[:500].strip()
        out.append(e)
    return out[:50]


def judgment_to_ingest(
    result: dict[str, Any],
    track_ref: dict[str, Any],
    user_rating: Optional[float] = None,
) -> dict[str, Any]:
    """Turn ``AestheticEngine.evaluate`` output into an AnalysisIngest dict."""
    s = result["subjective"]
    track_id = result["track"]["track_id"]
    stance = stance_from_rating(s["score"], user_rating)
    claims: list[dict[str, Any]] = []

    all_cites = [c for r in s["reasons"] for c in r["evidence"]]
    claims.append({
        "kind": "aesthetic",
        "attribute": "aesthetic.overall",
        "value": s["score"],
        "statement": f"我的整体评价：{s['stance_zh']}（{s['score']:.2f}，审美版本 v{s['taste_version']}）",
        "confidence": s["confidence"],
        "evidence": _evidence_from_cites(all_cites),
        "stance": stance,
    })
    for r in s["reasons"]:
        sign = "打动我" if r["polarity"] == "positive" else "让我保留"
        claims.append({
            "kind": "aesthetic",
            "attribute": f"aesthetic.{r['value']}",
            "value": r["score"],
            "statement": f"{r['label']}{sign}（{r['score']:.2f}）",
            "confidence": s["confidence"],
            "evidence": _evidence_from_cites(r["evidence"]),
            "stance": stance,
        })
    # Felt emotion: Ombre Brain uses my own aesthetic valence/arousal for the
    # memory bucket's emotional coordinates.
    for d in ("valence", "arousal"):
        ev = [{**e, "layer": layer} for layer in ("detected", "inferred")
              for e in result["layers"][layer] if e["descriptor"] == d]
        if ev:
            v = sum(e["value"] * e["confidence"] for e in ev) / max(1e-9, sum(e["confidence"] for e in ev))
            claims.append({
                "kind": "aesthetic", "attribute": d, "value": round(v, 4),
                "statement": f"我听到的{CANONICAL_DESCRIPTORS[d][0]}约 {v:.2f}",
                "confidence": round(min(e["confidence"] for e in ev), 4),
                "evidence": _evidence_from_cites(ev),
                "stance": stance,
            })

    ref = {k: v for k, v in track_ref.items()
           if k in ("title", "artist", "album", "duration_sec", "version_label", "work_key", "identifiers") and v not in (None, "", {})}
    if not ref.get("identifiers") and not ref.get("title"):
        ref["title"] = result["track"].get("title") or track_id
    return {
        "schema_version": CONTRACT_VERSION,
        "analysis_id": f"aesthetic:{track_id}:v{s['taste_version']}"[:120],
        "track": ref,
        "producer": {"kind": "aesthetic", "name": PRODUCER_NAME, "version": f"taste-v{s['taste_version']}"},
        "claims": claims,
    }


def post_to_brain(payload: dict[str, Any], base_url: str, token: str, timeout: float = 10.0) -> dict[str, Any]:
    """POST an AnalysisIngest to Ombre Brain's ``/api/music/ingest`` (stdlib only)."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/api/music/ingest",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
