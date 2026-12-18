"""Export results to Ombre Brain's ``AnalysisIngest`` v1.0 (docs/music/BRAIN_MCP.md §3, §8).

Every claim is ``kind="inferred"`` from ``producer.kind="model"``. If the request fell back
across adapters, one payload is produced per model so each producer can later be
superseded independently (model swap without rebuilding memory).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from .prompt import PROMPT_VERSION
from .schema import AnalysisResult, Evidence

_CONFLICT = ("conflicts_detected_silence", "conflicts_detected_no_vocals",
             "conflicts_detected_vocals", "tempo_conflict", "outside_knowledge")


def _verification(e: Evidence) -> str:
    if any(f in e.flags for f in _CONFLICT):
        return "contradicted"
    if "tempo_consistent" in e.flags:
        return "consistent"
    if "untimed" in e.flags:
        return "unverifiable"
    return "unverified"


def _claim(e: Evidence) -> dict[str, Any]:
    note = ",".join(f for f in e.flags if f not in ("no_model_confidence",)) or None
    return {
        "kind": "inferred",
        "statement": e.observation[:2000],
        "attribute": e.category.value,
        "confidence": round(e.confidence, 3),
        "evidence": [{"start_sec": round(e.start, 2), "end_sec": round(e.end, 2),
                      "note": note[:500] if note else None}],
        "verification": _verification(e),
    }


def to_analysis_ingest(result: AnalysisResult, track: dict[str, Any]) -> list[dict[str, Any]]:
    """``track`` is a TrackRef dict, e.g. {"title":..., "identifiers": {"netease": "186016"}}."""
    by_model: dict[tuple[str, str], list] = {}
    for seg in result.segments:
        if seg.ok:
            by_model.setdefault((seg.adapter, seg.model_id), []).append(seg)
    ids = track.get("identifiers") or {}
    track_key = next((f"{k}={v}" for k, v in sorted(ids.items())), f"{track.get('artist','')}|{track.get('title','')}")
    payloads = []
    for (adapter, model_id), segs in by_model.items():
        start, end = min(s.start for s in segs), max(s.end for s in segs)
        claims = []
        for s in segs:
            if s.summary:
                claims.append({"kind": "inferred", "statement": s.summary[:2000], "attribute": "summary",
                               "confidence": None, "verification": "unverified",
                               "evidence": [{"start_sec": round(s.start, 2), "end_sec": round(s.end, 2),
                                             "note": "segment summary"}]})
            claims.extend(_claim(e) for e in s.evidence if "rejected" not in e.flags)
        digest = hashlib.sha256(f"{adapter}|{model_id}|{track_key}|{start:.1f}|{end:.1f}|{PROMPT_VERSION}"
                                .encode()).hexdigest()[:16]
        payloads.append({
            "schema_version": "1.0",
            "analysis_id": f"native:{digest}",
            "track": track,
            "producer": {"kind": "model", "name": f"{adapter}:{model_id}"[:120], "version": PROMPT_VERSION},
            "segment": {"start_sec": round(start, 2), "end_sec": round(end, 2)},
            "claims": claims[:500],
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
    return payloads


async def push_ingest(payloads: list[dict[str, Any]], base_url: str, token: str, *, client=None,
                      timeout: float = 20.0) -> list[dict[str, Any]]:
    """POST each payload to ``{base_url}/api/music/ingest``. Idempotent per analysis_id."""
    import httpx
    own = client is None
    client = client or httpx.AsyncClient()
    out = []
    try:
        for p in payloads:
            r = await client.post(base_url.rstrip("/") + "/api/music/ingest", json=p, timeout=timeout,
                                  headers={"Authorization": f"Bearer {token}"})
            r.raise_for_status()
            out.append(r.json())
    finally:
        if own:
            await client.aclose()
    return out
