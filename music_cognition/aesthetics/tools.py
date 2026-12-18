"""JSON-in / JSON-out functions for the Telegram bot and the Ombre Brain MCP server.

Module 7 (Telegram) and module 8 (MCP) should wrap these instead of touching
the engine internals. All inputs/outputs are plain dicts so they serialize
directly to MCP tool results.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from .adapters import from_model_analysis, from_signal_features
from .brain_bridge import clean_identifiers, judgment_to_ingest, mint_track_id, observations_from_ingest, post_to_brain
from .engine import AestheticEngine
from .report import format_judgment_text

DEFAULT_DB = os.environ.get("OMBRE_AESTHETICS_DB", "./data/music_aesthetics.db")

_engine: Optional[AestheticEngine] = None


def get_engine(db_path: Optional[str] = None) -> AestheticEngine:
    global _engine
    if _engine is None or (db_path and _engine.store.db_path != db_path):
        _engine = AestheticEngine(db_path or DEFAULT_DB)
    return _engine


def ingest_analysis(payload: dict[str, Any], db_path: Optional[str] = None) -> dict[str, Any]:
    """payload = {
        "track_id": str, "title"?: str, "artist"?: str, "external_ref"?: str,
        "signal"?: {"source", "source_version"?, "features": {...}, "segments"?: [...]},
        "model"?:  {"source", "source_version"?, "items": [{descriptor, value, confidence, t_start?, t_end?, note?}]}
    }"""
    eng = get_engine(db_path)
    obs, notes = [], {}
    if sig := payload.get("signal"):
        o, ignored = from_signal_features(sig.get("features", {}), sig["source"],
                                          sig.get("source_version", ""), sig.get("segments"))
        obs += o
        notes["signal_ignored_keys"] = ignored
    if mdl := payload.get("model"):
        o, errors = from_model_analysis(mdl.get("items", []), mdl["source"], mdl.get("source_version", ""))
        obs += o
        notes["model_rejected_items"] = errors
    res = eng.ingest(payload["track_id"], obs, payload.get("title", ""),
                     payload.get("artist", ""), payload.get("external_ref", ""))
    res.update(notes)
    return res


def evaluate_track(track_id: str, as_text: bool = False, db_path: Optional[str] = None) -> dict[str, Any]:
    res = get_engine(db_path).evaluate(track_id)
    if as_text:
        res["text"] = format_judgment_text(res)
    return res


def submit_feedback(track_id: str, rating: float, comment: str = "", user_id: str = "",
                    db_path: Optional[str] = None) -> dict[str, Any]:
    fid = get_engine(db_path).record_feedback(track_id, rating, comment, user_id)
    return {"feedback_id": fid, "note": "已记录，不会立即改变审美；将在下次反思中有限度地参考"}


def reflect(reason: str = "scheduled", db_path: Optional[str] = None) -> dict[str, Any]:
    return get_engine(db_path).reflect(reason)


def taste_profile(db_path: Optional[str] = None) -> dict[str, Any]:
    return get_engine(db_path).taste_profile()


# ---------------------------------------------------------------- Ombre Brain contract
def resolve_track(track: dict[str, Any], db_path: Optional[str] = None) -> str:
    """Map an AnalysisIngest ``track`` ref to a local track_id (any identifier match wins)."""
    eng = get_engine(db_path)
    ids = clean_identifiers(track.get("identifiers"))
    track_id = eng.store.resolve_identifiers(ids) or mint_track_id(track)
    eng.store.ensure_track(track_id, track.get("title", ""), track.get("artist", ""))
    eng.store.add_identifiers(track_id, ids)
    return track_id


def ingest_brain_payload(payload: dict[str, Any], db_path: Optional[str] = None) -> dict[str, Any]:
    """Consume an ``AnalysisIngest`` v1.0 dict (the same body workers POST to Ombre Brain)."""
    eng = get_engine(db_path)
    track_id = resolve_track(payload["track"], db_path)
    obs, notes = observations_from_ingest(payload)
    res = eng.ingest(track_id, obs) if obs else {"stored": 0, "conflicts": [], "source_trust": {}}
    res.update(notes)
    res["track_id"] = track_id
    return res


def export_for_brain(track_id: str, evaluate: bool = True, db_path: Optional[str] = None,
                     result: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Build the ``producer.kind="aesthetic"`` AnalysisIngest for a track.

    The user's latest rating is read *after* the judgment exists, only to fill
    the contract's ``stance`` field.
    """
    eng = get_engine(db_path)
    if result is None:
        result = eng.evaluate(track_id) if evaluate else None
    if result is None:
        raise ValueError("nothing to export")
    t = eng.store.get_track(track_id) or {}
    ref = {"title": t.get("title", ""), "artist": t.get("artist", ""),
           "identifiers": eng.store.get_identifiers(track_id)}
    return judgment_to_ingest(result, ref, eng.store.latest_rating(track_id))


def push_judgment(track_id: str, base_url: Optional[str] = None, token: Optional[str] = None,
                  db_path: Optional[str] = None) -> dict[str, Any]:
    """Evaluate and POST to Ombre Brain. Needs OMBRE_BRAIN_URL and OMBRE_MUSIC_TOKEN."""
    base_url = base_url or os.environ.get("OMBRE_BRAIN_URL", "")
    token = token or os.environ.get("OMBRE_MUSIC_TOKEN", "")
    if not base_url or not token:
        raise RuntimeError("OMBRE_BRAIN_URL and OMBRE_MUSIC_TOKEN must be set")
    return post_to_brain(export_for_brain(track_id, db_path=db_path), base_url, token)
