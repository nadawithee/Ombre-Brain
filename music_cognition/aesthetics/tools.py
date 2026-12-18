"""JSON-in / JSON-out functions for the Telegram bot and the Ombre Brain MCP server.

Module 7 (Telegram) and module 8 (MCP) should wrap these instead of touching
the engine internals. All inputs/outputs are plain dicts so they serialize
directly to MCP tool results.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from .adapters import from_model_analysis, from_signal_features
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
