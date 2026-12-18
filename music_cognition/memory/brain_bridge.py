# ============================================================
# music_cognition.memory.brain_bridge — push results to Ombre Brain
# 把指纹 / 相似 / 客观描述结果按 AnalysisIngest v1.0 推送给 Ombre Brain
#
# Contract: docs/music/BRAIN_MCP.md (brain_mcp module), POST /api/music/ingest.
# Only *our own* detected facts are pushed (producer.kind = "extractor");
# inferred / aesthetic rows written by other modules are theirs to push.
# 只推送本模块自己的检测结果；其它模块的推断 / 审美由它们自己推送。
# ============================================================

from __future__ import annotations

from typing import Any

from .fingerprint import DESCRIPTOR_SPACE, FP_ALGO
from .store import MusicMemoryStore

PRODUCER_NAME = "music_cognition.memory"
PRODUCER_VERSION = f"{FP_ALGO}+{DESCRIPTOR_SPACE.split(':', 1)[1]}"

# our observation aspect -> brain claim attribute (BRAIN_MCP.md §8 names where they exist)
_ATTR = {
    "duration": "duration_sec",
    "dynamics": "dynamic_range_db",
    "tempo": "tempo_bpm",
    "timbre": "spectral_centroid_hz",
    "pitch_class": "dominant_pitch_class",
    "onset_rate": "onset_rate",
}
_OWN_SOURCES = {DESCRIPTOR_SPACE, FP_ALGO}


def track_identifiers(rec: dict) -> dict[str, str]:
    """
    Identifier schemes for brain ``track.identifiers``. ``sha256`` is the file
    hash (as the acquisition module uses it); ``pcm_sha256`` survives
    re-tagging; ``music_memory`` is our stable recording uuid.
    """
    ids = {"music_memory": rec["uuid"]}
    if rec.get("file_sha256"):
        ids["sha256"] = rec["file_sha256"]
    if rec.get("pcm_sha256"):
        ids["pcm_sha256"] = rec["pcm_sha256"]
    src, ref = rec.get("source"), rec.get("source_ref")
    if src and ref:
        key = {"telegram": "telegram_file_unique_id"}.get(src, src)
        ids[key] = str(ref)
    return ids


def _track_ref(rec: dict) -> dict[str, Any]:
    return {
        "title": rec.get("title") or "",
        "artist": rec.get("artist") or "",
        "album": rec.get("album") or "",
        "duration_sec": rec.get("duration_s"),
        "version_label": rec.get("performer") or "",
        "identifiers": track_identifiers(rec),
    }


def to_analysis_ingest(store: MusicMemoryStore, recording_id: int, similar_k: int = 5,
                       min_similarity: float = 0.5) -> dict[str, Any]:
    """
    Build an ``AnalysisIngest`` v1.0 payload for one recording.
    Re-sending is idempotent: ``analysis_id`` is stable per recording + algorithm.
    为单首录音构造 AnalysisIngest 载荷；analysis_id 稳定，重复推送即覆盖。
    """
    rec = store.get_recording(recording_id)
    if rec is None:
        raise KeyError(f"recording {recording_id} not found")

    claims: list[dict[str, Any]] = []
    for o in store.observations(recording_id, kind="detected"):
        if o["source"] not in _OWN_SOURCES:
            continue
        c: dict[str, Any] = {
            "kind": "detected",
            "statement": o["content"],
            "attribute": _ATTR.get(o["aspect"], o["aspect"]),
            "value": o["value"],
            "confidence": o["confidence"],
        }
        if o["t_start"] is not None:
            c["evidence"] = [{"start_sec": o["t_start"], "end_sec": o["t_end"]}]
        claims.append(c)

    # fingerprint relations: this audio is (part of) another known recording
    for link in store.links(recording_id):
        if link["kind"] != "detected" or link["relation"] not in ("excerpt", "same_audio", "same_recording"):
            continue
        other = store.get_recording(link["other_id"])
        if not other:
            continue
        name = other.get("title") or other["uuid"][:8]
        claims.append({
            "kind": "detected",
            "statement": f"音频指纹显示与《{name}》是同一录音（{link['relation']}）",
            "attribute": "same_audio_as" if link["relation"] != "excerpt" else "excerpt_of",
            "value": {"identifiers": track_identifiers(other), "relation": link["relation"]},
            "confidence": link["score"],
        })

    # objective similarity only (model spaces would be inferences, not ours to state)
    sims = [h for h in store.similar(recording_id, k=similar_k, spaces={DESCRIPTOR_SPACE: 1.0})
            if h["per_space"].get(DESCRIPTOR_SPACE, 0) >= min_similarity]
    if sims:
        names = "、".join(f"《{h['title']}》" if h["title"] else f"#{h['recording_id']}" for h in sims[:3])
        claims.append({
            "kind": "detected",
            "statement": f"客观声学描述最接近：{names}（频谱/动态/音级分布的余弦相似度，不代表风格判断）",
            "attribute": "similar_to",
            "value": [{"identifiers": track_identifiers(store.get_recording(h["recording_id"])),
                       "cosine": round(h["per_space"][DESCRIPTOR_SPACE], 4)} for h in sims],
        })

    vec = store.vectors.get(recording_id, DESCRIPTOR_SPACE)
    from .fingerprint import DESCRIPTOR_NAMES
    features = {"descriptor_space": DESCRIPTOR_SPACE}
    if vec is not None:
        features.update({k: round(float(v), 6) for k, v in zip(DESCRIPTOR_NAMES, vec)})

    return {
        "schema_version": "1.0",
        "analysis_id": f"{PRODUCER_NAME}:{rec['uuid']}:{FP_ALGO}",
        "track": _track_ref(rec),
        "producer": {"kind": "extractor", "name": PRODUCER_NAME, "version": PRODUCER_VERSION},
        "features": features,
        "claims": claims,
    }


def push_analysis(payload: dict[str, Any], base_url: str, token: str, timeout: float = 15.0) -> dict:
    """
    POST to Ombre Brain ``/api/music/ingest``. Raises on HTTP errors.
    推送到 Ombre Brain；token 来自环境变量 OMBRE_MUSIC_TOKEN。
    """
    import httpx
    r = httpx.post(base_url.rstrip("/") + "/api/music/ingest", json=payload,
                   headers={"Authorization": f"Bearer {token}"}, timeout=timeout)
    r.raise_for_status()
    return r.json()
