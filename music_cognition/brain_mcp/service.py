# ============================================================
# Module: music_cognition.brain_mcp.service — façade
# 模块：服务门面（MCP 工具与 HTTP 路由共用）
# ============================================================

from __future__ import annotations

import logging
import os
import re
from typing import Any, Optional

from pydantic import ValidationError

from .bridge import MusicMemoryBridge
from .render import fmt_ts, render_brief, render_profile, track_title
from .schema import AnalysisIngest, Claim, ClaimKind, Evidence, ListeningEventIn, TrackRef
from .store import MusicStore

logger = logging.getLogger("ombre_brain.music")

DEFAULTS = {
    "enabled": False,
    "db_path": "",            # default: <buckets_dir>/music.db
    "embed_buckets": False,   # embeddings call a paid/quota API → opt-in
    "sync_on_ingest": True,
    "base_importance": 5,
    "ai_producer_name": "claude",
}

_TS = r"(\d+):(\d{1,2}(?:\.\d+)?)|(\d+(?:\.\d+)?)s"


def _parse_ts(tok: str) -> Optional[float]:
    m = re.fullmatch(_TS, tok.strip())
    if not m:
        return None
    if m.group(1) is not None:
        return int(m.group(1)) * 60 + float(m.group(2))
    return float(m.group(3))


def parse_evidence(text: str) -> list[Evidence]:
    """
    "1:02-1:15 弦乐进入; 2:30 转调" → [Evidence, Evidence]
    Segments separated by ; or ；. A segment without a leading timestamp
    becomes a note-only evidence.
    """
    out: list[Evidence] = []
    for seg in re.split(r"[;；\n]", text or ""):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(rf"^({_TS})(?:\s*[-–~到]\s*({_TS}))?\s*(.*)$", seg)
        if m:
            start = _parse_ts(m.group(1))
            end = _parse_ts(m.group(5)) if m.group(5) else None
            note = m.group(9).strip() or None
            if end is not None and start is not None and end < start:
                start, end = end, start
            out.append(Evidence(start_sec=start, end_sec=end, note=note))
        else:
            out.append(Evidence(note=seg[:500]))
    return out


class MusicCognitionService:
    def __init__(self, store: MusicStore, bridge: Optional[MusicMemoryBridge], settings: dict):
        self.store = store
        self.bridge = bridge
        self.settings = {**DEFAULTS, **(settings or {})}

    # ---------------------------------------------------------
    # Write paths
    # ---------------------------------------------------------
    async def ingest(self, payload: dict | AnalysisIngest) -> dict:
        """Validate + store a worker analysis. Raises ValueError on bad payload."""
        try:
            data = payload if isinstance(payload, AnalysisIngest) else AnalysisIngest.model_validate(payload)
        except ValidationError as e:
            raise ValueError(_short_validation(e)) from e
        track_id, analysis_id, n = self.store.save_analysis(data)
        bucket_id = None
        if self.bridge and self.settings["sync_on_ingest"]:
            bucket_id = await self._safe_sync(track_id)
        return {"track_id": track_id, "analysis_id": analysis_id, "claims": n, "bucket_id": bucket_id}

    async def listen(self, payload: dict | ListeningEventIn) -> dict:
        try:
            ev = payload if isinstance(payload, ListeningEventIn) else ListeningEventIn.model_validate(payload)
        except ValidationError as e:
            raise ValueError(_short_validation(e)) from e
        track_id, event_id = self.store.add_listening(ev)
        bucket_id = await self._safe_sync(track_id) if self.bridge else None
        return {"track_id": track_id, "event_id": event_id, "bucket_id": bucket_id}

    async def judge(
        self,
        track_id: str,
        statement: str,
        attribute: str = "",
        value: Any = None,
        stance: str = "unknown",
        evidence: str = "",
        confidence: Optional[float] = None,
        feel: bool = False,
        valence: Optional[float] = None,
        arousal: Optional[float] = None,
    ) -> dict:
        if not self.store.get_track(track_id):
            raise ValueError(f"未知 track_id: {track_id}")
        claim = Claim(
            kind=ClaimKind.AESTHETIC,
            statement=statement,
            attribute=attribute or None,
            value=value,
            confidence=confidence,
            evidence=parse_evidence(evidence),
            stance=stance or "unknown",
        )
        producer = self.settings["ai_producer_name"]
        claim_id = self.store.add_claim(track_id, "aesthetic", producer, claim)
        result: dict[str, Any] = {"claim_id": claim_id, "track_id": track_id}
        if valence is not None:
            self.store.add_claim(track_id, "aesthetic", producer, Claim(
                kind=ClaimKind.AESTHETIC, statement=f"情绪效价 {valence:.2f}", attribute="valence",
                value=valence, stance="independent"))
        if arousal is not None:
            self.store.add_claim(track_id, "aesthetic", producer, Claim(
                kind=ClaimKind.AESTHETIC, statement=f"唤醒度 {arousal:.2f}", attribute="arousal",
                value=arousal, stance="independent"))
        if self.bridge:
            if feel:
                result["feel_bucket_id"] = await self.bridge.write_feel(
                    track_id, statement,
                    valence=0.5 if valence is None else valence,
                    arousal=0.3 if arousal is None else arousal,
                )
            result["bucket_id"] = await self._safe_sync(track_id)
        return result

    def verify(self, claim_id: int, verification: str) -> bool:
        return self.store.set_verification(claim_id, verification)

    async def _safe_sync(self, track_id: str) -> Optional[str]:
        try:
            return await self.bridge.sync_track(track_id)
        except Exception as e:  # memory sync must never lose the stored analysis
            logger.warning(f"music bucket sync failed for {track_id}: {e}")
            return None

    # ---------------------------------------------------------
    # Read paths
    # ---------------------------------------------------------
    def resolve(self, track_id: str = "", title: str = "", artist: str = "") -> Optional[str]:
        if track_id:
            return track_id if self.store.get_track(track_id) else None
        if not title:
            return None
        return self.store.resolve_track(TrackRef(title=title, artist=artist), create=False) or next(
            (t["track_id"] for t in self.store.search_tracks(f"{title}", limit=1)), None
        )

    async def recall(self, query: str = "", limit: int = 5) -> str:
        tracks = self.store.search_tracks(query, limit=max(1, min(limit, 20)))
        if not tracks:
            return "音乐记忆里没有匹配的曲目。" if query else "音乐记忆还是空的。"
        out = []
        for t in tracks:
            claims = self.store.claims_for(t["track_id"])
            out.append(render_brief(t, claims, self.store.listen_count(t["track_id"])))
            if query and self.bridge:
                for bid in self.store.linked_buckets(t["track_id"], "track"):
                    try:
                        await self.bridge.bucket_mgr.touch(bid)
                    except Exception:
                        pass
        return "\n\n".join(out)

    def profile(self, track_id: str, show_ids: bool = False, include_features: bool = False,
                include_superseded: bool = False) -> str:
        t = self.store.get_track(track_id)
        if not t:
            return f"未知 track_id: {track_id}"
        claims = self.store.claims_for(track_id, include_superseded=include_superseded)
        text = render_profile(t, claims, self.store.listening_for(track_id), per_section=30,
                              show_ids=show_ids, listen_limit=10)
        others = [v for v in self.store.versions_of(track_id) if v["track_id"] != track_id]
        if others:
            text += "\n\n【其它版本】" + "；".join(f"{track_title(v)} [{v['track_id']}]" for v in others)
        if include_features:
            for f in self.store.features_for(track_id):
                seg = ""
                if f["segment_start"] is not None:
                    seg = f" {fmt_ts(f['segment_start'])}–{fmt_ts(f['segment_end'])}"
                text += f"\n\n【原始特征 {f['producer_name']}{seg}】\n{_compact(f['features'])}"
        return text

    def versions(self, track_id: str) -> str:
        vs = self.store.versions_of(track_id)
        if not vs:
            return f"未知 track_id: {track_id}"
        if len(vs) == 1:
            return "只记得这一个版本。"
        attrs = ["tempo_bpm", "key", "duration_sec", "loudness_lufs", "dynamic_range_db"]
        lines = [f"同一作品的 {len(vs)} 个版本（仅列实测值）："]
        for v in vs:
            det = {c["attribute"]: c["value"] for c in self.store.claims_for(v["track_id"], ["detected"])
                   if c.get("attribute")}
            if v.get("duration_sec") and "duration_sec" not in det:
                det["duration_sec"] = round(v["duration_sec"], 1)
            cells = [f"{a}={det[a]}" for a in attrs if a in det]
            lines.append(f"- {track_title(v)} [{v['track_id']}] " + (" · ".join(cells) or "（暂无实测）"))
        return "\n".join(lines)

    def status(self) -> dict:
        s = self.store.stats()
        s["db_path"] = self.store.db_path
        s["memory_bridge"] = bool(self.bridge)
        s["embed_buckets"] = bool(self.settings["embed_buckets"])
        return s


def _compact(obj: Any, limit: int = 1500) -> str:
    import json
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "…"


def _short_validation(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"]) or "payload"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def music_settings(config: dict) -> dict:
    """config.yaml `music:` section + env overrides. 配置 + 环境变量覆盖。"""
    s = {**DEFAULTS, **(config.get("music") or {})}
    env = os.environ.get("OMBRE_MUSIC_ENABLED", "").strip().lower()
    if env:
        s["enabled"] = env in ("1", "true", "yes", "on")
    if os.environ.get("OMBRE_MUSIC_DB", "").strip():
        s["db_path"] = os.environ["OMBRE_MUSIC_DB"].strip()
    if not s["db_path"]:
        s["db_path"] = os.path.join(config["buckets_dir"], "music.db")
    return s


def build_service_from_config(config: dict, bucket_mgr=None, embedding_engine=None) -> MusicCognitionService:
    s = music_settings(config)
    store = MusicStore(s["db_path"])
    bridge = None
    if bucket_mgr is not None:
        bridge = MusicMemoryBridge(
            store, bucket_mgr, embedding_engine=embedding_engine,
            embed_buckets=bool(s["embed_buckets"]), base_importance=int(s["base_importance"]),
        )
    return MusicCognitionService(store, bridge, s)
