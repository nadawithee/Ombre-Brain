# ============================================================
# Module: music_cognition.brain_mcp.bridge — Ombre Brain memory integration
# 模块：与 Ombre Brain 记忆桶的整合
#
# One dynamic bucket per track (domain 音乐), rewritten from the
# music DB on every sync, so the bucket is a *view* and the DB is
# the source of truth. Claude's first-person reactions go to feel
# buckets, exactly like hold(feel=True).
# No LLM calls here: merge/dehydrate is skipped on purpose, so
# syncing music memories never costs API money. Embeddings are
# opt-in (music.embed_buckets) because they call the embedding API.
# 每首曲目一个 dynamic 桶（域=音乐），每次同步从音乐库重写：
# 桶是视图，数据库才是真相源。我的第一人称感受写成 feel 桶。
# 这里不调 LLM（跳过合并/脱水），同步零费用；embedding 需显式开启。
# ============================================================

from __future__ import annotations

import logging
from typing import Optional

from .render import render_profile, track_title
from .store import MusicStore

logger = logging.getLogger("ombre_brain.music")

MUSIC_DOMAIN = "音乐"


class MusicMemoryBridge:
    def __init__(
        self,
        store: MusicStore,
        bucket_mgr,
        embedding_engine=None,
        embed_buckets: bool = False,
        base_importance: int = 5,
    ):
        self.store = store
        self.bucket_mgr = bucket_mgr
        self.embedding_engine = embedding_engine
        self.embed_buckets = embed_buckets
        self.base_importance = base_importance

    # ---------------------------------------------------------
    def _emotion(self, claims: list[dict]) -> tuple[float, float]:
        """
        Bucket valence/arousal = my own aesthetic claims with attribute
        valence/arousal if present, else the latest model inference,
        else neutral defaults. Never the user's (that is their emotion).
        桶情感坐标优先取我的审美评价，其次模型推断，最后默认值。
        """
        def pick(attr: str) -> Optional[float]:
            for kind, pk in (("aesthetic", "aesthetic"), ("inferred", "model")):
                for c in claims:
                    if c["kind"] == kind and c["producer_kind"] == pk and c.get("attribute") == attr:
                        try:
                            v = float(c["value"])
                        except (TypeError, ValueError):
                            continue
                        if 0.0 <= v <= 1.0:
                            return v
            return None

        v = pick("valence")
        a = pick("arousal")
        return (0.5 if v is None else v, 0.3 if a is None else a)

    def _importance(self, track_id: str, claims: list[dict]) -> int:
        listens = self.store.listen_count(track_id)
        mine = sum(1 for c in claims if c["kind"] == "aesthetic" and c["producer_kind"] == "aesthetic")
        return max(1, min(9, self.base_importance + min(2, listens // 2) + min(2, mine)))

    async def _embed(self, bucket_id: str, content: str) -> None:
        if not (self.embed_buckets and self.embedding_engine):
            return
        try:
            await self.embedding_engine.generate_and_store(bucket_id, content)
        except Exception as e:  # never break a sync over embeddings
            logger.warning(f"music bucket embedding failed: {bucket_id}: {e}")

    # ---------------------------------------------------------
    async def sync_track(self, track_id: str) -> Optional[str]:
        """
        Create or refresh the track's memory bucket. Returns bucket_id.
        创建或刷新曲目记忆桶，返回桶 ID。
        """
        track = self.store.get_track(track_id)
        if not track:
            return None
        claims = self.store.claims_for(track_id)
        listens = self.store.listening_for(track_id, limit=20)
        if not claims and not listens:
            return None
        content = render_profile(
            track, claims, listens, per_section=6, drop_contradicted=True, listen_limit=5
        )
        valence, arousal = self._emotion(claims)
        importance = self._importance(track_id, claims)
        tags = [t for t in dict.fromkeys(
            [MUSIC_DOMAIN, track["artist"], track["title"], track["version_label"]]
        ) if t]
        name = f"音乐·{track['title'] or track_id}"

        for bucket_id in self.store.linked_buckets(track_id, "track"):
            ok = await self.bucket_mgr.update(
                bucket_id, content=content, tags=tags, valence=valence,
                arousal=arousal, importance=importance,
            )
            if ok:
                await self._embed(bucket_id, content)
                return bucket_id
            # bucket was deleted by hand → forget the link, recreate below
            self.store.unlink_bucket(bucket_id)

        bucket_id = await self.bucket_mgr.create(
            content=content, tags=tags, importance=importance, domain=[MUSIC_DOMAIN],
            valence=valence, arousal=arousal, name=name, bucket_type="dynamic",
        )
        self.store.link_bucket(track_id, bucket_id, "track")
        await self._embed(bucket_id, content)
        logger.info(f"music memory bucket created: {track_title(track)} → {bucket_id}")
        return bucket_id

    async def write_feel(
        self, track_id: str, text: str, valence: float = 0.5, arousal: float = 0.3
    ) -> Optional[str]:
        """First-person reaction as a feel bucket. 第一人称感受 → feel 桶。"""
        track = self.store.get_track(track_id)
        if not track or not text.strip():
            return None
        content = f"🎵 {track_title(track)}\n\n{text.strip()}"
        bucket_id = await self.bucket_mgr.create(
            content=content, tags=[], importance=5, domain=[],
            valence=valence, arousal=arousal, name=None, bucket_type="feel",
        )
        self.store.link_bucket(track_id, bucket_id, "feel")
        await self._embed(bucket_id, content)
        return bucket_id
