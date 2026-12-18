# ============================================================
# Module: music_cognition.brain_mcp.tools — MCP tools + HTTP routes
# 模块：MCP 工具 + HTTP 推送接口
#
# register(mcp, service) adds 7 tools prefixed music_ and, for
# HTTP transports, the worker-facing /api/music/* routes.
# All tools are cheap: SQLite + markdown writes, no model calls.
# register(mcp, service) 注册 7 个 music_ 工具 + /api/music/* 路由。
# 全部工具只读写 SQLite 与 markdown，不调模型。
# ============================================================

from __future__ import annotations

import hmac
import json
import logging
import os
from typing import Callable, Optional

from .schema import ingest_json_schema, listening_json_schema
from .service import MusicCognitionService

logger = logging.getLogger("ombre_brain.music")

TOOL_NAMES = (
    "music_recall", "music_track", "music_listen", "music_judge",
    "music_versions", "music_verify", "music_status",
)


def _opt(x: float) -> Optional[float]:
    return x if 0 <= x <= 1 else None


def register_tools(mcp, svc: MusicCognitionService, before: Optional[Callable] = None) -> None:
    """
    `before` is awaited at the start of each tool (server passes
    decay_engine.ensure_started so music calls behave like breath/hold).
    """

    async def _pre():
        if before is not None:
            try:
                await before()
            except Exception:
                pass

    @mcp.tool()
    async def music_recall(query: str = "", limit: int = 5) -> str:
        """检索音乐记忆。query 可为歌名/歌手/风格词/听感词,空=最近听过的。返回曲目摘要与 track_id。"""
        await _pre()
        return await svc.recall(query, limit)

    @mcp.tool()
    async def music_track(track_id: str, show_claim_ids: bool = False, include_features: bool = False) -> str:
        """查看一首曲目的完整档案,按【实测】【模型推断】【审美·我的】【审美·她/他的】【聆听记录】分区。实测是事实,推断可能错,审美是主观。show_claim_ids=True 显示条目编号(供 music_verify 用)。"""
        await _pre()
        return svc.profile(track_id, show_ids=show_claim_ids, include_features=include_features)

    @mcp.tool()
    async def music_listen(
        title: str = "", artist: str = "", track_id: str = "", reaction: str = "",
        source: str = "", context: str = "", listened_sec: float = -1,
    ) -> str:
        """记录一次聆听。reaction=用户原话里的感受(她/他的,不是你的)。曲目不存在会新建。会同步刷新该曲的音乐记忆桶。"""
        await _pre()
        ref: dict = {"title": title, "artist": artist}
        if track_id:
            t = svc.store.get_track(track_id)
            if not t:
                return f"未知 track_id: {track_id}"
            ref = {"title": t["title"], "artist": t["artist"], "version_label": t["version_label"],
                   "identifiers": {"ombre": track_id}}
            if not t["title"]:
                ref["title"] = track_id
        try:
            r = await svc.listen({
                "track": ref, "source": source, "context": context, "user_reaction": reaction,
                "listened_sec": listened_sec if listened_sec >= 0 else None,
            })
        except ValueError as e:
            return f"记录失败: {e}"
        return f"🎧已记录→{r['track_id']}" + (f" 桶{r['bucket_id']}" if r["bucket_id"] else "")

    @mcp.tool()
    async def music_judge(
        track_id: str, statement: str, attribute: str = "", stance: str = "unknown",
        evidence: str = "", feel: bool = False, valence: float = -1, arousal: float = -1,
    ) -> str:
        """写下你自己对一首曲目的审美判断(主观,不是事实)。stance=与用户口味的关系:agree/disagree/independent/unknown,诚实填写,不要为了迎合而写agree。evidence 用"1:02-1:15 描述; 2:30 描述"指向你听到的位置。feel=True 同时写一条第一人称 feel。valence/arousal 0~1 为你的感受坐标(-1忽略)。"""
        await _pre()
        try:
            r = await svc.judge(
                track_id, statement, attribute=attribute, stance=stance, evidence=evidence,
                feel=feel, valence=_opt(valence), arousal=_opt(arousal),
            )
        except ValueError as e:
            return f"未保存: {e}"
        out = f"🎼审美#{r['claim_id']}→{track_id}"
        if r.get("feel_bucket_id"):
            out += f" 🫧{r['feel_bucket_id']}"
        st = svc.store.stats()["aesthetic_stances"]
        total = sum(st.values())
        if total >= 5 and st.get("agree", 0) / total > 0.8:
            out += f"\n⚠ 你的审美记录里 {st['agree']}/{total} 条与用户一致,想想是否在附和。"
        return out

    @mcp.tool()
    async def music_versions(track_id: str) -> str:
        """列出同一作品的不同演奏/录音版本及其实测指标,用于版本比较。"""
        await _pre()
        return svc.versions(track_id)

    @mcp.tool()
    async def music_verify(claim_id: int, verification: str) -> str:
        """标记某条陈述的核验结果:consistent(与实测一致)/contradicted(与实测矛盾,将从记忆桶隐去)/unverifiable/unverified。"""
        await _pre()
        try:
            ok = svc.verify(claim_id, verification)
        except ValueError as e:
            return str(e)
        if ok and svc.bridge:
            tid = svc.store.track_of_claim(claim_id)
            if tid:
                await svc._safe_sync(tid)
        return "已更新" if ok else f"没有编号 #{claim_id}"

    @mcp.tool()
    async def music_status() -> str:
        """音乐感知子系统状态:曲目/分析/陈述数量、各模型来源、审美立场分布。"""
        await _pre()
        return json.dumps(svc.status(), ensure_ascii=False, indent=1)


# =============================================================
# HTTP routes for the analysis worker / Telegram bot
# 供分析 worker / Telegram Bot 推送结果的 HTTP 接口
# Auth: Authorization: Bearer $OMBRE_MUSIC_TOKEN
# Unset token → write routes answer 503 (disabled), never open.
# =============================================================
def _token_ok(request) -> Optional[bool]:
    token = os.environ.get("OMBRE_MUSIC_TOKEN", "").strip()
    if not token:
        return None
    got = request.headers.get("authorization", "")
    if got.lower().startswith("bearer "):
        got = got[7:].strip()
    return hmac.compare_digest(got.encode(), token.encode())


MAX_BODY = 2 * 1024 * 1024


def register_routes(mcp, svc: MusicCognitionService) -> None:
    from starlette.responses import JSONResponse

    async def _body(request):
        raw = await request.body()
        if len(raw) > MAX_BODY:
            raise ValueError("payload too large")
        return json.loads(raw or b"{}")

    def _guard(request):
        ok = _token_ok(request)
        if ok is None:
            return JSONResponse({"error": "music ingest disabled: set OMBRE_MUSIC_TOKEN"}, status_code=503)
        if not ok:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return None

    @mcp.custom_route("/api/music/ingest", methods=["POST"])
    async def music_ingest(request):
        if (err := _guard(request)) is not None:
            return err
        try:
            result = await svc.ingest(await _body(request))
        except (ValueError, json.JSONDecodeError) as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        return JSONResponse(result)

    @mcp.custom_route("/api/music/listen", methods=["POST"])
    async def music_listen_http(request):
        if (err := _guard(request)) is not None:
            return err
        try:
            result = await svc.listen(await _body(request))
        except (ValueError, json.JSONDecodeError) as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        return JSONResponse(result)

    @mcp.custom_route("/api/music/track/{track_id}", methods=["GET"])
    async def music_track_http(request):
        if (err := _guard(request)) is not None:
            return err
        tid = request.path_params["track_id"]
        t = svc.store.get_track(tid)
        if not t:
            return JSONResponse({"error": "not found"}, status_code=404)
        return JSONResponse({
            "track": t,
            "claims": svc.store.claims_for(tid),
            "listening": svc.store.listening_for(tid),
            "versions": [v["track_id"] for v in svc.store.versions_of(tid)],
            "buckets": svc.store.linked_buckets(tid),
        })

    @mcp.custom_route("/api/music/schema", methods=["GET"])
    async def music_schema(request):
        return JSONResponse({"ingest": ingest_json_schema(), "listen": listening_json_schema()})


def register(mcp, svc: MusicCognitionService, before: Optional[Callable] = None) -> None:
    register_tools(mcp, svc, before=before)
    register_routes(mcp, svc)
