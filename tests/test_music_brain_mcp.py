# ============================================================
# Tests: music_cognition.brain_mcp — MCP interface + memory bridge
# 测试：音乐感知 MCP 接口与记忆整合（无需 API key，不访问网络）
# ============================================================

import json

import pytest
from pydantic import ValidationError

from bucket_manager import BucketManager
from music_cognition.brain_mcp import (
    AnalysisIngest, MusicCognitionService, MusicMemoryBridge, MusicStore,
)
from music_cognition.brain_mcp.service import (
    build_service_from_config, music_settings, parse_evidence,
)
from music_cognition.brain_mcp.store import default_work_key


def extractor_payload(**over):
    p = {
        "analysis_id": "ana-librosa-1",
        "track": {
            "title": "Clair de Lune", "artist": "Debussy", "version_label": "Pollini",
            "duration_sec": 301.5, "identifiers": {"netease": "186016"},
        },
        "producer": {"kind": "extractor", "name": "librosa", "version": "0.11"},
        "features": {"tempo_bpm": 66.2, "rms_mean": 0.041},
        "claims": [
            {"kind": "detected", "statement": "速度约 66 BPM", "attribute": "tempo_bpm",
             "value": 66.2, "confidence": 0.9},
            {"kind": "detected", "statement": "调性 降D大调", "attribute": "key", "value": "Db major",
             "confidence": 0.8},
        ],
    }
    p.update(over)
    return p


def model_payload(**over):
    p = {
        "analysis_id": "ana-gemini-1",
        "track": {"identifiers": {"netease": "186016"}},
        "producer": {"kind": "model", "name": "gemini-2.5-pro"},
        "claims": [
            {"kind": "inferred", "statement": "中段琶音带来流水般的感觉", "attribute": "texture",
             "confidence": 0.7, "evidence": [{"start_sec": 62, "end_sec": 75, "note": "琶音"}]},
            {"kind": "inferred", "statement": "有弦乐伴奏", "confidence": 0.4},
            {"kind": "inferred", "statement": "情绪偏宁静", "attribute": "valence", "value": 0.62,
             "confidence": 0.6, "evidence": [{"start_sec": 0, "end_sec": 30}]},
        ],
    }
    p.update(over)
    return p


@pytest.fixture
def bm(test_config):
    return BucketManager(test_config)


@pytest.fixture
def svc(tmp_path, bm):
    store = MusicStore(str(tmp_path / "music.db"))
    return MusicCognitionService(store, MusicMemoryBridge(store, bm), {})


# ------------------------------------------------------------
# Schema: epistemic separation is enforced at the contract
# ------------------------------------------------------------
class TestSchema:
    def test_model_cannot_emit_detected(self):
        bad = model_payload(claims=[{"kind": "detected", "statement": "120 BPM"}])
        with pytest.raises(ValidationError, match="may not emit"):
            AnalysisIngest.model_validate(bad)

    def test_extractor_cannot_emit_aesthetic(self):
        bad = extractor_payload(claims=[{"kind": "aesthetic", "statement": "很美"}])
        with pytest.raises(ValidationError):
            AnalysisIngest.model_validate(bad)

    def test_only_extractor_sends_raw_features(self):
        bad = model_payload(features={"tempo_bpm": 120})
        with pytest.raises(ValidationError, match="only extractor"):
            AnalysisIngest.model_validate(bad)

    def test_stance_only_on_aesthetic(self):
        bad = model_payload(claims=[{"kind": "inferred", "statement": "x", "stance": "agree"}])
        with pytest.raises(ValidationError):
            AnalysisIngest.model_validate(bad)

    def test_track_needs_title_or_identifier(self):
        with pytest.raises(ValidationError):
            AnalysisIngest.model_validate(model_payload(track={"artist": "x"}))

    def test_unknown_fields_rejected(self):
        with pytest.raises(ValidationError):
            AnalysisIngest.model_validate(extractor_payload(surprise=1))

    def test_evidence_order(self):
        bad = model_payload(claims=[{"kind": "inferred", "statement": "x",
                                     "evidence": [{"start_sec": 10, "end_sec": 5}]}])
        with pytest.raises(ValidationError):
            AnalysisIngest.model_validate(bad)

    def test_parse_evidence(self):
        ev = parse_evidence("1:02-1:15 弦乐进入; 2:30 转调；纯备注")
        assert (ev[0].start_sec, ev[0].end_sec, ev[0].note) == (62, 75, "弦乐进入")
        assert ev[1].start_sec == 150 and ev[1].end_sec is None
        assert ev[2].start_sec is None and ev[2].note == "纯备注"


# ------------------------------------------------------------
# Store: identity, idempotency, model swap
# ------------------------------------------------------------
class TestStore:
    def test_identifier_resolves_same_track(self, svc):
        s = svc.store
        t1, _, _ = s.save_analysis(AnalysisIngest.model_validate(extractor_payload()))
        t2, _, _ = s.save_analysis(AnalysisIngest.model_validate(model_payload()))
        assert t1 == t2
        assert s.get_track(t1)["identifiers"] == {"netease": "186016"}

    def test_reingest_same_analysis_id_replaces(self, svc):
        s = svc.store
        p = AnalysisIngest.model_validate(extractor_payload())
        tid, _, _ = s.save_analysis(p)
        s.save_analysis(p)
        assert len(s.claims_for(tid, ["detected"])) == 2

    @pytest.mark.asyncio
    async def test_model_swap_keeps_aesthetic_and_links(self, svc):
        r = await svc.ingest(model_payload())
        tid = r["track_id"]
        await svc.judge(tid, "左手的低音比旋律更打动我", stance="independent")
        buckets_before = svc.store.linked_buckets(tid)
        # swap the audio model: old model hidden, new model added
        assert svc.store.supersede_producer("gemini-2.5-pro") == 1
        await svc.ingest(model_payload(
            analysis_id="ana-newmodel-1", producer={"kind": "model", "name": "new-audio-llm"},
            claims=[{"kind": "inferred", "statement": "rubato 明显", "confidence": 0.8,
                     "evidence": [{"start_sec": 10}]}]))
        claims = svc.store.claims_for(tid)
        names = {c["producer_name"] for c in claims}
        assert "gemini-2.5-pro" not in names and "new-audio-llm" in names
        assert any(c["kind"] == "aesthetic" for c in claims)
        assert svc.store.linked_buckets(tid) == buckets_before
        # superseded data is still there when asked for
        assert any(c["producer_name"] == "gemini-2.5-pro"
                   for c in svc.store.claims_for(tid, include_superseded=True))

    def test_versions_group_by_work(self, svc):
        s = svc.store
        a, _, _ = s.save_analysis(AnalysisIngest.model_validate(extractor_payload()))
        b, _, _ = s.save_analysis(AnalysisIngest.model_validate(extractor_payload(
            analysis_id="ana-2",
            track={"title": "Clair de Lune (Live)", "artist": "Debussy", "version_label": "Zimerman"})))
        assert a != b
        assert {v["track_id"] for v in s.versions_of(a)} == {a, b}
        assert default_work_key("Debussy", "Clair de Lune (Live)") == default_work_key("debussy", "Clair de Lune")

    def test_search(self, svc):
        s = svc.store
        tid, _, _ = s.save_analysis(AnalysisIngest.model_validate(model_payload(
            track={"title": "Clair de Lune", "artist": "Debussy"})))
        assert s.search_tracks("debussy")[0]["track_id"] == tid
        assert s.search_tracks("琶音")[0]["track_id"] == tid
        assert s.search_tracks("186016") == []  # identifiers belong to the other payload
        assert s.search_tracks("") [0]["track_id"] == tid


# ------------------------------------------------------------
# Bridge: Ombre Brain buckets
# ------------------------------------------------------------
class TestBridge:
    @pytest.mark.asyncio
    async def test_ingest_creates_one_music_bucket_and_updates_it(self, svc, bm):
        r1 = await svc.ingest(extractor_payload())
        r2 = await svc.ingest(model_payload())
        assert r1["bucket_id"] and r1["bucket_id"] == r2["bucket_id"]
        b = await bm.get(r1["bucket_id"])
        assert b["metadata"]["domain"] == ["音乐"]
        assert b["metadata"]["type"] == "dynamic"
        text = b["content"]
        assert text.index("【实测】") < text.index("【模型推断】")
        assert "⚠无时间戳证据" in text  # "有弦乐伴奏" has no timestamp
        # valence came from model inference (no own aesthetic yet)
        assert b["metadata"]["valence"] == pytest.approx(0.62)

    @pytest.mark.asyncio
    async def test_contradicted_claims_hidden_from_bucket(self, svc, bm):
        r = await svc.ingest(model_payload())
        cid = next(c["claim_id"] for c in svc.store.claims_for(r["track_id"])
                   if c["statement"] == "有弦乐伴奏")
        svc.verify(cid, "contradicted")
        await svc.bridge.sync_track(r["track_id"])
        b = await bm.get(r["bucket_id"])
        assert "有弦乐伴奏" not in b["content"]
        assert "与实测矛盾" in svc.profile(r["track_id"])  # but still visible on request

    @pytest.mark.asyncio
    async def test_judge_writes_feel_and_own_emotion_wins(self, svc, bm):
        r = await svc.ingest(model_payload())
        j = await svc.judge(r["track_id"], "我更喜欢它停顿的地方", stance="disagree",
                            evidence="2:10-2:20 休止", feel=True, valence=0.8, arousal=0.2)
        feel = await bm.get(j["feel_bucket_id"])
        assert feel["metadata"]["type"] == "feel"
        main = await bm.get(j["bucket_id"])
        assert main["metadata"]["valence"] == pytest.approx(0.8)  # mine beats model's 0.62
        assert "【审美·我的】" in main["content"]
        assert set(svc.store.linked_buckets(r["track_id"])) == {j["bucket_id"], j["feel_bucket_id"]}

    @pytest.mark.asyncio
    async def test_user_reaction_kept_apart_from_ai_taste(self, svc, bm):
        r = await svc.listen({"track": {"title": "夜曲", "artist": "周杰伦"}, "source": "telegram",
                              "user_reaction": "副歌太吵了", "listened_sec": 120})
        b = await bm.get(r["bucket_id"])
        assert "副歌太吵了" in b["content"] and "【聆听记录】" in b["content"]
        assert "【审美·我的】" not in b["content"]

    @pytest.mark.asyncio
    async def test_deleted_bucket_is_recreated(self, svc, bm):
        r = await svc.ingest(extractor_payload())
        await bm.delete(r["bucket_id"])
        new = await svc.bridge.sync_track(r["track_id"])
        assert new and new != r["bucket_id"]
        assert svc.store.linked_buckets(r["track_id"], "track") == [new]

    @pytest.mark.asyncio
    async def test_no_model_calls_on_sync(self, svc, monkeypatch):
        # the bridge must never touch the dehydrator / LLM
        import dehydrator
        async def boom(*a, **k):
            raise AssertionError("LLM called")
        monkeypatch.setattr(dehydrator.Dehydrator, "analyze", boom)
        monkeypatch.setattr(dehydrator.Dehydrator, "merge", boom)
        await svc.ingest(extractor_payload())

    @pytest.mark.asyncio
    async def test_store_survives_bucket_failure(self, tmp_path):
        class Broken:
            async def create(self, **k): raise OSError("disk full")
            async def update(self, *a, **k): raise OSError("disk full")
        store = MusicStore(str(tmp_path / "m.db"))
        s = MusicCognitionService(store, MusicMemoryBridge(store, Broken()), {})
        r = await s.ingest(extractor_payload())
        assert r["bucket_id"] is None and store.claims_for(r["track_id"])


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
class TestConfig:
    def test_disabled_by_default_and_env_override(self, test_config, monkeypatch):
        monkeypatch.delenv("OMBRE_MUSIC_ENABLED", raising=False)
        assert music_settings(test_config)["enabled"] is False
        assert music_settings(test_config)["db_path"].endswith("music.db")
        monkeypatch.setenv("OMBRE_MUSIC_ENABLED", "1")
        assert music_settings(test_config)["enabled"] is True

    def test_embeddings_off_by_default(self, test_config, bm):
        svc = build_service_from_config(test_config, bm, embedding_engine=object())
        assert svc.bridge.embed_buckets is False


# ------------------------------------------------------------
# MCP tools + HTTP routes, through a real FastMCP instance
# ------------------------------------------------------------
@pytest.fixture
def app(svc):
    from mcp.server.fastmcp import FastMCP
    from music_cognition.brain_mcp.tools import register
    m = FastMCP("test")
    register(m, svc)
    return m


def _text(res):
    content = res[0] if isinstance(res, tuple) else res
    return "\n".join(getattr(c, "text", "") for c in content)


class TestMcpTools:
    @pytest.mark.asyncio
    async def test_tools_registered(self, app):
        from music_cognition.brain_mcp.tools import TOOL_NAMES
        names = {t.name for t in await app.list_tools()}
        assert set(TOOL_NAMES) <= names

    @pytest.mark.asyncio
    async def test_end_to_end(self, app, svc):
        r = await svc.ingest(extractor_payload())
        await svc.ingest(model_payload())
        tid = r["track_id"]
        out = _text(await app.call_tool("music_recall", {"query": "Debussy"}))
        assert tid in out
        prof = _text(await app.call_tool("music_track", {"track_id": tid, "show_claim_ids": True}))
        assert "【实测】" in prof and "#1 " in prof
        j = _text(await app.call_tool("music_judge", {
            "track_id": tid, "statement": "太甜了，我不太买账", "stance": "disagree"}))
        assert j.startswith("🎼审美#")
        bad = _text(await app.call_tool("music_judge", {"track_id": "trk_nope", "statement": "x"}))
        assert "未保存" in bad
        lst = _text(await app.call_tool("music_listen", {"track_id": tid, "reaction": "好听"}))
        assert tid in lst
        assert svc.store.listen_count(tid) == 1
        v = _text(await app.call_tool("music_verify", {"claim_id": 1, "verification": "consistent"}))
        assert v == "已更新"
        st = json.loads(_text(await app.call_tool("music_status", {})))
        assert st["tracks"] == 1 and st["aesthetic_stances"] == {"disagree": 1}

    @pytest.mark.asyncio
    async def test_pandering_warning(self, app, svc):
        r = await svc.ingest(extractor_payload())
        out = ""
        for i in range(6):
            out = _text(await app.call_tool("music_judge", {
                "track_id": r["track_id"], "statement": f"同意{i}", "stance": "agree"}))
        assert "附和" in out


class TestHttpRoutes:
    @pytest.fixture
    def client(self, app):
        from starlette.testclient import TestClient
        return TestClient(app.streamable_http_app())

    def test_disabled_without_token(self, client, monkeypatch):
        monkeypatch.delenv("OMBRE_MUSIC_TOKEN", raising=False)
        assert client.post("/api/music/ingest", json=extractor_payload()).status_code == 503

    def test_auth_and_ingest(self, client, monkeypatch, svc):
        monkeypatch.setenv("OMBRE_MUSIC_TOKEN", "s3cret")
        assert client.post("/api/music/ingest", json=extractor_payload()).status_code == 401
        h = {"Authorization": "Bearer s3cret"}
        r = client.post("/api/music/ingest", json=extractor_payload(), headers=h)
        assert r.status_code == 200, r.text
        tid = r.json()["track_id"]
        bad = client.post("/api/music/ingest", headers=h,
                          json=model_payload(claims=[{"kind": "detected", "statement": "x"}]))
        assert bad.status_code == 422 and "may not emit" in bad.json()["error"]
        got = client.get(f"/api/music/track/{tid}", headers=h).json()
        assert got["track"]["title"] == "Clair de Lune" and len(got["claims"]) == 2
        lr = client.post("/api/music/listen", headers=h,
                         json={"track": {"identifiers": {"netease": "186016"}}, "source": "netease",
                               "listened_sec": 120})
        assert lr.json()["track_id"] == tid

    def test_schema_endpoint(self, client):
        s = client.get("/api/music/schema").json()
        assert "producer" in s["ingest"]["properties"]
