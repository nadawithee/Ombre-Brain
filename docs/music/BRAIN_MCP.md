# Ombre Brain × 音乐感知：MCP 接口与记忆整合

> 子包 `music_cognition/brain_mcp/` · 契约版本 `schema_version: "1.0"` · 数据库 schema v1

这一层只做三件事：**存**分析结果、**连**到 Ombre Brain 记忆桶、**给** Claude 提供 `music_*` MCP 工具。
它不解码音频、不跑 librosa/Essentia、不调用任何模型，所以可以和 Ombre Brain 一起跑在低内存 VPS 上。
重计算在独立 worker 里完成，然后通过 HTTP 把结果推进来。

```
 Telegram Bot / 网易云推送 ──► acquisition (AudioPipeline.acquire → AudioAsset)
                                    │
                         ┌──────────┴──────────┐   （重计算，可在另一台机器）
                         ▼                     ▼
                features (librosa…)     models (音频理解模型)
                  producer=extractor      producer=model
                         └──────────┬──────────┘
                                    │ POST /api/music/ingest  (Bearer OMBRE_MUSIC_TOKEN)
                                    ▼
             ┌──────── Ombre Brain 进程（轻量）────────┐
             │ music.db (SQLite)  ──►  记忆桶 domain=音乐 │
             │        ▲                     ▲           │
             │        └── music_* MCP 工具 ─┘           │
             └──────────────────────────────────────────┘
```

## 1. 三层认识论：实测 / 推断 / 审美

每一条关于音乐的陈述都是一个 `Claim`，必须带 `kind`。**生产者类型决定它能发哪种 claim**，校验在入口就做，模型没法把猜测包装成实测。

| `kind` | 含义 | 允许的 `producer.kind` | 展示分区 |
|---|---|---|---|
| `detected` | 确定性提取器测得，可复现（BPM、调性、响度、指纹…） | `extractor` | 【实测】 |
| `inferred` | 音频理解模型的判断，可能错 | `model` | 【模型推断】 |
| `aesthetic` | 主观审美 | `aesthetic`（Claude 自己）/ `human`（用户） | 【审美·我的】/【审美·她/他的】 |

其他规则：

- 只有 `extractor` 能带原始 `features` 字典。
- `inferred` 没有任何带时间戳的 `evidence` 时，展示时标 `⚠无时间戳证据`。
- `verification` = `consistent` / `contradicted` / `unverifiable` / `unverified`。标为 `contradicted` 的陈述**不会写进记忆桶**，但 `music_track` 里仍可见（标 `✗与实测矛盾`）。
- `stance`（仅审美）= `agree` / `disagree` / `independent` / `unknown`：这条审美与用户口味的关系。`music_judge` 发现 Claude 的审美记录 >80% 都是 `agree`（且至少 5 条）时会提醒“是否在附和”。
- 用户在聆听时说的话（`user_reaction`）放在【聆听记录】，**不会**被当成 Claude 的审美，也不参与记忆桶的情感坐标。

## 2. MCP 工具（默认关闭，`music.enabled: true` 或 `OMBRE_MUSIC_ENABLED=1` 开启）

全部工具只读写 SQLite 与 markdown，不调 LLM，零额外费用。

| 工具 | 参数 | 作用 |
|---|---|---|
| `music_recall` | `query=""`, `limit=5` | 按歌名/歌手/听感词/用户反应检索；空 query = 最近听过的。命中会 `touch` 对应记忆桶（与 `breath` 一致，延缓衰减） |
| `music_track` | `track_id`, `show_claim_ids=False`, `include_features=False` | 分区完整档案 + 其它版本列表 |
| `music_listen` | `title`/`artist` 或 `track_id`, `reaction`, `source`, `context`, `listened_sec` | 记录一次聆听并刷新记忆桶 |
| `music_judge` | `track_id`, `statement`, `attribute`, `stance`, `evidence`, `feel`, `valence`, `arousal` | 写 Claude 自己的审美判断；`evidence` 写成 `"1:02-1:15 弦乐进入; 2:30 转调"`；`feel=True` 同时写 feel 桶 |
| `music_versions` | `track_id` | 同一作品各版本的实测值并排（tempo_bpm / key / duration_sec / loudness_lufs / dynamic_range_db） |
| `music_verify` | `claim_id`, `verification` | 标记核验结果并刷新记忆桶 |
| `music_status` | — | 数量、各 producer（含已 superseded）、审美立场分布 |

## 3. HTTP 推送接口（给 worker / Telegram Bot）

所有写/读路由要求 `Authorization: Bearer $OMBRE_MUSIC_TOKEN`。**未设置 token 时返回 503，接口不会裸奔。** 单次请求体上限 2 MB。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/music/ingest` | 推送一次分析（`AnalysisIngest`）。同一 `analysis_id` 重复推送 = 覆盖（幂等，可放心重试） |
| POST | `/api/music/listen` | 推送一次聆听（`ListeningEventIn`） |
| GET | `/api/music/track/{track_id}` | 曲目 JSON（claims、聆听、版本、关联桶） |
| GET | `/api/music/schema` | 两个载荷的 JSON Schema（无需 token） |

返回：`{"track_id", "analysis_id", "claims", "bucket_id"}`；校验失败 422 + 精简错误信息。
JSON Schema 文件：[`schemas/analysis_ingest.v1.json`](schemas/analysis_ingest.v1.json)、[`schemas/listening_event.v1.json`](schemas/listening_event.v1.json)。

示例（模型推断，带时间戳证据）：

```json
{
  "schema_version": "1.0",
  "analysis_id": "gemini:186016:full:v1",
  "track": {"title": "Clair de Lune", "artist": "Debussy", "version_label": "Pollini",
            "identifiers": {"netease": "186016", "sha256": "…"}},
  "producer": {"kind": "model", "name": "gemini-2.5-pro", "version": "2026-06"},
  "segment": {"start_sec": 0, "end_sec": 120},
  "claims": [
    {"kind": "inferred", "statement": "中段琶音带来流水般的感觉", "attribute": "texture",
     "confidence": 0.7, "evidence": [{"start_sec": 62, "end_sec": 75, "note": "琶音"}]},
    {"kind": "inferred", "statement": "情绪偏宁静", "attribute": "valence", "value": 0.62,
     "confidence": 0.6, "evidence": [{"start_sec": 0, "end_sec": 30}]}
  ]
}
```

Python worker 可直接 `from music_cognition.brain_mcp.schema import AnalysisIngest` 在本地先校验再发送。

## 4. 曲目身份

- 内部 `track_id`（`trk_xxxxxxxxxxxx`）与任何模型无关，永不改变。
- `identifiers` 是 `{scheme: value}`，任一命中即复用已有曲目，新出现的 identifier 自动挂上去。建议 scheme：`netease`、`sha256`（文件哈希）、`chromaprint`（指纹线程）、`isrc`、`telegram_file_unique_id`。
- 没有 identifier 时按 `歌手|标题|版本` 的归一化键（大小写/全半角/标点不敏感）匹配。
- `work_key` 把同一作品的不同演奏归为一组；默认 = 归一化 `歌手|标题`（去掉括号里的 Live/Remaster 等），版本比较线程可以显式传入更准确的值。

## 5. 数据库结构（`music.db`）

| 表 | 主键 | 要点 |
|---|---|---|
| `tracks` | `track_id` | title / artist / album / duration_sec / version_label / work_key / match_key |
| `track_identifiers` | `(scheme, value)` | → track_id |
| `analyses` | `analysis_id` | producer_kind / name / version、segment、features_json、`superseded` |
| `claims` | `claim_id` | kind（CHECK 约束）、attribute、statement、value_json、confidence、evidence_json、has_timestamp、verification、stance |
| `listening_events` | `event_id` | source / context / user_reaction / listened_sec / listened_at |
| `memory_links` | `(track_id, bucket_id)` | link_type = `track` / `feel` |
| `meta` | `key` | `schema_version` |

WAL 模式、外键开启、单连接 + 锁，常驻内存很小。

## 6. 与 Ombre Brain 记忆桶的关系

- **每首曲目一个 dynamic 桶**，`domain: [音乐]`，名为 `音乐·<标题>`，tags 含歌手/标题/版本。桶正文是从 music.db 渲染出的分区摘要；每次 ingest / listen / judge / verify 都会**重写**这一个桶，而不是新建一堆碎片。music.db 是真相源，桶是给 `breath` 浮现用的视图。
- 桶的 valence/arousal：优先取 Claude 自己 `attribute=valence/arousal` 的审美 claim，其次取模型推断，最后默认 0.5/0.3。**从不取用户的情绪。**
- importance = `base_importance` + 聆听次数加成（≤2）+ 自己写过审美的加成（≤2），上限 9（不会自动钉选）。
- 桶正常参与衰减。被手动删除的桶，下次同步会重建并更新链接。
- `music_judge(feel=True)` 额外写一条 feel 桶（与 `hold(feel=True)` 同目录），并链接到曲目。
- 同步路径**不调用** dehydrator（不做 LLM 合并/打标），embedding 默认关闭（`music.embed_buckets`），因此不会产生额外 API 费用。
- 桶同步失败（磁盘、权限）只记 WARNING，分析结果照样入库。

## 7. 更换音频理解模型

1. 新模型的 worker 用新的 `producer.name` 推送结果，旧数据原样保留。
2. 需要时调用 `MusicStore.supersede_producer("旧模型名")`（可限定 track_id）把旧推断从默认视图隐藏；`include_superseded=True` 仍可查到。
3. 曲目身份、审美 claim、聆听记录、记忆桶链接都只挂在 `track_id` 上，**全部不受影响，不需要重建。**

## 8. 各并行模块怎么对接

| 模块 | 对接方式 |
|---|---|
| 1 音频获取 | `AudioPipeline.acquire(source) → AudioAsset`；把文件 sha256 / 网易云 id 填进 `track.identifiers` |
| 2 客观特征 | `producer.kind="extractor"`，发 `detected` claims + `features`；attribute 建议用 `tempo_bpm` `key` `loudness_lufs` `dynamic_range_db`（`music_versions` 会直接并排展示这些） |
| 3 高级分析 | `producer.kind="model"`，发 `inferred` claims，尽量带时间戳 `evidence` 与 `confidence` |
| 4 审美系统 | Claude 通过 `music_judge`；离线组件可用 `producer.kind="aesthetic"` 推送，并如实填写 `stance` |
| 5 指纹/相似 | `identifiers.chromaprint`；相似检索结果可作为 `detected` claim（attribute `similar_to`, value = track_id 列表） |
| 6 版本比较 | 同 `work_key` + 不同 `version_label`；比较结论按来源分别作为 detected / inferred 推送 |
| 7 Telegram | 用户发来的文字感受走 `/api/music/listen` 的 `user_reaction` |
| 9 幻觉检测 | 推送时直接填 `verification`，或事后调 `music_verify` / `MusicStore.set_verification` |

## 9. 部署

```yaml
# config.yaml
music:
  enabled: true
```

```bash
export OMBRE_MUSIC_TOKEN=$(python -c "import secrets;print(secrets.token_urlsafe(32))")
# 可选：buckets_dir 在 iCloud/网盘里时，把 SQLite 放到本地盘
export OMBRE_MUSIC_DB=/var/lib/ombre/music.db
```

不开启时，服务器行为与原来完全一致（工具列表仍是原有 6 个）。模块加载出错只会记 WARNING 并关闭音乐功能，不影响记忆服务。

### 依赖说明
`requirements.txt` 原来是 `mcp>=1.0.0`。现在 PyPI 上的 mcp 2.x 已把 `FastMCP` 改名为 `MCPServer`，按原写法**重新构建镜像会让 server.py 直接导入失败**。本次改为 `mcp>=1.0.0,<2`。

## 10. 测试

```bash
python -m pytest tests/test_music_brain_mcp.py -v --asyncio-mode=auto
```

28 项，全部在临时目录运行，不联网、不需要 API key：契约校验（生产者/类型不匹配被拒）、幂等、换模型后审美与链接保留、版本归组、一曲一桶、矛盾陈述从桶中隐去、我的情感坐标优先于模型、用户反应不混入我的审美、同步不调 LLM、桶写入失败不丢数据、MCP 工具端到端、附和提醒、HTTP 鉴权/422/503。
