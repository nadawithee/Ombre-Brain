# Ombre Musical Cognition Engine · 模块 4：AI 独立音乐审美系统

代码：`music_cognition/aesthetics/` · 测试：`tests/test_music_aesthetics.py`
依赖：仅 Python 标准库 + SQLite（不需要 numpy、音频库或任何 API Key），可以直接放在低内存 VPS 上。

## 1. 目标

让 AI 对音乐形成**自己的**审美判断，并且这种审美会随听歌经验持续演化，而不是退化成“用户喜欢什么就说什么好”。

## 2. 三层输出（硬性区分）

| 层 | 代码中的 `layer` | 来源 | 能否作为输入 |
|---|---|---|---|
| 实际检测 | `detected` | 模块 2（Librosa / Essentia）的信号测量 | 可以 |
| 模型推断 | `inferred` | 模块 3（原生音频理解模型），必须带置信度，可带时间戳 | 可以 |
| 主观审美评价 | `subjective` | 本模块输出 | **不可以**（`Observation` 构造时直接拒绝） |

`format_judgment_text()` 会把三层分别放在【实际检测】【模型推断】【主观审美评价】标题下，主观部分带“这是我自己的看法，不是检测事实”的说明，每条理由都引用具体证据（层级、来源、时间段）。

## 3. 与音频模型解耦（换模型不重建数据库）

```
模块2 原始特征 ─┐                       ┌─ 审美价值权重 (aesthetic_values)
               ├─ adapters.py ─► 规范描述符 ─► 引擎 ─┼─ 品味参数 (taste_params)
模块3 模型输出 ─┘   (唯一知道具体       (0..1, 15 个)      ├─ 听歌经历 (exposures)
                     模型的地方)                            └─ 判断/反馈/版本
```

- 数据库只存**规范描述符空间**里的值（`descriptors.py: CANONICAL_DESCRIPTORS`，如 `dynamic_range`、`harmonic_complexity`、`tension_arc` 等 15 项），从不存模型原始输出或 embedding。
- 每条观测带 `source` 与 `source_version`。换模型只需：写/改一个 adapter，新模型的观测作为新行追加。审美权重、听歌经历、历史判断全部保持有效（见测试 `test_swapping_model_keeps_taste_and_history`）。
- `source_trust` 表按来源学习可信度：模型推断与同一曲目的检测值相差 > 0.35 记为冲突，冲突越多可信度越低（下限 0.2）。这也是给模块 9 的一个简单幻觉信号。

## 4. 审美价值（`values.py`）

| 价值 | 含义 | 先验权重 |
|---|---|---|
| coherence 完成度与一致性 | 调性清晰、律动稳定、混音干净 | 1.0 |
| order_and_surprise 秩序与意外的平衡 | Berlyne 倒 U 曲线：在**引擎自己的**最佳复杂度附近最好 | 1.2 |
| expressiveness 表现力 | 演奏细节、动态、张力 | 1.1 |
| texture 音色质感 | 音色丰富度 + 明亮度适中 | 0.8 |
| narrative 结构叙事 | 段落对比、铺垫与释放 | 0.9 |
| restraint 克制 | 惩罚响度战争式的过度压缩 | 0.6 |
| novelty 新鲜感 | 与自己听过的音乐的距离（也是温和的倒 U） | 0.7 |

缺失的描述符只降低覆盖率与置信度，不会被当成 0。

## 5. 如何演化，又如何避免迎合

1. **先判断后看反馈（blind-first）**：`evaluate()` 完全不读 `user_feedback`。判断先落库，反馈只能挂在已有判断上。
2. **习惯化**：每听一首，`optimal_complexity` 向“刚听到的复杂度 + 探索偏置 0.06”移动一点（上下限 0.25–0.85）。听得越多越复杂的音乐，口味越往复杂走；这条路径只来自听歌经验，不来自评分。
3. **自洽反思**：`reflect()` 看最近 60 次判断，真正能区分作品好坏的价值（分数离散度高）加权，对什么都打一样分的价值减权。
4. **用户通道有上限**：
   - 每轮每个价值最多变化 `user_max_step = 0.03`；
   - 终身“偏离先验”的预算 `user_drift_budget = 0.6`，用完后用户反馈只能让权重回到先验，不能继续推远；
   - **回音守卫**：如果引擎与用户的一致率 ≥ 85%，这一轮用户通道暂停（说明已经在附和用户了）；
   - 至少 5 条新反馈才会参考，每条反馈只用一次。
5. **人格锚**：每轮把权重往先验拉 5%，权重限制在先验的 0.4–2 倍之间，单轮单项最大变化 0.08。
6. **可审计、可回滚**：每次反思写入 `taste_versions` 完整快照；每条判断记录产生它的审美版本；`rollback(v)` 恢复旧版本（以新版本形式记录）。
7. **独立性指标**：`taste_profile()["independence_index"] = 1 − max(0, corr(引擎分数, 用户评分))`，用于长期观察是否滑向迎合。

## 6. 数据库结构

见 `music_cognition/aesthetics/schema.sql`。表：`meta`、`tracks`、`observations`、`source_trust`、`aesthetic_values`、`taste_params`、`exposures`、`judgments`、`user_feedback`、`taste_versions`。`meta` 中记录 `schema_version` 与 `descriptor_vocab_version`。

## 7. 对其它模块的接口约定

全部在 `music_cognition/aesthetics/tools.py`，输入输出都是普通 dict，可以直接包装成 MCP 工具或 Telegram 回复。

```python
from music_cognition.aesthetics import tools

tools.ingest_analysis({
  "track_id": "netease:12345",          # 模块 5 可提供稳定 ID；external_ref 可放指纹 ID
  "title": "...", "artist": "...", "external_ref": "fp:abcd",
  "signal": {                            # 模块 2
    "source": "librosa", "source_version": "0.10.2",
    "features": {"dynamic_range_db": 14, "spectral_centroid_hz": 1800, ...},
    "segments": [{"t_start": 0, "t_end": 30, "features": {...}}]
  },
  "model": {                             # 模块 3
    "source": "gemini-2.5-flash", "source_version": "2025-xx",
    "items": [{"descriptor": "tension_arc", "value": 0.8, "confidence": 0.7,
               "t_start": 95, "t_end": 140, "note": "第二段逐渐堆叠"}]
  }
})
tools.evaluate_track("netease:12345", as_text=True)   # 返回分层结果 + Telegram 文本
tools.submit_feedback("netease:12345", rating=0.8, comment="...", user_id="tg:42")
tools.reflect("daily")                                  # 建议每天或每 N 首调用一次
tools.taste_profile()
```

- **模块 2** 已识别的特征键见 `adapters.SIGNAL_FEATURE_MAP`；也可以直接给出 0..1 的规范描述符。未识别的键会在 `signal_ignored_keys` 里返回，不会被静默丢弃。
- **模块 3** 只需输出上面的 `items` 列表，描述符名必须在 `CANONICAL_DESCRIPTORS` 中；非法条目会在 `model_rejected_items` 里返回。
- **模块 7（Telegram）**：用户的 👍/👎 或 1–5 星映射为 0..1 后调用 `submit_feedback`；展示用 `evaluate_track(..., as_text=True)["text"]`。
- **模块 8（MCP）**：建议暴露 `music_evaluate`、`music_feedback`、`music_taste_profile` 三个工具，直接转发到上面的函数。

## 7.1 与 Ombre Brain 契约对齐（`AnalysisIngest` v1.0，见 `docs/music/BRAIN_MCP.md` 第 8 节）

本模块不导入 `brain_mcp`（保持零第三方依赖），只读写符合契约的 dict；装了 `brain_mcp` 时测试会用真实的 pydantic 模型校验输出。代码在 `music_cognition/aesthetics/brain_bridge.py`。

**输入**：`tools.ingest_brain_payload(payload)` 直接吃 worker 推给 `/api/music/ingest` 的同一份载荷。
- `producer.kind="extractor"` → `detected` 观测（来自 `features` 和数值型 `detected` claim，`segment` 作为时间范围）。
- `producer.kind="model"` → `inferred` 观测（取第一个带时间戳的 `evidence` 作为时间段，`statement` 作为说明）。
- `producer.kind="aesthetic"/"human"` → **忽略**：别人的审美永远不是关于音乐本身的证据。
- `verification="contradicted"` 的 claim 直接丢弃；没有数值映射的 claim（如 `key`、文字型 `texture`）在 `skipped_claims` 里返回。
- 曲目身份：`identifiers`（`netease` / `sha256` / `chromaprint` / `isrc` / `telegram_file_unique_id`）任一命中即为同一曲目，新 identifier 自动挂上；本地 `track_id` 按 `netease > isrc > chromaprint > sha256` 生成，如 `netease:186016`。

**输出**：`tools.export_for_brain(track_id)` 生成 `producer.kind="aesthetic"`、`name="ombre-aesthetics"`、`version="taste-vN"` 的载荷；`tools.push_judgment(track_id)` 用 `OMBRE_BRAIN_URL` + `OMBRE_MUSIC_TOKEN` POST 到 `/api/music/ingest`（只在显式调用时发送）。
- `analysis_id = aesthetic:<track_id>:v<审美版本>`：同一审美版本重评会幂等覆盖，审美演化后会留下新记录。
- claims：`aesthetic.overall`（总分）、每条理由一条 `aesthetic.<价值名>`、以及我听到的 `valence` / `arousal`（供记忆桶情感坐标使用）。每条 evidence 带 `feature`、`value`、时间戳和【实测/模型推断·来源】说明。
- `stance`：判断时不看用户评分；导出时才读该曲最新评分来填写：无评分为 `independent`，差距 ≤0.15 为 `agree`，≥0.35 为 `disagree`。这样 `music_judge` 的“是否在附和”提醒能看到真实分布。

## 8. 部署

- 数据库路径：环境变量 `OMBRE_AESTHETICS_DB`（默认 `./data/music_aesthetics.db`），放在持久卷里。
- 内存：纯 Python + SQLite，常驻开销约几 MB；所有计算是 O(描述符数 × 最近曝光数)，可以与 Ombre Brain 同进程运行，不需要单独容器。
- 本地试跑：`python -m music_cognition.aesthetics demo`；查看口味：`python -m music_cognition.aesthetics profile --db ./data/music_aesthetics.db`。
- 测试：`python -m pytest tests/test_music_aesthetics.py -v`。

## 9. 已知局限 / 后续

- 描述符的归一化区间（`SIGNAL_FEATURE_MAP`）是经验值，等模块 2 产出真实数据后需要按实际分布校准。
- 审美价值是手写的可解释函数；以后可以加新价值，但应保持“先验 + 有界演化”的结构。
- 目前 `reflect()` 需要外部调度（cron 或 bot 每 N 首触发一次）。
