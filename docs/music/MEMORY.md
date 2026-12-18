# 音乐指纹、相似检索与长期音乐记忆 / Fingerprinting, Similarity & Long-term Music Memory

模块：`music_cognition/memory/`（Ombre Musical Cognition Engine 第 5 部分）

只依赖 `numpy` + 标准库 `sqlite3`，可选 `ffmpeg` 解码。不调用任何模型或付费 API。

## 1. 它解决什么

| 能力 | 做法 | 结果属于 |
|---|---|---|
| 这段音频是不是听过的那首？从第几秒开始？ | landmark 频谱峰值对指纹 + 时间偏移直方图 | **检测** |
| 同一首歌换了封装 / 重新编码 / 只发了一段试听 | PCM 哈希去重 → 指纹判定 `same_recording` / `excerpt` | **检测** |
| 和哪些歌听起来相近？ | 命名向量空间 + 余弦，多空间加权 RRF 融合 | 客观空间 = 检测，模型空间 = 推断 |
| 这首歌我们之间有什么记忆？ | 收听事件 + 观察 + 带遗忘曲线的记忆 | 按来源分组返回 |

## 2. 计算与存储分离

```
  worker / 本地电脑（CPU 重）                    VPS（轻量）
  ───────────────────────────                    ─────────────────────────────
  analyze_file / analyze_asset  ──JSON packet──▶  MusicMemoryStore.ingest_packet
   ffmpeg → 11025 Hz mono                          SQLite 写入、指纹索引写入
   STFT（分块）→ 指纹 + 描述子                     identify / similar / recall
```

`AnalysisPacket`（`schema: music_memory.analysis_packet/1`）是两边唯一的契约：PCM 哈希、时长、压缩后的指纹哈希、28 维客观描述子。worker 可以是任何机器，VPS 不需要安装 ffmpeg，也不做 STFT。

实测（开发用云容器，几个 CPU 核）：

| 项目 | 数值 |
|---|---|
| 分析 5 分钟 mp3 | ≈1.6 s，峰值 RSS ≈100 MB（基线 28 MB） |
| 每首 5 分钟歌曲的指纹 | ≈1.9 万个哈希，指纹库约 260 KB |
| 记忆库每首 | 几 KB（不含长文本） |
| 10 秒片段识别 | 毫秒级，一次索引查询 + numpy 直方图 |

低内存 VPS 建议：只在 VPS 上跑 `ingest/identify/similar/recall`；`analyze` 放到 worker（见第 10 部分部署方案）。如果必须在 VPS 上分析，`max_seconds` 默认 900 秒，可以调小。

## 3. 与模型解耦（换模型不重建）

1. **记忆库里没有任何以模型为键的结构。** 模型输出只是 `observations` 表的一行，带 `source` / `source_version` / `confidence`。
2. **向量按命名空间存。** `objective:builtin-v1`（内置 DSP）、`objective:librosa-v1`（特征线程）、`model:<name>-<ver>`（某个嵌入模型）。换模型 = 注册新空间 + 回填向量；旧空间可以保留或删除，记忆、观察、关系、指纹都不动。维度不同的同名空间会被拒绝，必须换版本名。
3. **指纹库只依赖音频与算法版本。** 文件名带算法版本（`fingerprints.landmark-v1.db`），换算法就是新文件，旧库随时可从音频重建。录音之间用 UUID 关联，不用自增 id。

## 4. 检测 / 推断 / 审美 三分

`observations.kind` 由数据库 `CHECK` 约束强制：

| kind | 含义 | 例子 | 规则 |
|---|---|---|---|
| `detected` | 直接从信号测量 | 时长、动态范围、频谱质心、指纹匹配 | 置信度可选 |
| `inferred` | 模型推断，可能错 | “副歌在 0:42 进入”、调性、情绪 | **必须**带置信度，可带 `t_start/t_end` 作为听觉证据时间戳 |
| `aesthetic` | 主观审美评价 | “桥段的克制很有说服力” | 来源通常是审美线程 |

`recall()` 和 `ombre_payload()` 都按这三类分组输出，写进 Ombre Brain 的文本每行都带 `[检测]` / `[推断]` / `[审美]` 前缀。新模型给出不同结论时用 `supersedes=` 取代旧观察，旧观察保留可查。

内置描述子里只有一个估计值：节拍速度（自相关粗估，可能差一倍），入库时标为低置信度并在文字里注明。“能量最强的音级”明确写了“不是调性判断”。

## 5. 数据库结构

两个 SQLite 文件，完整 DDL 在 `music_cognition/memory/schema.py`。

**`music_memory.db`**

- `works` 作品（与演奏无关）
- `recordings` 具体录音；`pcm_sha256` 唯一，`source/source_ref` 记录来自 Telegram 或网易云等
- `listening_events` 谁（`ai` / `user`）在什么渠道、什么情境、听了哪一段
- `observations` 见第 4 节
- `memories` 长期记忆（episodic / semantic / preference），`salience`、`valence`、`arousal`、`pinned`、`recall_count`、`ombre_bucket_id`
- `recording_links` 录音关系：`same_audio`、`same_recording`、`same_work`、`cover`、`live`、`remix`、`excerpt`、`similar`，各自带 kind 与来源
- `vector_spaces`、`vectors` 见第 3 节

**`fingerprints.<algo>.db`**

- `fp_recordings(recording_uuid, n_hashes, duration_s)`
- `fp_hashes(hash, rec, t)` `WITHOUT ROWID` 聚簇倒排索引

## 6. 记忆强度

与 Ombre Brain 一致的思路：

```
strength = salience × (1 + 0.3·arousal) × (1 + ln(1 + recall_count)) × 0.5^(days / half_life)
half_life = 45 天 × (1 + 0.5·recall_count)        # 每次回忆都会减慢遗忘
pinned 的记忆不衰减
```

`recall()` 会给涉及的记忆 `recall_count + 1` 并更新 `last_recalled_at`（`touch=False` 可只读）。`top_memories(n)` 返回当前最强的记忆。

## 7. Python API

```python
from music_cognition.memory import MusicMemoryStore, RecordingMeta, analyze_file

packet = analyze_file("song.mp3")                     # worker 侧
store = MusicMemoryStore("data/music_memory")          # VPS 侧
res = store.ingest_packet(packet, RecordingMeta(title="Gymnopédie No.1", performer="…",
                                                work_title="Gymnopédies", composer="Satie",
                                                source="telegram", source_ref=file_unique_id))
# res.status: new | duplicate_audio | same_recording | new_linked

store.identify(packet.fingerprint)        # [{recording_id, title, offset_s, aligned, coverage, confidence, kind}]
store.similar(res.recording_id, k=10)     # 融合所有空间；spaces={"objective:builtin-v1": 1.0} 可指定
store.add_listening_event(res.recording_id, listener="ai", channel="telegram", segment=(0, 120))
store.add_observation(res.recording_id, "inferred", "structure", "副歌 0:42 进入",
                      source="gemini-2.5-pro", confidence=0.6, t_start=42.0, t_end=58.0)
store.add_memory("她说这首适合下雨天", recording_id=res.recording_id, salience=0.8, valence=0.4, arousal=0.3)
store.recall(res.recording_id)            # 全部记忆，按检测/推断/审美分组
store.ombre_payload(res.recording_id)     # {"content", "tags", "domain"} 可直接交给 Ombre 的 hold
```

## 8. CLI

```bash
python -m music_cognition.memory analyze song.mp3 -o song.json        # worker
python -m music_cognition.memory --data /data/music ingest song.json --title "…" --listener user
python -m music_cognition.memory --data /data/music identify clip.ogg
python -m music_cognition.memory --data /data/music similar 12 -k 5
python -m music_cognition.memory --data /data/music recall 12 [--ombre]
python -m music_cognition.memory --data /data/music observe 12 inferred key "A 小调" --source m --confidence 0.6
python -m music_cognition.memory --data /data/music stats
```

数据目录也可用环境变量 `MUSIC_MEMORY_DIR`。仓库 `.gitignore` 已忽略 `data/` 和 `*.db`。

## 9. 与其它模块的接口

| 模块 | 怎么接 |
|---|---|
| 1 音频获取 | `analyze_asset(asset)` 读取 `AudioAsset` 的本地路径属性与 `sha256`；`meta_from_asset()` 映射元数据。只用鸭子类型，不强依赖其实现。 |
| 2 客观特征 | `store.vectors.register_space("objective:librosa-v1", dim)` + `store.vectors.put(rid, space, vec)`；标量结论写 `add_observation(kind="detected")`。 |
| 3 原生音频理解 | 结论写 `add_observation(kind="inferred", confidence=…, t_start=…, t_end=…)`；嵌入写 `model:<name>-<ver>` 空间。 |
| 4 审美 | 主观评价写 `kind="aesthetic"`；需要“这首以前听过吗 / 像什么”时调用 `recall` / `similar`。 |
| 6 版本比较 | `works` + `versions_of(rid)` 给出同一作品的其他录音；比较结果用 `link_recordings(a, b, "live"/"cover"/…, kind="inferred")` 写回。 |
| 7 Telegram | 收到音频先 `identify`：命中就直接 `recall`，省掉重复分析；网易云 2 分钟试听入库后会自动以 `excerpt` 关联到完整录音。 |
| 8 Ombre MCP | `brain_bridge.to_analysis_ingest(store, rid)` 生成 `AnalysisIngest` v1.0（见 `docs/music/BRAIN_MCP.md`），`push_analysis(payload, url, token)` 推到 `POST /api/music/ingest`。只推本模块自己的 `detected` 结论：客观描述、指纹关系（`excerpt_of` / `same_audio_as`）、客观相似（`similar_to`）。`track.identifiers` 含 `sha256`（文件）、`pcm_sha256`、`music_memory`（录音 UUID）、`netease` / `telegram_file_unique_id`。`analysis_id` 按录音 + 算法固定，重复推送即覆盖。`recall` / `ombre_payload` 也可直接用。 |
| 9 置信度与幻觉检测 | 指纹匹配的 `confidence` 是相对次优候选的区分度；可用 `detected` 观察交叉验证模型的 `inferred` 结论（例如模型说的时长或速度）。 |

## 10. 局限

- landmark 指纹识别**同一录音**（含转码、音量变化、加噪、截取片段），**不**识别翻唱、现场版或变速变调版本。这些交给相似检索与版本比较模块。
- 内置描述子是轻量基线，可解释但粗糙；有 Librosa / Essentia 特征后应优先使用那些空间，内置空间仍保留作无依赖兜底。
- 向量检索是暴力余弦（一万首 × 32 维约 1.3 MB 内存），曲库非常大时再换 ANN，接口不变。
- 没有 ffmpeg 时只能读 16-bit PCM WAV。

## 11. 测试

```bash
python -m pytest tests/test_music_memory.py -v
```

全部离线，用合成音频覆盖：片段识别与偏移、未知音频不误报、算法版本隔离、分析包 JSON 往返、去重 / 同一录音 / 片段关联、三类观察的约束与取代、客观相似度、换模型空间后记忆不变、记忆衰减与回忆强化、收听事件与版本、CLI 端到端。
