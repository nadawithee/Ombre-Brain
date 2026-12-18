# 高级音乐分析（原生音频理解模型）· `music_cognition.native_analysis`

模块 3。让一个“能直接听音频”的模型听一段音乐，输出**带时间戳的听觉证据**。
这里产出的每一条结论都是 **模型推断**（`provenance = model_inference`，入库为 `kind = inferred`），
既不是客观检测（模块 2），也不是审美评价（模块 4）。

---

## 0. 此前音频分析失败的原因（2026-12-18 只读排查）

排查方式：经用户同意，SSH 到 VPS **只读**查看 `~/rei_bot` 下的代码、`gemini_traces/`、`journalctl -u rei-bot` 和 `rei_bot.db`（只读模式打开，只看元数据，不看聊天正文）。没有修改、重启或调用任何服务。

### 结论 1（今天那次失败的直接原因）：用户发来的音频文件根本没有通往“听”的路径

| 时间（珀斯） | 证据 |
|---|---|
| 12-18 14:49:47 | `[telegram] media prepared count=1 ok=1 errors=0 types=audio` |
| 同一条 | `turns.meta = {"type": "audio", "duration": 22, "transcribed": true, "language": "por", "bytes": 728064}` |
| 14:49:49 | `[claude] request started`（当时运行时是 Claude） |

调用链：`rei_media.TelegramMediaProcessor._prepare_voice_or_audio` → ElevenLabs Scribe v2 **语音转文字** → 只把 transcript 放进 `<telegram_attachment>`，并明确告诉模型“You only receive this text: you cannot hear …”。

- Scribe 是语音识别，不是音乐理解。22 秒的音乐被当成说话转写，语言被判成葡萄牙语（`por`），得到的是乱码式“歌词”。
- Claude 本身不能输入音频；唯一的听歌工具 `music.listen` 只接受**网易云 song_id**，不接受本地文件。
- 所以对“用户直接发的音频文件”，系统**从设计上就无法分析**，不是偶发故障。
- 同一路径还有两个硬限制：超过 `ELEVENLABS_STT_MAX_SECONDS=180` 秒的音频直接 `duration-limit`（一首完整歌曲基本都会超）；超过 20 MB 的文件 Bot API 无法下载。

### 结论 2：网易云 `music.listen`（Gemini 听歌）目前是正常的

- `rei_music_listen.py describe`：下载片段 → Antigravity CLI（`agy`）用 `read_file` 读取 mp3 → 返回 listening_notes。
- `gemini_traces` 显示 12-02 起每天 1–2 次调用；**只有 12-06 出现 2 次 `listen_failed`**（song 29562240，30 秒）。12-01 到 12-06 之间听音模型从 `Gemini 3.8 Flash (Medium)` 换成了 `Gemini 4 Carbon (Medium)`；12-06 的 `backup-listen-auth` 之后又加入了 `NETEASE_MCP_TOKEN → MCP_AUTH_TOKEN` 传递。12-07 之后 traces 中再无失败。
- 12-06 那两次的具体原因**无法确认**：`listen_failed` 只表示“没有完成的 read_file 步骤或回答为空”，而子进程的 stderr 被 `DEVNULL` 丢弃了，没有留下任何日志。

### 结论 3：仍然存在的隐患（尚未触发，但会触发）

1. **超时叠加超过工具上限**：Claude 模式下 `MCP_TOOL_TIMEOUT=300000`（300 s），而一次 listen 最坏可达 ffmpeg 120 s + agy 200 s，外层还等 420 s。慢的时候工具会先被 SDK 掐断。
2. **错误不可诊断**：stderr 丢弃、所有异常压成 `listen_failed` / `failed`，登录过期、配额耗尽、超时无法区分。
3. **最长只能听 90 秒**（`MAX_SECONDS = 90`），达不到“推送前试听两分钟”。另外非 VIP 账号遇到 `freeTrialInfo` 的歌，网易云只给试听窗口（通常 30–60 s，起点固定），这是网易云侧的硬限制，任何代码都绕不过，只能如实标注 `trial_only`。

### 保留了什么

`agy` 的调用方式在生产上是可用的，所以新模块**原样保留**：私有 0700 临时目录、最小环境变量、同一份 deny 列表（禁 shell / 写文件 / 联网 / 读 OAuth token）、stream-json 协议、以“read_file 完成”作为“真的听了”的判据、`rei_gemini.cleanup_conversation` 清理。网易云下载继续复用生产的 `rei_music_listen.fetch_clip`。

---

## 1. 结构

```
music_cognition/native_analysis/
  schema.py        Evidence / SegmentResult / AnalysisResult / DetectedContext（三层来源标签）
  prompt.py        要求严格 JSON + 片段内相对时间戳；不告诉模型歌名歌手
  parse.py         JSON（含代码块/前后废话）→ 证据；不守规矩的散文输出按时间戳句子降级解析
  timecode.py      25 / "25s" / "0:25" / "1:02.5" / "1分02秒" …
  validate.py      幻觉检测与置信度校准
  segment.py       切窗（≤ 模型上限，2 s 重叠）+ ffmpeg 切成单声道 64 kbps 小片段
  engine.py        适配器链：重试、自动降级、总时间预算、并发 1
  adapters/        base（契约）· antigravity_cli（生产路径）· gemini_api（可选，计费，默认禁用）· mock
  compat.py        输出与旧 rei_music_listen 完全相同的 JSON 形状（listening_notes / error）
  ingest.py        导出 Ombre Brain AnalysisIngest v1.0，并可 POST /api/music/ingest
  rei_listen_v2.py 给 bot 用的子进程入口（网易云 song_id 或本地文件）
  cli.py           python -m music_cognition.native_analysis
```

只依赖标准库；`httpx`（已在 requirements）只在 Gemini API 适配器和推送时用到；切片需要系统 `ffmpeg/ffprobe`。

## 2. 输出

```jsonc
{
  "provenance": "model_inference",
  "label": "模型推断 / model inference — not an objective measurement",
  "analysed_start": 30, "analysed_end": 150, "heard_seconds": 120,
  "models": ["antigravity_cli:Gemini 4 Carbon (Medium)"],
  "overall_confidence": 0.61,
  "evidence": [
    {"start": 41.0, "end": 48.0, "category": "vocals", "observation": "轻柔气声女声进入",
     "model_confidence": 0.7, "confidence": 0.7, "flags": [], "provenance": "model_inference"}
  ],
  "segments": [ /* 每个窗口：用了哪个模型、每次尝试的错误类型、耗时、解析模式 */ ]
}
```

时间戳一律是**原音频的绝对秒数**（模型给的是片段内相对时间，引擎换算）。

## 3. 幻觉检测与置信度

| 检查 | 处理 |
|---|---|
| 时间戳超出片段 | 若恰好落在原曲时间范围 → 视为模型用了原曲时间，`time_rebased`；否则 `out_of_range` + `rejected`（不进公开证据，只留审计） |
| 没有时间戳 | `untimed`，置信度 ≤ 0.3 |
| 歌词 | `lyrics_unverified`，置信度 ≤ 0.6 |
| 散文而非 JSON | 置信度 × 0.85 |
| 与检测到的静默段重叠 ≥ 80% 却说有声音 | `conflicts_detected_silence`，× 0.3 |
| BPM 与检测值不符（允许 ½、2、⅔、1.5 倍） | `tempo_conflict` × 0.4；相符 `tempo_consistent` + 0.1 |
| 检测无人声却描述人声（或反之） | `conflicts_detected_*` |
| 提到了没告诉模型的歌名/歌手 | `outside_knowledge` × 0.3 |
| 任何情况 | 上限 0.9：模型推断永远不当作确定事实 |

“检测值”来自模块 2 的 `DetectedContext`，也可以直接用 [whale-listen](https://github.com/migratorywhale/whale-listen)（MIT）的音符 JSON：`DetectedContext.from_whale_listen(json)` 会算出静默段和每 10 秒音符密度。本模块不引入它的 basic-pitch/onnxruntime 依赖。

引擎级判据：模型自称听不到、`agy` 没有完成 read_file、或没有任何可用的带时间戳证据 → 这一段算失败并换下一个模型，**不会把空话当成听到了**。

## 4. 模型可替换 / 自动降级

```python
from music_cognition.native_analysis import NativeAnalysisEngine, EngineConfig
from music_cognition.native_analysis.adapters.antigravity_cli import AntigravityCliAdapter
from music_cognition.native_analysis.adapters.gemini_api import GeminiApiAdapter

engine = NativeAnalysisEngine([AntigravityCliAdapter(), GeminiApiAdapter()],
                              EngineConfig(allow_billable=False))
result = await engine.analyze(asset_or_path, start=30, duration=120, detected=ctx)
```

- 新模型 = 实现 `AudioModelAdapter.analyze(clip_path, prompt, timeout) -> ModelOutput`。
- 错误分类：`auth / quota / unavailable / billable_blocked` → 本次请求内不再用该模型；`timeout / transient / bad_output` → 重试一次；`not_heard / too_large` → 换下一个。
- `billable=True` 的适配器（Gemini API）在 `allow_billable=False`（默认）时**根本不会被调用**，只配置 key 也不会花钱。
- 结果按模型分别入库（`producer.name = "<adapter>:<model_id>"`）。换模型后旧推断可 `supersede_producer`，曲目、审美、记忆都挂在 `track_id` 上，不需要重建。

## 5. 低内存 VPS

单并发；片段 64 kbps 单声道，用完即删；总预算默认 280 s（低于 bot 的 300 s 工具超时），每次模型调用 ≤150 s 并在超时时杀掉子进程；不加载任何 ML 模型到内存。

## 6. 接入 Ombre Brain

```python
from music_cognition.native_analysis.ingest import to_analysis_ingest, push_ingest
payloads = to_analysis_ingest(result, {"title": t, "artist": a, "identifiers": {"netease": "186016", "sha256": h}})
await push_ingest(payloads, "http://127.0.0.1:8000", os.environ["OMBRE_MUSIC_TOKEN"])
```

每条证据 → 一条 `inferred` claim（`attribute` = 类别，`evidence` = 时间戳，`verification` 由上表决定：冲突 → `contradicted`，BPM 相符 → `consistent`，无时间戳 → `unverifiable`）。`analysis_id` 由模型+曲目+区间+prompt 版本哈希而来，重推幂等。测试用 PR 2 的 JSON Schema 校验了载荷。

## 7. 接入现有 bot（建议步骤，未部署）

**不改生产服务器**是本次的约束，以下由用户确认后再做：

1. 把 `music_cognition/` 放到 VPS 上 bot 能 import 的位置（或 `pip install -e`）。
2. `music.listen` / `music__listen`：把子进程从 `rei_music_listen.run_args('describe', …)` 换成
   `python -m music_cognition.native_analysis.rei_listen_v2 --song-id N --start S --duration D`。输出形状不变，多了 `evidence` 和 `error_kinds`。把外层等待从 420 s 改为 290 s，工具描述里的 `duration_seconds` 上限改为 120。
3. 用户发来的音频（结论 1）：在 `rei_media._prepare_voice_or_audio` 里对 `kind == "audio"`（以及 `audio/*` 文档）在转写之外再调用
   `rei_listen_v2 --file <私有临时文件> --duration 120`，把 `listening_notes` 作为“模型推断的听感”附进 `<telegram_attachment>`，并改掉“you cannot hear”的提示。`voice`（语音消息）保持只转写。
4. 观察 `error_kinds`，就能区分登录过期 / 配额 / 超时 / 没听到。

## 8. 测试

```bash
python -m pytest tests/test_native_analysis.py -q   # 45 passed，无网络、无付费 API
```

覆盖：时间戳解析、JSON/散文解析、全部幻觉规则、whale-listen 转换、切窗、引擎的重试/降级/预算/计费保护/适配器异常、用假 `agy` 脚本跑通 CLI 适配器（成功、没听到、配额、超时）、用 httpx MockTransport 测 Gemini API、真实 ffmpeg 切片、bot 子进程入口（假 bot 目录）、AnalysisIngest Schema 校验与推送。
