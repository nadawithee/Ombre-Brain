# 原生听歌 provider · `music_cognition.native_analysis`

模块 3。让能直接听音频的模型去听一段音乐，输出**带时间戳的听觉证据**，全部属于 **模型推断**（`kind = inferred`）。
降级链、重试、熔断、预算、幻觉检测、置信度和 Ombre Brain 导出统一由模块 9（`music_cognition.models`，[MODELS.md](MODELS.md)）负责；本包只提供“agy 听歌”这一个 provider 和给 bot 用的入口。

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
  provider.py       AntigravityCliProvider：在 import 时 register_adapter("agy", …)
  segment.py        ffmpeg 切片（单声道 64 kbps）与切窗
  compat.py         VerifiedAnalysis → 旧 rei_music_listen 的 JSON 形状（listening_notes / error）
  rei_listen_v2.py  给 bot 的子进程入口（网易云 song_id 或本地文件），也是 `python -m music_cognition.native_analysis`
  whale.py          whale-listen（MIT）音符 JSON → ObjectiveFeatures（时长、起音、静默活动曲线）
```

启用：

```bash
MUSIC_ADAPTER_MODULES=music_cognition.native_analysis.provider
MUSIC_MODEL_CHAIN=agy,gemini,features_only     # agy 在前；付费适配器默认不调用
REI_GEMINI_BIN=~/rei_bot/.antigravity-runtime/agy
REI_LISTEN_MODEL="Gemini 4 Carbon (Medium)"
```

## 2. provider 契约（对接模块 9）

- `Capabilities(max_duration_s=120, native_audio=True, cost_tier=FREE)`：用 bot 自己的 CLI 登录，`useG1Credits=false`，不产生计费。超过 120 秒的请求由路由器跳过，调用方用 `segment_start_s/segment_end_s` 指定要听的两分钟。
- 输入：`audio_path`（本地文件，按 segment 切片），或 `source_ids["netease_id"]`（复用生产的 `rei_music_listen.fetch_clip` 下载，网易云 cookie 不进入本进程以外的地方；生产里 90 秒的上限在这里放宽到 120 秒）。
- 提示词与解析用模块 9 的 `SYSTEM_PROMPT` / `build_user_prompt` / `parse_model_output`，所有 provider 输出可比。模型拿到的是片段内相对时间，provider 加上片段起点转成**原曲绝对秒**；超出片段范围的时间戳会被清空（这条说法保留但无时间），并写进 warnings。
- “真的听了”的判据沿用生产：必须看到对这个片段文件完成的 `read_file` 步骤；模型说“听不到”或没有任何说法，同样视为没听到。
- 错误类型：

| 情况 | 抛出 | 路由器行为 |
|---|---|---|
| stderr / 结果含 quota、429、RESOURCE_EXHAUSTED | `QuotaExceeded` | 直接降级 |
| login / oauth / 401 / 403 | `PermanentError` | 直接降级（登录过期，重试无用） |
| 超时（子进程被杀掉） | `AdapterTimeout` | 重试后降级 |
| 没有 read_file、听不到、空回答 | `InvalidResponse` | 重试一次后降级 |
| agy 非零退出且无输出 | `Unavailable` | 重试后降级 |
| 找不到 agy | `NotConfigured` | 跳过，不计熔断 |
| 无文件也无 song_id、网易云无版权/VIP | `UnsupportedInput` | 跳过，不计熔断 |

## 3. 给 bot 的入口（兼容旧工具）

```bash
python -m music_cognition.native_analysis --song-id 186016 --start 30 --duration 120
python -m music_cognition.native_analysis --file /tmp/x/audio.mp3 --duration 120 [--features f.json | --whale notes.json]
```

最后一行输出一个 JSON，与旧 `rei_music_listen.py describe` 相同的键：成功时 `listening_notes`（每行 `[m:ss–m:ss] 类别：说法（听到：证据）`，开头标明“模型推断，非客观测量”；被客观特征否定的标“可能是幻觉”，低置信度标“不确定”；审美类说法不放进来），失败时 `error = "listen_failed"` 加上每次尝试的 `attempts`（适配器、错误类型），不再是一个看不出原因的字符串。如果最后只有不听音频的 `features_only` 给出了结果，也按没听成处理，避免把特征推算当成“听到了”。

默认总时限 280 秒（`MCE_LISTEN_BUDGET`），低于 bot 的 300 秒工具超时。

## 4. 接入现有 bot（建议步骤，未部署）

本次约束是**不改生产服务器**，以下由用户确认后再做：

1. 把 `music_cognition/` 放到 VPS 上 bot 能 import 的位置（或 `pip install -e`）。
2. `music.listen` / `music__listen`：子进程从 `rei_music_listen.run_args('describe', …)` 换成 `python -m music_cognition.native_analysis --song-id N --start S --duration D`；外层等待从 420 秒改为 290 秒；工具描述里 `duration_seconds` 上限改为 120。
3. 用户直接发来的音频（第 0 节结论 1）：在 `rei_media._prepare_voice_or_audio` 中，对 `kind == "audio"`（以及 `audio/*` 文档）在转写之外再调用 `--file <私有临时文件> --duration 120`，把 `listening_notes` 作为“模型推断的听感”放进 `<telegram_attachment>`，并改掉“you cannot hear”的提示。语音消息（`voice`）仍只做转写。
4. 观察输出里的 `attempts`，就能分清登录过期、配额、超时还是没听到。

## 5. 测试

```bash
python -m pytest tests/test_native_analysis.py -q    # 17 passed：无网络、无付费 API
```

用假的 `agy` 脚本模拟 stream-json：成功、没 read_file、听不到、配额、登录过期、超时；真实 ffmpeg 切片；网易云取片（含试听限制）；经模块 9 路由器的正常与降级路径；bot 入口（假 bot 目录）；whale-listen 转换。
