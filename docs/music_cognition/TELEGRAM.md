# 模块 7：Telegram 音频接收、任务队列、进度反馈与结果展示

代码：`music_cognition/telegram/`　测试：`tests/music_cognition_telegram/`（42 个，无需 API key、无需网络）

## 为什么之前发歌给令"听不了"

Telegram 发来的音频在现有 bot 里只走 `rei_media` → ElevenLabs Scribe **语音转写**，
没有任何一条路通往音乐分析；`music__listen` 只接受网易云 `song_id`。
本模块在媒体处理之前加一个分流：**音乐文件进听歌队列，语音消息照旧走转写**。

## 架构

```
Telegram ──▶ rei_bot（VPS，轻量）
              │ MusicBridge.handle_message()   只写一行 SQLite + 发一条"排队中"卡片
              │ MusicBridge.run_pump()          每 2 秒读一次状态，编辑进度卡片、发结果
              ▼
         music_jobs.db（SQLite，WAL）
              ▲                         ▲
   同机 worker（低并发）       queue_api（HTTP，仅 Bearer token）◀── 远程 worker（家用电脑 / GPU 机）
              │                                                     只做出站 HTTPS，不开端口；
              ▼                                                     音频经 VPS 转发，bot token 不出 VPS
        analyzer 插件（OMCE_ANALYZER=模块:函数）
```

- Bot 进程不下载、不解码音频，只多占几 KB 内存。
- 任务带**租约**（默认 120 秒），worker 每 30 秒续约；worker 崩溃或重启后任务自动重新排队，
  超过 `max_attempts`（默认 3）才判失败。
- 同一文件（Telegram `file_unique_id` + 相同选项）已经分析过时直接复用结果，不再计算；`/listen 重听` 强制重算。
- 用户取消后，worker 在下一次上报进度时收到 `LeaseLost` 并停止。

## 用户怎么用

| 操作 | 效果 |
|---|---|
| 直接发音乐文件（Telegram 的 *audio* 类型） | 自动进队列（`OMCE_TG_AUTO_AUDIO=true`，默认） |
| 发音频文件 / 文档，说明写 `/listen` 或 `#听` | 进队列 |
| 回复一条音频或语音消息 `/listen` | 把那条音频进队列（语音消息只有这样才会被当作音乐） |
| `/listen 1:10-2:30` · `/listen 全曲` · `/listen 重听` | 指定片段 / 完整听 / 忽略缓存（写入 `options` 传给 analyzer） |
| `/music_status` | 最近任务列表 |
| `/music_cancel [编号]` · `/music_retry 编号` | 取消（不写编号取消最新一个）/ 重试失败任务 |

进度卡片示例：

```
🎧 Debussy – Clair de Lune  #12
▓▓▓▓▓░░░░░░░ 45%
▶️ 模型聆听分析
第 2/4 段
/music_cancel 12 可取消
```

结果固定分三段，顺序和标题不可改，模型、工具名标在段标题后：

```
🎼 Debussy – Clair de Lune  #12
实际听了 0:00–2:00 · 全长 5:02
💬 概要（综合推断，非检测）：……
🔬 实际检测  信号处理直接测量，可复现｜librosa
• 速度：66 BPM
🧠 模型推断  音频理解模型的判断，可能出错｜gemini-…
• 乐器：钢琴  （置信度 87%）
   ⏱ 0:12–0:30 主旋律进入
💭 主观审美  令的个人感受，不是事实｜taste v3
• 总体评价：喜欢（0.72）
⚠️ 注意
• 模型提到的弦乐在音频中未检测到
```

"实际听了 X–Y" 来自 `meta.analyzed_range`，可以直接看出这次是不是只听了一分钟（对应"试听至少两分钟"的要求，由模块 1/3 负责实际截取长度）。

## analyzer 接口（给模块 2/3/4/9）

```python
async def analyze(audio_path: Path, job: dict, progress) -> dict | AnalysisResult:
    await progress(40, "features", "第 1/3 段")   # pct, stage, detail；被取消时抛 LeaseLost
    return {
        "summary": "...",
        "detected":  [{"label": "速度", "value": "66 BPM", "source": "librosa"}],
        "inferred":  [{"label": "乐器", "value": "钢琴", "confidence": 0.87,
                       "evidence": [{"start": 12, "end": 30, "note": "主旋律"}], "source": "gemini-…"}],
        "aesthetic": [{"label": "总体评价", "value": "喜欢", "confidence": 0.4}],
        "warnings":  ["……"],
        "meta": {"analyzed_range": [0, 120], "duration": 302, "models": {"listen": "…"}},
    }
```

- `job` 里有 `file_name / mime_type / duration / title / performer / options / caption`。
- 也接受审美模块的格式：`{"layers": {"detected": [...], "inferred": [...]}, "subjective": {...}}`，
  `descriptor`/`t_start`/`t_end` 字段会自动转换。
- 抛 `PermanentError` = 不重试（文件坏、格式不支持）；其它异常按次数重试。
- `stage` 可用值（显示成中文）：`download convert segment features model aesthetic memory render`。
- 未配置时用内置 `ffprobe_analyzer`，只给出时长、编码、采样率等"实际检测"项，用来先跑通全链路。

## 接入现有 rei_bot（需要你在 VPS 上手动改，本 PR 不碰生产）

以本机 `rei-call/bot/rei_bot.py`（12 月 17 日副本）为参照，共三处：

```python
# 1) import 区
from music_cognition.telegram import bridge_from_env
from music_cognition.telegram.render import conversation_note

# 2) main() 里 `async with httpx.AsyncClient() as client:` 之后、各 worker task 创建处
async def _music_result_to_history(job, result):
    save_turn("user", conversation_note(job, result), meta={"service_event": "music_analysis", "job_id": job["id"]})

from music_cognition.telegram.brain_sync import BrainListenReporter, chain
brain = (BrainListenReporter(os.environ["OMBRE_MUSIC_URL"], os.environ["OMBRE_MUSIC_TOKEN"])
         if os.environ.get("OMBRE_MUSIC_URL") else None)
music_bridge = bridge_from_env(lambda method, **p: tg(client, method, **p),
                               allowed_chat_ids={ALLOWED_CHAT_ID},
                               on_result=chain(_music_result_to_history, brain))
music_task = asyncio.create_task(music_bridge.run_pump())

# 3) enqueue_message() 里 `user_message_epoch += 1` 之后、command 解析之前
if await music_bridge.handle_message(msg):
    INBOX.done([msg.get("_inbox_id", -1)])
    return
```

`on_result` 把三段结果（保留标签）以系统记录写进对话历史，令之后可以接着聊这首歌，但不会把它当成新指令。
`BrainListenReporter` 按模块 8 的约定（docs/music/BRAIN_MCP.md §8）把这次聆听 `POST /api/music/listen`：
用户发送时的附言（去掉 `/listen` 和选项）进 `user_reaction`，和令的审美分开存；
曲目标识用 Telegram `file_unique_id`，analyzer 在 `meta` 里给出 `sha256` / `chromaprint` / `netease` 时一并带上。
同步失败只记日志，不影响结果送达。分析结果本身由 analyzer 走 `/api/music/ingest`，不经过 bot。

需要 `music_cognition/` 目录在 bot 的 `PYTHONPATH` 里（复制过去或 `pip install -e` 均可）。

## 运行

```bash
# 同机 worker（直接从 Telegram 下载）
OMCE_QUEUE_DB=/data/music_jobs.db TELEGRAM_BOT_TOKEN=… python -m music_cognition.telegram worker

# 远程 worker：VPS 上起 queue-api（只绑 127.0.0.1，经现有 tunnel / 反代暴露）
OMCE_QUEUE_DB=/data/music_jobs.db OMCE_QUEUE_TOKEN=$(openssl rand -hex 24) TELEGRAM_BOT_TOKEN=… \
  python -m music_cognition.telegram queue-api --port 8765
# 计算机器上
OMCE_QUEUE_URL=https://…/music-queue OMCE_QUEUE_TOKEN=… OMCE_ANALYZER=music_cognition.xxx:analyze \
  python -m music_cognition.telegram worker

# 用另一个测试 bot 试整条链路（绝不要用生产 bot 的 token，两个轮询会互相 409）
OMCE_TEST_BOT_TOKEN=… OMCE_TEST_ALLOWED_CHAT_IDS=你的chat_id python -m music_cognition.telegram test-bot
python -m music_cognition.telegram stats
```

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `OMCE_QUEUE_DB` | `./data/music_jobs.db` | 队列 SQLite 路径（bot、worker、queue-api 共用） |
| `OMCE_LEASE_SECONDS` | `120` | worker 租约长度 |
| `OMCE_TG_AUTO_AUDIO` | `true` | 音乐文件不加命令也自动进队列 |
| `OMCE_TG_ACCEPT_VOICE` | `true` | 允许用 `/listen` 回复语音消息来分析 |
| `OMCE_MAX_ACTIVE_PER_CHAT` | `5` | 每个聊天同时排队/进行中的上限 |
| `OMCE_ANALYZER` | 内置 ffprobe | `模块:函数` |
| `OMCE_JOB_TIMEOUT` | `1800` | 单个任务超时秒数 |
| `OMCE_WORK_DIR` | 系统临时目录 | worker 临时文件目录，任务结束即删除 |
| `OMCE_QUEUE_URL` / `OMCE_QUEUE_TOKEN` | — | 远程 worker 用；token 至少 16 字符 |
| `TELEGRAM_BOT_TOKEN` | — | 同机 worker 和 queue-api 下载音频用 |
| `OMBRE_MUSIC_URL` / `OMBRE_MUSIC_TOKEN` | — | 可选，Ombre Brain 地址与模块 8 的 token，用于写聆听记录 |

## 限制

- Telegram Bot API 只能下载 ≤ 20 MB 的文件，超过的在 bot 端直接提示，不进队列。
- 进度卡片编辑间隔至少 4 秒，避免触发 Telegram 限流。
- 旧任务清理：`JobStore.purge(older_than_days=90)`（只删已送达的完成任务）。
