# 音频获取管线 `music_cognition.acquisition`

负责 Ombre Musical Cognition Engine 的第 1 层：把任何来源的音频变成**已缓存、已规范化、已分段**的 `AudioAsset`，交给特征提取（Librosa / Essentia）、音频理解模型、指纹与记忆等下游模块。

只依赖 Python 标准库和 `ffmpeg` / `ffprobe` 二进制，不引入 numpy/librosa，可以和 Telegram Bot 一起跑在 1 核 2 GB 的 VPS 上。重计算放在下游 worker。

## 流程

```
source.fetch ─► sha256(content_id) ─► 去重 ─► ffprobe ─► ffmpeg 规范化 ─► 分段 ─► manifest 提交
   (重试)          (journal: fetched)              (journal: normalized)   (segmented)    (done)
```

| 阶段 | 产物 | 说明 |
| --- | --- | --- |
| 获取 | `staging/<job>/original.*` | 本地文件 / HTTP / Telegram / 网易云窗口；有大小上限，URL 与 token 不进日志 |
| 去重 | `content_id` | 原始字节的 SHA-256。同一录音从不同来源进入只存一份 |
| 规范化 | `normalized.wav` | 单声道 PCM 16-bit，默认 22.05 kHz；超过 `max_duration_seconds` 截断并标记 `truncated` |
| 分段 | `segments` | 默认 30 s 窗口、2 s 重叠，过短尾段并入前段；`export_segments=True` 时另存 mp3 供模型上传 |
| 提交 | `manifest.json` | 最后写入，作为完成标记 |

`AudioAsset` 里的内容全部是**实测事实**（`evidence_kind="measured"`）：字节、哈希、ffprobe 结果、时间区间。不含模型推断或审美评价，下游写入 Ombre Brain 时对应 `producer.kind=extractor → detected`。

## 用法

```python
from music_cognition.acquisition import AudioPipeline, AcquisitionConfig, LocalFileSource, TelegramFileSource

pipe = AudioPipeline(AcquisitionConfig.from_env())
pipe.resume_pending()                      # 启动时：续跑上次崩溃留下的任务

asset = pipe.acquire(LocalFileSource("song.flac"), progress=lambda stage, frac: ...)
asset.normalized_path    # 给 librosa / essentia
asset.segments           # [(start, end, path?)]，给有单次时长限制的音频模型
asset.identifiers()      # {"sha256": ..., "netease": ..., "isrc": ...}，对应 track.identifiers

# asyncio（Telegram Bot）里：
asset = await pipe.acquire_async(TelegramFileSource(file_id, file_unique_id, file_name=...))
```

命令行：

```bash
python -m music_cognition.acquisition acquire song.mp3 --export-segments
python -m music_cognition.acquisition netease 186016 --seconds 120
python -m music_cognition.acquisition resume
python -m music_cognition.acquisition gc
```

输出一个 JSON；退出码 0 成功，2 永久失败，3 可重试失败。

## 来源

| 类 | `key`（缓存键） | 备注 |
| --- | --- | --- |
| `LocalFileSource(path)` | 路径 + 大小 + mtime | |
| `HttpSource(url)` | URL | 存储时去掉 query string |
| `TelegramFileSource(file_id, file_unique_id)` | `file_unique_id` | token 读 `TELEGRAM_BOT_TOKEN`，不写入 journal；Bot API 上限 20 MB |
| `NeteaseSource(song_id, resolver, start, seconds)` | song_id + 窗口 | 只下载需要的窗口（ffmpeg 在流上 seek） |

新来源只要实现 `AudioSource` 协议（`key`、`fetch`、`describe`）即可，管线其余部分不用改。

### 网易云：默认试听两分钟

`plan_listen_window` 默认取 **120 秒**（可 10–180 秒），足够覆盖主歌和副歌：

- 起点太靠后时整体往前滑，保证拿到完整窗口，而不是被歌曲结尾截短；
- 歌曲本身不足窗口长度时取整首，`limited_by="song_end"`；
- 网易云只给试听片段（VIP 歌曲 + 未登录/非 VIP 账号）时 `trial_only=True`，`limited_by="netease_free_trial"`。这种情况只能靠登录 VIP 账号解决，代码层面拿不到更长音频。

`netease_bridge.SubprocessNeteaseResolver` 在独立子进程、最小环境变量下加载已有的 NetEase MCP 客户端，cookie 不进入主进程。需要 `NETEASE_MCP_SERVER_DIR`、`NETEASE_MCP_TOKEN`，可选 `NETEASE_LISTEN_MUSIC_U`。

注意：网易云窗口的 `content_id` 是**这段窗口**字节的哈希，不是整首歌的；长期记忆请以 `identifiers()["netease"]` 关联同一首歌。

## 异常恢复

- **错误分级**：`TransientError`（网络、超时、HTTP 5xx/429、ffmpeg 偶发失败）指数退避+抖动重试，默认 4 次；`PermanentError`（404、版权不可用、非音频、超限）立即失败。错误信息只含代码和简短描述，不含 URL/token。
- **任务日志** `jobs/<job_id>.json`：记录每个任务已完成的阶段。进程被 OOM/重启杀掉后，`resume_pending()` 从最后完成的阶段继续：已下载的不再下载，已规范化且校验通过的 WAV 不再重算。
- **原子写入**：所有产物先写临时文件再 `os.replace`；`manifest.json` 最后写，没有 manifest 的对象视为未完成，由 `gc()` 清理。
- **缓存损坏**：manifest 指向的文件缺失时视为未命中并重建。
- **并发**：同一 `content_id` 用文件锁串行；进程内同一时刻只跑一个 ffmpeg（`OMBRE_AUDIO_FFMPEG_PARALLEL`，默认 1）。

## 缓存

```
<cache_dir>/objects/<id[:2]>/<id>/{original.*, normalized.wav, segments/, manifest.json}
<cache_dir>/keys/<sha256(source key)>.json   # 来源 → content_id
<cache_dir>/staging/                         # 进行中的下载，可随时清空
<cache_dir>/jobs/                            # 恢复日志
```

超出 `cache_max_bytes`（默认 2 GB）按最近使用时间淘汰。**分析结果、审美评价、记忆不存在这里**，它们以 `content_id` / `identifiers` 为键存在各自模块里，所以音频缓存可以随时清空，更换音频理解模型也不需要重建审美和记忆数据库。

## 配置（环境变量 `OMBRE_AUDIO_*`）

| 变量 | 默认 | |
| --- | --- | --- |
| `OMBRE_AUDIO_CACHE_DIR` | `./data/audio_cache` | |
| `OMBRE_AUDIO_CACHE_MAX_BYTES` | 2147483648 | |
| `OMBRE_AUDIO_MAX_SOURCE_BYTES` | 209715200 | |
| `OMBRE_AUDIO_MAX_DURATION_SECONDS` | 1200 | 更长的截断 |
| `OMBRE_AUDIO_SAMPLE_RATE` | 22050 | |
| `OMBRE_AUDIO_SEGMENT_SECONDS` / `_SEGMENT_OVERLAP_SECONDS` / `_MIN_SEGMENT_SECONDS` | 30 / 2 / 5 | |
| `OMBRE_AUDIO_EXPORT_SEGMENTS` | false | |
| `OMBRE_AUDIO_SEGMENT_FORMAT` / `_SEGMENT_BITRATE` | mp3 / 128k | |
| `OMBRE_AUDIO_MAX_ATTEMPTS` | 4 | |
| `OMBRE_AUDIO_DOWNLOAD_TIMEOUT_SECONDS` / `_FFMPEG_TIMEOUT_SECONDS` | 120 / 300 | |
| `OMBRE_AUDIO_FFMPEG_THREADS` | 1 | |
| `OMBRE_AUDIO_FFMPEG_PARALLEL` | 1 | 进程内并行 ffmpeg 数 |

内存：Python 侧只做流式拷贝和哈希（1 MB 块），音频解码全在 ffmpeg 子进程里，单任务常驻内存约 30–60 MB。

## 测试

```bash
pytest tests/music_acquisition -q   # 需要 ffmpeg；没有时相关用例自动跳过
```

覆盖：分段规划、两分钟试听窗口与试听版限制、重试分级、端到端规范化与分段、按来源与按内容去重、截断、非音频与超限、崩溃后续跑（不重复规范化）、LRU 与未完成对象清理、缓存损坏重建、HTTP 503 重试与 404、URL 中的签名不落盘。
