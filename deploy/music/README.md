# Ombre Music：低内存 VPS 部署与计算分离方案

本目录是 Ombre Musical Cognition Engine 的部署层。核心原则：**VPS 只跑轻量服务，所有音频解码、特征提取、模型推理都放在独立的计算 worker 上**。worker 主动去 VPS 拉任务，所以它可以是家里的电脑、临时开的云主机，或者第二台机器，不需要公网 IP，也不需要在 VPS 上开新端口。

> 本方案没有改动任何生产服务器。下面的步骤由你自己决定何时、在哪台机器上执行。

## 1. 架构

```
                    ┌──────────────────────── 低内存 VPS（1 GB 级） ────────────────────────┐
 Telegram 用户 ───▶ │ telegram-bot (≤96 MB) ──POST /v1/jobs──▶ music-gateway (≤128 MB)      │
                    │                                           │ SQLite 队列 + 音频暂存区   │
 Claude / MCP ────▶ │ ombre-brain (现有服务) ◀── POST /api/music/ingest ──┐                 │
                    └───────────────────────────────────────────│────────│─────────────────┘
                                                  HTTPS（出站）│        │
                    ┌───────────────── 计算 worker（家用电脑 / 临时云主机）─────────────────┐
                    │ music-worker：claim → 下载音频 → 子进程运行 handler → 回传结果      │
                    │ librosa / essentia / whale-listen(basic-pitch ONNX) / 原生音频模型   │
                    └──────────────────────────────────────────────────────────────────────┘
```

| 组件 | 位置 | 代码 | 依赖 |
|---|---|---|---|
| `music-gateway` | VPS | `music_cognition/runtime/gateway_app.py` | starlette、uvicorn、httpx（仅此三个） |
| 任务队列 | VPS（网关内） | `music_cognition/runtime/queue_store.py` | 标准库 sqlite3 |
| `music-worker` | 算力机 | `music_cognition/runtime/worker.py` | httpx + 分析模块各自的依赖 |
| 内存护栏 | 两边 | `music_cognition/runtime/resources.py` | 标准库 |

**为什么不用 Redis/Celery？** 1 GB VPS 上 Redis 常驻 10–30 MB，Celery worker 光 import 就 60 MB 以上，而这里的量是每天几十首歌。SQLite(WAL) 零常驻、重启不丢任务。将来真要横向扩展，只需替换 `queue_store.py`。

**为什么是 worker 拉取，而不是 VPS 推送？** 家用电脑在 NAT 后面，VPS 连不进去；拉取模式下 worker 只发出站请求，断网、关机、休眠都没关系：租约到期后任务自动回队，下次开机继续处理。

## 2. 实测数据（2026-12-18，本仓库镜像）

| 项目 | 数值 |
|---|---|
| 网关镜像体积 | 187 MB |
| 网关空闲 + 处理一次上传后内存 | **22 MB**（限额 128 MB） |
| worker 镜像体积（不含 ffmpeg/essentia/ONNX） | 851 MB |
| worker 主进程空闲内存 | 32 MB |
| librosa 分析一首 3 分钟音频（beat + chroma_cqt + mfcc）峰值内存 | **≈530 MB**，耗时 7.4 秒（2 核） |

最后一行说明了必须分离的原因：同样的分析放在 1 GB VPS 上，加上 Ombre Brain 和系统本身，几乎一定会触发 OOM，连带把记忆服务一起杀掉。

## 3. 1 GB VPS 内存预算

| 进程 | 限额 | 典型占用 |
|---|---|---|
| 系统 + Docker 守护进程 | — | 150–250 MB |
| ombre-brain（现有记忆服务） | 建议 `mem_limit: 256m` | 80–150 MB |
| music-gateway | `mem_limit: 128m` | 20–40 MB |
| telegram-bot | `mem_limit: 96m` | 40–70 MB |
| cloudflared（如使用） | 建议 `mem_limit: 64m` | 20–35 MB |
| **合计** | | **约 310–545 MB**，留出 ≥400 MB 余量 |

再加 1 GB swap 作为保险（只防突刺，不用来跑重活）：

```bash
sudo fallocate -l 1G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo sysctl vm.swappiness=10   # 尽量不用 swap
```

网关已经做好的省内存措施：单进程 uvicorn、`MALLOC_ARENA_MAX=2`、上传按 64 KB 流式落盘并同时计算 sha256（内存恒定，与文件大小无关）、同一时间只写一个上传、SQLite 页缓存 2 MB、只读根文件系统、日志 5 MB×2 轮转、`MUSIC_GATEWAY_MEMORY_SOFT_LIMIT_MB` 超限时对新上传返回 503，而不是被 OOM kill。网关启动时会检查自身进程，若发现加载了 librosa/essentia/torch/onnxruntime/basic_pitch 等重依赖，会直接拒绝启动。

## 4. 在 VPS 上部署网关

在你决定上线的机器上，于仓库根目录执行：

```bash
cp deploy/music/.env.example deploy/music/.env
# 生成两个不同的令牌，分别填入 MUSIC_API_TOKEN 与 MUSIC_WORKER_TOKEN
openssl rand -hex 32; openssl rand -hex 32
docker compose -f deploy/music/docker-compose.vps.yml --env-file deploy/music/.env up -d --build
curl -s http://127.0.0.1:8100/healthz
```

网关只绑定 `127.0.0.1:8100`。worker 要从外部访问时，在现有的 Cloudflare Tunnel 配置里加一条 ingress（例如 `music.example.com → http://localhost:8100`），不要直接对公网开放端口。

给现有 ombre-brain 加内存上限（可选，推荐）：在仓库根目录新建 `docker-compose.override.yml`：

```yaml
services:
  ombre-brain:
    mem_limit: 256m
    memswap_limit: 384m
  tunnel:
    mem_limit: 64m
```

## 5. 部署计算 worker

### 方式 A：Docker（Linux / Windows Docker Desktop / macOS）

```bash
# .env 里设置 MUSIC_GATEWAY_URL=https://music.example.com，以及与网关一致的 MUSIC_WORKER_TOKEN
docker compose -f deploy/music/docker-compose.worker.yml --env-file deploy/music/.env up -d --build
# 需要 Essentia 或 whale-listen/basic-pitch(ONNX) 时：
INSTALL_ESSENTIA=1 INSTALL_ONNX=1 docker compose -f deploy/music/docker-compose.worker.yml --env-file deploy/music/.env up -d --build
```

模型权重（如 basic-pitch ONNX，约 200 MB）放在宿主机的 `deploy/music/models/`，以只读方式挂到 `/models`，不打进镜像。

### 方式 B：Windows 直接用 Python（不装 Docker）

```powershell
py -3.12 -m venv .venv-worker
.venv-worker\Scripts\pip install -r deploy\music\requirements-worker.txt
$env:MUSIC_GATEWAY_URL="https://music.example.com"
$env:MUSIC_WORKER_TOKEN="<与网关一致>"
$env:MUSIC_WORKER_HANDLER="music_cognition.runtime.handlers:probe"
.venv-worker\Scripts\python -m music_cognition.runtime.worker
```

worker 子进程使用 `spawn` 启动，Windows 和 Linux 的行为一致。

### worker 的资源保护

- 每个任务在**独立子进程**中运行，跑完就退出，librosa/模型占用的内存会完整归还系统（`MUSIC_WORKER_ISOLATE=true`）。
- 子进程被 OOM kill 时，任务被标记为可重试失败，错误信息会注明可能是内存不足；超过 `MUSIC_MAX_ATTEMPTS` 次后才判定为最终失败。
- `MUSIC_JOB_TIMEOUT_S`：硬超时，到时直接杀掉子进程。
- `MUSIC_MIN_FREE_MEMORY_MB`：可用内存低于该值时暂停领取新任务（比如你正在用电脑打游戏时）。
- BLAS/OpenMP 线程数默认限制为 2，避免一个任务吃满所有 CPU 核。
- 收到 SIGTERM 时，worker 会把正在跑的任务标记为可重试，然后退出（`stop_grace_period: 30s`）。

## 6. 其它模块如何接入

### 6.1 分析模块：提供 handler

```python
def handle(job: dict, input_path: str | None, report) -> dict:
    report(0.3, "beat tracking")          # 进度会随心跳回传，可直接显示在 Telegram 上
    return {
        "detected": {...},   # 实际测量结果（librosa/essentia/指纹），可复现
        "inferred": {...},   # 模型推断，附置信度和时间戳证据
        "opinion":  {...},   # 主观审美评价
    }
```

- 抛出 `music_cognition.runtime.handlers.PermanentJobError` 表示重试也没有意义（文件损坏、格式不支持）；其它异常一律按可重试处理。
- 用 `MUSIC_WORKER_HANDLER=music_cognition.<模块>:<函数>` 选择 handler；用 `MUSIC_WORKER_KINDS` 限定 worker 接哪些类型的任务（例如 GPU 机器只接 `native_analysis`）。
- 更换音频理解模型时，只需改 handler 或 `/models` 里的权重。网关、队列以及 Ombre Brain 里的审美/记忆数据库都不用动。

建议的 `kind` 命名：`acquire`、`features`、`native_analysis`、`fingerprint`、`compare_versions`、`aesthetic`。

### 6.2 Telegram bot：只做客户端

```bash
# 提交音频（原始字节，流式上传；同一音频 + 同一 kind 会自动去重）
curl -X POST "$GW/v1/jobs?kind=features&filename=song.mp3" \
  -H "Authorization: Bearer $MUSIC_API_TOKEN" \
  -H "Content-Type: application/octet-stream" \
  -H 'X-Job-Payload: {"chat_id": 123, "message_id": 456}' \
  --data-binary @song.mp3
# 无音频的任务（例如两个已有版本的比较）
curl -X POST "$GW/v1/jobs" -H "Authorization: Bearer $MUSIC_API_TOKEN" \
  -H "Content-Type: application/json" -d '{"kind":"compare_versions","payload":{"a":"…","b":"…"}}'
# 轮询进度：status / progress / progress_note / result / error
curl "$GW/v1/jobs/<id>" -H "Authorization: Bearer $MUSIC_API_TOKEN"
```

bot 在 VPS 上不应 import 任何音频库。Telegram Bot API 的文件下载上限是 20 MB，因此 `MUSIC_MAX_UPLOAD_MB=25` 已足够。

### 6.3 Ombre Brain：写入记忆

worker（或分析 handler）通过 `POST /api/music/ingest` 把结果推送给 Ombre Brain，鉴权使用环境变量 `OMBRE_MUSIC_TOKEN`，接口定义见 `docs/music/BRAIN_MCP.md`。注意：Ombre Brain 的 `requirements.txt` 必须锁定 `mcp<2`，mcp 2.x 会导致 `server.py` 崩溃。

## 7. 完整 API

| 方法 | 路径 | 令牌 | 说明 |
|---|---|---|---|
| GET | `/healthz` | 无 | 存活检查，仅返回排队数和运行数 |
| POST | `/v1/jobs` | API | 提交任务：JSON 请求体，或原始音频字节（参数 `kind`、`filename`、`priority`、`dedupe_key`、`dedupe=0`） |
| GET | `/v1/jobs?status=&limit=` | API | 列出任务 |
| GET | `/v1/jobs/{id}` | API | 查询任务状态 |
| POST | `/v1/jobs/{id}/cancel` | API | 取消任务；worker 在下次心跳时收到 409 并停止计算 |
| GET | `/v1/stats` | API | 队列统计、内存快照、暂存区占用 |
| POST | `/v1/worker/claim` | Worker | 领取任务 `{worker_id, kinds}`，没有任务时返回 204 |
| GET | `/v1/worker/jobs/{id}/input` | Worker | 下载音频（需带 `X-Worker-Id` 头，且必须是持有租约的 worker） |
| POST | `/v1/worker/jobs/{id}/heartbeat` | Worker | 续租并上报进度 |
| POST | `/v1/worker/jobs/{id}/complete` | Worker | 提交结果（上限 `MUSIC_MAX_RESULT_KB`） |
| POST | `/v1/worker/jobs/{id}/fail` | Worker | 上报失败 `{error, retryable}` |

状态码约定：401 令牌错误，404 任务不存在，409 租约已丢失（任务被取消，或已被别的 worker 接手），413 超出大小限制，503 网关内存吃紧，507 暂存区已满。

## 8. 安全

- 两个令牌互相独立：worker 令牌泄露后不能提交任务或读取结果，API 令牌泄露后不能冒充 worker。
- 网关容器：非 root 用户（uid 10001）、只读根文件系统、`cap_drop: ALL`、`no-new-privileges`，端口只绑定本机回环地址。
- 返回给客户端的数据不包含服务器内部路径；上传的文件名会被清洗；暂存文件按 sha256 命名。
- `.env` 已被 `.gitignore` 和 `.dockerignore` 排除，不会进入仓库，也不会进入镜像。

## 9. 运维

- **数据位置**：命名卷 `music-data`，包含 `queue.sqlite3` 和 `spool/`。备份方法：`docker run --rm -v music_music-data:/d -v $PWD:/b alpine tar czf /b/music-data.tgz -C /d .`
- **自动清理**：每 30 秒执行一次，内容包括回收过期租约、删除超过 `MUSIC_JOB_TTL_HOURS` 的已结束任务、删除 1 小时以上无人引用的暂存文件。任务成功后，对应音频会立即删除（除非设置 `MUSIC_KEEP_INPUTS_AFTER_SUCCESS=true`）。
- **监控**：`curl -H "Authorization: Bearer $MUSIC_API_TOKEN" http://127.0.0.1:8100/v1/stats`；`docker stats --no-stream`。
- **代理网络下构建镜像**：`docker build --secret id=pip_ca,src=/path/ca.crt ...`，CA 证书不会写入镜像层。

## 10. 冒烟测试

```bash
# 网关和 worker 都启动后：
python deploy/music/smoke_test.py --url http://127.0.0.1:8100 --token "$MUSIC_API_TOKEN"
```

脚本会生成一段 3 秒的正弦波 WAV，上传后轮询，直到 worker 返回结果。单元测试：`pytest tests/music_runtime`（只需要 `requirements-gateway.txt` 中的依赖）。

## 11. 故障排查

| 现象 | 原因 / 处理 |
|---|---|
| 网关启动报 `Permission denied: /data/music/spool` | 把数据目录改成了宿主机目录挂载，但属主不是 uid 10001。请使用默认的命名卷，或执行 `chown -R 10001 <目录>` |
| 网关启动报「加载了计算密集依赖」 | 有人在网关代码路径里 import 了 librosa 等库。把这部分逻辑移到 worker handler 中 |
| 任务一直 `queued` | worker 没在运行、`MUSIC_GATEWAY_URL` 写错、令牌不一致，或 `MUSIC_WORKER_KINDS` 不包含该 kind。查看 `docker logs` 中的 `claim failed` |
| 任务反复重试，错误为「exited without result … OOM」 | worker 内存不够。调大 `WORKER_MEM_LIMIT`，或让分析模块分段处理长音频 |
| 提交返回 507 | 暂存区已满：worker 长时间离线，积压过多。启动 worker 即可，或调大 `MUSIC_SPOOL_MAX_MB` |
| worker 构建时 apt 失败 | 网络无法访问 Debian 源。可以先用 `INSTALL_FFMPEG=0` 构建（此时只能处理 wav/flac/mp3） |
