# 模型适配层、自动降级与幻觉检测（`music_cognition.models`）

Ombre Musical Cognition Engine 第 9 项。负责调用音频理解模型，并用客观特征检查模型的说法，
最后给出带置信度、带出处的结果。

依赖只有标准库和 `httpx`（`requirements.txt` 里已经有了）。不依赖 librosa/numpy，可以直接跑在低内存 VPS 上。

## 1. 三类说法严格分开

| kind | 来源 | 本层怎么处理 |
|---|---|---|
| `detected` | Librosa / Essentia 等算法（特征线程） | 作为**参照**使用，本身不判真假 |
| `inferred` | 音频理解模型的听觉判断 | **交叉验证** → `verdict` + `confidence` 0..1 |
| `aesthetic` | 主观评价（模型或审美系统） | **不判真假**，只算 `grounding`：是否锚定在真实存在的声音上 |

`VerifiedAnalysis.to_dict()` 按 `detected / inferred / aesthetic` 分三栏输出。
`VerifiedAnalysis.trusted(0.6)` 只返回可以写进长期记忆的推断，被否定的和审美评价都不在里面。

## 2. 可替换的模型

```
AudioModelAdapter (adapters/base.py)
├── GeminiAudioAdapter        原生音频，REST，内联/Files API 自动切换（免费层）
├── OpenAICompatAudioAdapter  input_audio：gpt-4o-audio / Qwen-Omni / 本地 vLLM（默认标为付费）
├── FeaturesOnlyAdapter       最后一级：零网络，只把客观特征翻译成 detected 说法
└── MockAudioAdapter          测试用
```

所有适配器都通过 `parsing.parse_model_output` 把输出归一成同一个 `Claim` 结构，下游的审美库和记忆库
只认 `schema.py`。所以以后换模型时，新增一个适配器、改一下 `MUSIC_MODEL_CHAIN` 就行，数据库不用重建。

### Provider 注册接口（外部模块接入，例如第 3 项的 agy / Gemini 听歌）

```python
from music_cognition.models import (
    AudioModelAdapter, Capabilities, CostTier, ModelAnalysis, AnalysisRequest,
    register_adapter, parse_model_output, SYSTEM_PROMPT, build_user_prompt,
    RateLimited, AdapterTimeout, Unavailable, QuotaExceeded, PermanentError,
    UnsupportedInput, InvalidResponse, ContentBlocked, NotConfigured,
)

class AgyProvider(AudioModelAdapter):
    name = "agy"
    model = "antigravity-cli"
    reliability_prior = 0.7          # 置信度融合用的先验，可按离线评测调整

    @property
    def capabilities(self):
        return Capabilities(max_duration_s=120, cost_tier=CostTier.FREE)

    def is_configured(self):         # False → 路由器跳过（不计失败）
        return shutil.which("agy") is not None

    async def analyze(self, req: AnalysisRequest) -> ModelAnalysis:
        song_id = req.source_ids.get("netease_id")   # 非文件来源；文件来源用 req.audio_path
        ...                                           # 调用模型，失败时抛下面表里的错误
        summary, claims, warnings = parse_model_output(raw_text)
        return ModelAnalysis(self.name, self.model, claims, summary, raw_text, warnings=warnings)

register_adapter("agy", AgyProvider)  # 在模块 import 时注册
```

启用方式：`MUSIC_ADAPTER_MODULES=music_cognition.native_analysis.provider`，
`MUSIC_MODEL_CHAIN=agy,gemini,features_only`。`build_router()` 会先 import 这些模块，再按链构建。

provider 只需遵守下面四条约定：

| 约定 | 说明 |
|---|---|
| 输入 | `AnalysisRequest`：`audio_path` 或 `source_ids`；`segment_start_s/end_s` 表示只分析片段（路由器按片段长度检查 `max_duration_s`）；`duration_s` 用于提示词 |
| 输出 | `ModelAnalysis`，`claims` 为 `Claim` 列表。可以直接用 `parse_model_output`，也可以自己构造；时间戳统一用**秒**，片段内的相对时间需要先加上 `segment_start_s` |
| 错误 | 只抛 `errors.py` 里的类型。可重试的：`RateLimited`、`AdapterTimeout`、`Unavailable`、`InvalidResponse`；直接降级的：`QuotaExceeded`、`PermanentError`、`ContentBlocked`；跳过且不计入熔断的：`UnsupportedInput`、`NotConfigured`。其它异常也会被隔离，但会计入熔断 |
| 费用 | 会产生费用的 provider 必须声明 `CostTier.PAID`，未设置 `MUSIC_ALLOW_PAID=1` 时不会被调用 |

`register_adapter(name, factory, replace=False)` 中，factory 是无参可调用对象，构建路由器时才会调用。
链里的名字会覆盖实例的 `name`，熔断、预算和日志都按这个名字计。
另有 `unregister_adapter` 和 `registered_adapters()`。

## 3. 自动降级（`router.py`）

降级链按顺序尝试，默认 `gemini → openai_compat → features_only`：

| 情况 | 处理 |
|---|---|
| 未配置 key、付费但未允许、熔断打开、当日预算耗尽、音频超长或过大、缺少特征 | **跳过**，记一条 `Skipped` 尝试 |
| 429 限流、超时、5xx、返回非 JSON | 同一适配器做**指数退避重试**，优先遵守 `Retry-After` |
| 额度耗尽、401/403/404（模型下线）、格式不支持、被安全策略拦截 | **立即降级**到下一个 |
| 适配器自身抛出未预期的异常 | 隔离，记为 `UnexpectedError` 后降级 |
| 连续失败 N 次 | 熔断打开；冷却结束后放一次请求试探（half-open） |
| 结果的**幻觉率 > 阈值**（默认 50%，至少有 2 条可校验说法） | **质量降级**：保留这次结果作候选，换下一个适配器 |
| 全部失败 | 有候选时返回幻觉率最低的那个并附警告，没有候选时抛 `AllAdaptersFailed` |

可选的 `cross_check`：再调用一个原生音频模型作参照，计算跨模型一致性 `agreement`。

**费用保护**：`allow_paid` 默认为 False，`cost_tier=paid` 的适配器永远不会被调用。
如果 Gemini key 绑定了计费项目，请设置 `MUSIC_GEMINI_TIER=paid`，这样它也会被拦下。
`MUSIC_DAILY_BUDGET` 可以给每个适配器设置每日调用上限，计数可以持久化到 JSON 文件。

## 4. 幻觉检测（`hallucination.py`）

| 属性 | 用哪个客观特征 | 容忍的已知歧义（判 PARTIAL） |
|---|---|---|
| 时间戳 | `duration_s` | 超出时长 2 s 以上直接判 **contradicted**，审美评价同样适用 |
| `tempo` | `tempo_bpm`（按 `tempo_confidence` 加权） | 半速/倍速、2:3 |
| `key` / `mode` | `key` + `mode` | 关系大小调、同主音大小调、五度 |
| `duration` | `duration_s` | ±max(3 s, 5%) |
| `time_signature` | `time_signature` | 3/4↔6/8、2/4↔4/4 |
| `vocals` | `vocal_probability` | 概率在 0.35–0.65 之间时判 unverifiable |
| `instrument` | `instrument_probs` | 概率 ≤0.05 判矛盾，词表里没有的乐器判 unverifiable |
| `event`（drop / climax / silence / build / fade） | RMS 能量曲线百分位 + 跳变 | 时间戳 ±3 s 窗口 |
| `dynamics`（crescendo / decrescendo / steady） | 区间内能量的归一化变化 | |
| `section` | 段落边界 | 4 s 内判 supported，4–8 s 判 partial |

模型没有填 `attribute` 时，会从文本里识别 “xx BPM”“A 小调” 这类说法。
**缺少对应特征时一律判 `unverifiable`，不会因此惩罚模型。**

另外，提示词故意**不**把特征数值发给模型，否则模型会照抄，交叉验证就失去了意义。

## 5. 置信度（`confidence.py`）

在对数几率空间里融合以下几项：

```
logit(conf) = logit(适配器先验)
            + 0.6 × logit(向 0.5 收缩一半后的模型自报置信度)
            + 校验分值 × 校验强度        (supported +2.0 / partial +0.3 / contradicted −3.5)
            + 3.0 × (跨模型一致性 − 0.5)
            − 0.5（事件/段落类说法缺少时间戳时）
```

被客观特征否定的说法，即使模型自报 100%，置信度也低于 0.3。
未经验证的说法，即使模型自报 99%，置信度也低于 0.85。
整体置信度 = 事实类说法置信度的均值 × (1 − 0.7 × 幻觉率)。

## 6. 对接其它模块

- **音频获取（1）**：`AnalysisRequest.from_asset(audio_asset, features=...)`。用鸭子类型读取 `path / local_path / analysis_path`、`duration_s` 等属性。
- **客观特征（2）**：`ObjectiveFeatures.from_dict(features_json)`。接受 `ombre.music.features/v1` 的 `{"schema", "features": {...}}` 包装，以及常见别名（`bpm`、`energy`，嵌套的 `key: {key, scale, strength}`）。
- **Ombre Brain（8）**：`brain_export.to_ingest_payloads(result, track)` 生成 `AnalysisIngest v1.0` 载荷：
  - `producer.kind="model"` 的载荷只含 inferred 说法，`verification` 取值 consistent / contradicted / unverifiable；
  - `producer.kind="aesthetic"` 的载荷只含审美说法，`stance="unknown"`，grounding 写进 `evidence.note`；
  - 已用 brain_mcp 分支的 pydantic schema 实际校验通过（`test_brain_export.py`，brain_mcp 不在时自动跳过）。
- **原生音频分析（3，PR #7）**：`native_bridge.verify_native_result(result.to_dict(), features)` 把第 3 项的 evidence
  转成本层的 Claim，用完整特征再做一轮深度校验。上游已拒绝的条目会跳过；被证实时取较高的置信度，否则取较保守的那个。
  两边只通过 JSON 形状对接，互不 import。
- **Telegram（7）**：用 `result.to_dict()` 展示三栏；`degraded=True` 或 `provider="features_only"` 时，应提示用户“模型不可用，只有客观检测结果”。

## 7. 配置（环境变量）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MUSIC_MODEL_CHAIN` | `gemini,openai_compat,features_only` | 降级链 |
| `MUSIC_ALLOW_PAID` | `0` | 设为 1 才允许付费适配器 |
| `GEMINI_API_KEY` | — | 缺失时自动跳过 gemini |
| `MUSIC_GEMINI_MODEL` | `gemini-2.5-flash` | |
| `MUSIC_GEMINI_TIER` | `free` | key 绑定计费项目时设为 `paid` |
| `MUSIC_OAI_BASE_URL` / `MUSIC_OAI_API_KEY` / `MUSIC_OAI_MODEL` / `MUSIC_OAI_TIER` | — / — / — / `paid` | |
| `MUSIC_DAILY_BUDGET` | — | 如 `gemini=200` |
| `MUSIC_BUDGET_STATE` | — | 预算计数文件路径 |
| `MUSIC_MAX_HALLUCINATION` | `0.5` | 触发质量降级的幻觉率 |
| `MUSIC_CROSS_CHECK` | `0` | 设为 1 时多调用一次模型做一致性校验 |

## 8. 旧 Gemini 音频分析失败的原因

VPS 上的实际排查结论见第 3 项 PR #7（`docs/music/NATIVE_ANALYSIS.md` 第 0 节）：用户直接发来的音频文件只经过语音转写，
从来没有被模型“听”过；另外错误全部压成 `listen_failed`，最长只能听 90 秒。本层的路由器保留了每次尝试的错误类型
（`attempts[].error_type`），失败原因可以追溯。

本 PR 没有登录生产服务器。除此之外，Gemini 音频调用还有下面这些常见坑，新适配器都已处理：

1. 内联音频超过约 20 MB 的请求上限 → 应改走 Files API（新代码超过 18 MB 自动切换）；
2. Files API 上传后文件还在 `PROCESSING` 就发起生成 → 应轮询到 `ACTIVE`；
3. MIME 不对：`.m4a`、网易云 `.ncm`（加密）、无扩展名 → 应先转码成 mp3/wav/flac；
4. 模型名已下线（如 `gemini-1.5-*`）返回 404 → 新代码判为 PermanentError，直接降级，不做无效重试；
5. 返回 ```json 代码块、带解释文字、`MAX_TOKENS` 截断 → `parsing.extract_json` 兜底修复；
6. thinking 模型返回 `thought: true` 的部分混进正文 → 已过滤；
7. 歌词触发 `RECITATION` / `SAFETY` → 判为 ContentBlocked，降级；
8. 上传的文件一直不删除，占满 Files 存储 → 新代码在 finally 里删除。

## 9. 测试

```bash
pip install pytest httpx
python -m pytest tests/music_models -q      # 166 passed，约 0.4 s
```

- 全部离线：`conftest.py` 的 autouse fixture 封掉了 socket，测试期间任何真实网络请求都会直接报错；
- Gemini 和 OpenAI 兼容适配器用 `httpx.MockTransport` 测试请求形状、Files API 流程和错误映射；
- 路由器使用假时钟，覆盖重试、退避、熔断、预算、截止时间、质量降级、交叉校验；
- 也可以用命令行离线试跑：`python -m music_cognition.models --audio a.mp3 --features f.json`（没有 key 时自动走 features_only）。
