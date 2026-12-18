# 不同演奏版本的比较分析（`music_cognition.version_compare`）

> Ombre Musical Cognition Engine · 模块 6 · 引擎版本 `version_compare/0.1.0` · 特征版本 `vcfeat/1`

给它同一作品的两个（或多个）录音，它会先把两段音乐**按和声内容逐帧对齐**，再在对齐基础上测量速度、结构、音高、电平/力度、音色和起音密度的差异，并把所有结论严格分成三层：

| 层 | 含义 | 谁产生 | 例子 |
|---|---|---|---|
| 📏 `detected` 实测 | 信号处理直接测得的数字，可复现 | 本模块的 DSP 代码 | “对比版本整体速度是参考的 0.83 倍”，“参考 0:16–0:24 在对比版本中没有对应段落” |
| 🤔 `inferred` 推断 | 对实测结果的解释，**必须引用实测证据 id，并列出其他可能** | 透明规则 `rules/v1`；或接入的音频理解模型 | “对比版本可能省略了反复段”，“可能使用 A=415 的巴洛克音高，也可能是移调” |
| 💭 `subjective` 主观 | 审美观点，标明是谁的观点 | 只来自接入的审美系统（模块 4），**本模块默认不产生** | “放慢让结尾更有呼吸感” |

纯 numpy 实现，不需要 librosa/Essentia，不调用任何外部 API，不产生费用。

## 快速使用

```bash
# 两个版本
python -m music_cognition.version_compare gould1955.flac gould1981.flac

# 多个版本，以第一个为参考；保存 JSON 和数据库
python -m music_cognition.version_compare a.mp3 b.mp3 c.mp3 --json out.json --db vc.sqlite --work-id "bach|goldberg-aria"

# 按乐曲段落（参考版本的秒数）给出分段对照
python -m music_cognition.version_compare a.wav b.wav --sections 0,32,64,96
```

```python
from music_cognition.version_compare import compare_files, compare_many, render_markdown

report = compare_files("a.flac", "b.flac")          # 也接受 numpy 数组、FeatureTrack、AudioAsset
print(render_markdown(report))                      # Telegram 友好的三段式文本
data = report.to_dict()                             # {"detected": [...], "inferred": [...], "subjective": [...], "segments": [...]}
```

非 wav 文件用 `ffmpeg` 解码；`.wav` 用标准库直接读。音频获取、下载、缓存属于模块 1：可以直接把 `AudioPipeline.acquire(source)` 返回的 `AudioAsset` 传进来（按 `samples`+`sample_rate` 或本地路径属性鸭子类型识别）。

## 怎么算的

1. **特征**（`features.py`）：4096 点 STFT、hop 512（约 43 fps），流式分块计算，峰值内存只有一块帧。
   - 频谱峰值 + 抛物线插值 → 10 音分分辨率的音高直方图 → 求出该录音的**调音基准**（相对 A440 的音分偏差），再按自身调音折叠成 12 维 chroma。所以 A=415 和 A=440 的同一演奏也能对齐。
   - 帧 RMS（dBFS）、频谱质心（亮度）、频谱通量（起音强度）、自相关速度估计、起音检测。
   - 统一池化到 10 fps 用于对齐。特征可序列化（`FeatureTrack.to_bytes()`）并按 `feature_version` 缓存，**和模型无关**。
2. **移调**：比较两版本的音高类分布在 12 种旋转下的相关；分不清时（如关系大小调）用对齐代价裁决。
3. **对齐**（`align.py`）：在移调校正后的 chroma 上做 DTW。对角步付局部代价；横/竖步付 `0.25×局部代价 + 0.15` 的“缺口罚分”，这样干净地跳过一段没有对应的内容，比把它摊进相邻段落更便宜。代价矩阵按行惰性计算，唯一的 N×M 数组是 uint8 回溯矩阵（两段 10 分钟录音约 36 MB）。
4. **从对齐路径读出**：
   - 结构差异：路径上一侧前进、另一侧几乎停住、且净差 ≥ 3 秒的区间 → `structure.ref_only`（对比版本缺了这段）/ `structure.cand_only`（对比版本多了这段）。
   - 速度：路径局部斜率（4 秒窗口回归，跳过缺口附近）→ 每一时刻的相对速度比；中位数为整体速度比；偏离整体最大的几处单独列出。
   - 力度：两版本各自 z-score 后的 RMS 沿路径的相关，描述“起伏走向”是否一致；整体电平差另列，并明确标注它反映录音/母带，不等于演奏力度。
5. **分段表**：默认每 15 秒（或 `--sections` 指定的段落）给出两版本对应时间、速度比、相对力度、亮度比、匹配代价、是否含结构差异。

## 推断规则（`rules/v1`）

每条推断都有 `evidence`（引用的 D 编号）、`confidence` 和 `alternatives`。对齐质量低时会先给出“可能不是同一作品”的提示，并按比例下调其余推断的置信度。

| 规则 | 触发条件 | 列出的其他可能 |
|---|---|---|
| 整体更快/更慢 | 速度比偏离 1 超过 3% | 录音整体变速 |
| 时长差异来源 | 时长差 > 2 s；结构增删占一半以上则归因结构 | 首尾静音/掌声 |
| 省略/新增段落 | 每个结构缺口 | 大幅改编、华彩、掌声；位于首尾时降权 |
| 局部速度处理 | 局部速度比偏离整体 ≥ 8% | **相对关系无法区分是谁做了处理**；对齐不稳定 |
| 移调 / 历史音高 | 半音移位；总偏移 ≈ ±100 音分时同时提出 A≈415 等音高基准 | 和声改编 |
| 调音基准不同 | 无移调但调音差 ≥ 15 音分 | 转录轻微变速、乐器调律 |
| 录音变速 | 音高偏移与速度比数值吻合（±30 音分） | 巧合 |
| 电平 | 差 ≥ 3 dB → 更可能是制作差异 | 演奏力度确实不同 |
| 动态对比 | 动态范围差 ≥ 4 dB | 母带压缩、底噪 |
| 力度起伏 | 走向相关 < 0.5 | 编配不同、对齐误差 |
| 音色亮度 | 质心比 ≥ 1.15 或 ≤ 1/1.15 | 乐器、话筒、均衡、录音年代 |
| 起音密度 | 扣除速度后比值 ≥ 1.3 或 ≤ 1/1.3 | 混响、录音清晰度 |

## 接入音频理解模型（模块 3）与审美系统（模块 4）

```python
class MyModel:                       # 满足 InferenceProvider 协议即可
    source_id = "model:gemini-2.5-pro/2026-12"
    def infer(self, ref_path, cand_path, detected_summary) -> list[dict]:
        return [{"dimension": "tempo", "direction": "slower", "statement": "...", "confidence": 0.7,
                 "cand_start_s": 61.0, "cand_end_s": 75.0}]

report = compare_files(a, b, provider=MyModel(), judge=MyAestheticJudge())
```

模型的每条说法在进入推断层前都会和实测结果核对（`interpret.validate_claims`）：

| 标记 | 含义 | 置信度上限 |
|---|---|---|
| `contradicts_measurement` | 方向与实测相反（说更快，实测更慢） | 0.15 |
| `timestamp_out_of_range` | 时间戳超出录音长度 | 0.15 |
| `measurement_shows_no_clear_difference` | 实测几乎无差异 | 0.35 |
| `unverifiable_by_measurement` / `no_timestamp` | 无法用测量核对，或没有给时间证据 | 0.6 |

审美系统的输出只进 `subjective` 层，带 `source=judge:...`，`based_on` 中不存在的 id 会被丢弃。

## 存储（`schema.sql`，SQLite）

- `vc_recordings`：录音（`recording_id` 默认是源文件 sha256；`work_id` 把同一作品的版本归组）。
- `vc_features`：按 `(recording_id, feature_version)` 缓存的特征，与模型无关。
- `vc_comparisons`：每次比较的参数、分段表、（可选）对齐路径。
- `vc_findings`：三层结论同一张表，`layer` 有 CHECK 约束，`source` 标明出处。

**更换模型不需要重建**：`VersionStore.replace_source(comparison_id, "model:旧", 新结论)` 只替换该来源的行；实测行受保护，不能被替换。特征只在 `feature_version` 变化时重算。

## 推送到 Ombre Brain（契约 `AnalysisIngest` v1.0，见 `BRAIN_MCP.md` §8）

```python
from music_cognition.version_compare.brain_ingest import to_brain_ingest
payloads = to_brain_ingest(report, work_key="bach|goldberg aria",
                           ref_label="Gould 1955", cand_label="Gould 1981",
                           cand_identifiers={"netease": "186016"})
# 每个 payload POST 到 /api/music/ingest
```

- 实测 → `producer.kind="extractor"`（name `version_compare`），附 `features.version_compare` 摘要与分段表。
- 规则推断 → `producer.kind="model"`，name `version_compare-rules`；外部模型各自一个 payload。推断的 `verification` 由上面的核对结果映射（`consistent` / `contradicted` / `unverifiable`）。
- 审美 → `producer.kind="aesthetic"`，`stance="unknown"`（由审美系统自行填写更准确的值）。
- 比较结论挂在**对比版本**的曲目上；`value.compared_to` 记录参考版本的标识；证据时间戳用对比版本时间，参考版本时间写在 `note`。

## 部署与资源

这是计算密集型任务，应放在分析 worker 中运行，不要跑在 Telegram Bot / Ombre Brain 所在的低内存 VPS 进程里。参考数字（4 核容器，合成音频）：

| 录音长度 | 耗时 | 主要内存 |
|---|---|---|
| 2 × 0.5 分钟 | ~0.3 s | < 50 MB |
| 2 × 8 分钟 | ~4 s | 解码音频 ~85 MB + 回溯矩阵 ~24 MB |

内存估算：解码音频 5.3 MB/分钟/版本（提取特征后即释放）+ 回溯矩阵 `(时长₁×fps)×(时长₂×fps)` 字节。默认最长 20 分钟；更长的作品可用 `--frame-rate 5` 把回溯矩阵缩小到四分之一。`align()` 在超过 `max_cells`（8000 万格）时直接拒绝，而不是耗尽内存。

## 已知局限

- 速度比是**相对**的：能说“两版本在这里处理不同”，不能单凭对齐判断是哪一方做了渐慢。
- `tempo.bpm_estimates` 可能有倍速/半速误判，结论以对齐得到的速度比为准。
- 电平受母带影响很大；比较演奏力度请看 `dynamics.contour_correlation` 和分段表里的相对力度（z-score）。
- 大幅改编（爵士再诠释、不同配器）会降低对齐质量，此时报告会先提示这一点。
- 测试使用合成音频（`tests/vc_synth.py`），真实录音上的阈值可能还需要调。
