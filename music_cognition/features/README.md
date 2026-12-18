# music_cognition.features — 客观音乐特征提取（实际检测结果）

Ombre Musical Cognition Engine 第 2 项。把一段音频变成**可复现的信号测量值**：速度、调性、响度、动态、音色、段落、静音、逐秒时间轴，以及可选的音符转写和声谱图。

这里输出的每一项都标注为 `provenance: "detected"`（实际检测结果）。它不包含模型推断（第 3 项）和主观审美（第 4 项）；那些数据可以拿这里的结果做交叉核对，但不会混进来。

## 放在哪里运行

这是计算密集的部分，应在 **worker 机器**（家里电脑、单独的计算节点）上运行，不在低内存 VPS 上运行。VPS 上的 Ombre Brain 只接收结果（`POST /api/music/ingest`），不需要安装 librosa。

`import music_cognition.features` 本身很轻：librosa、essentia 只在真正分析时才导入。

## 安装

```bash
pip install -r music_cognition/features/requirements.txt     # numpy scipy librosa soundfile
pip install essentia pillow                                   # 可选：交叉校验、声谱图
```

## 用法

```bash
python -m music_cognition.features analyze song.mp3 --summary
python -m music_cognition.features analyze song.mp3 -o song.features.json
python -m music_cognition.features analyze song.mp3 --offset 60 --duration 120      # 只分析 60s–180s
python -m music_cognition.features analyze song.mp3 --notes --spectrogram song.png  # 加 whale-listen 功能
```

退出码：0 成功，3 音频无法解码，1 其它错误。

```python
from music_cognition.features import (FeatureConfig, extract_features, run_isolated,
                                      extract_features_from_asset, to_ingest_payload)

report = extract_features("song.wav", FeatureConfig(max_duration_s=300))
data = report.to_dict()                 # JSON，schema = ombre.music.features/v1
print("\n".join(report.summary_lines()))

# 队列 worker 推荐用法：子进程隔离，崩溃 / 超时 / 内存超限不会拖垮调用方
data = run_isolated("song.wav", FeatureConfig(), timeout_s=300, memory_limit_mb=2000)

# 第 1 项的 AudioAsset（鸭子类型：wav_path / path / local_path / file_path）
report = extract_features_from_asset(asset)

# 推送给 Ombre Brain（第 8 项契约 AnalysisIngest v1.0）
payload = to_ingest_payload(report, {"title": "...", "artist": "...",
                                     "identifiers": {"netease": "186016"}})
from music_cognition.features.brain_payload import post_ingest
post_ingest(payload, "https://你的服务器", token=os.environ["OMBRE_MUSIC_TOKEN"])
```

`run_isolated` 抛出的 `FeatureWorkerError.kind` 取值：`timeout`、`decode`、`oom_or_killed`、`crash`，队列可以据此决定是否重试。

## 输出内容

完整结构见 [`feature_report.schema.json`](feature_report.schema.json)。

| 字段 | 内容 |
|---|---|
| `global` | 每项都是 `{value, unit, method, confidence?, alternatives?, notes?}` |
| `cross_checks` | librosa 与 Essentia 的速度 / 调性是否一致（`same` / `octave` / `relative` / `different` …），以及色度调性与音符调性的比对 |
| `beats` / `onsets` | 节拍、起音时间（秒） |
| `sections` | 段落边界与 A/B/A 标签（按音色+和声相似度聚类） |
| `events` | 带时间戳的证据：静音段、最响帧、段落边界 |
| `timeline.frames` | 每 1 秒一行：RMS、LUFS、频谱质心、起音数、主导音级 |
| `notes` | 可选，basic-pitch 音符列表 + 结构分析 |
| `artifacts` | 可选，声谱图 PNG |
| `warnings` | 截断、后端分歧、可选组件缺失等 |

`global` 主要项目：

| 名称 | 单位 | 方法 |
|---|---|---|
| `tempo` | bpm | Essentia RhythmExtractor2013（有 Essentia 时），否则 librosa beat_track；`alternatives` 给出半速/倍速 |
| `key` | | Essentia KeyExtractor 或 Krumhansl-Schmuckler（librosa chroma_cqt）；`alternatives` 给出前三候选 |
| `integrated_loudness` | LUFS | ITU-R BS.1770-4 带门限积分响度（自带实现，997 Hz 参考正弦误差 < 0.1 LU） |
| `loudness_range` | LU | EBU Tech 3342 |
| `dynamic_range`, `crest_factor`, `peak_dbfs` | dB | 帧 RMS p95−p10、峰值/RMS、采样峰值 |
| `spectral_*`, `zero_crossing_rate_*` | Hz / ratio | 非静音帧的均值和标准差 |
| `mfcc_mean/std`, `chroma_mean`, `spectral_contrast_mean` | | 给指纹/相似检索（第 5 项）用的向量 |
| `onset_rate`, `beat_regularity`, `tempo_variation` | | 节奏密度与稳定性 |
| `harmonic_ratio` | ratio | HPSS 谐波能量占比 |
| `tuning_offset`, `reference_pitch` | 音分 / Hz | 相对 A440 的调音偏差 |
| `danceability` | 0–3 | Essentia DFA，节奏规律性，**不是**审美评价 |

`confidence` 是**算法置信度**（例如最佳调性比第二名高出多少），不是语言模型的概率。librosa 与 Essentia 结论不一致时会自动降低置信度并写入 `warnings`。

## whale-listen 集成（可选）

改编自 [migratorywhale/whale-listen](https://github.com/migratorywhale/whale-listen)（MIT License, Copyright (c) 2026 migratorywhale）。

- **音符转写**（`--notes`）：basic-pitch 把音频转成 MIDI 式音符（音高、起止、力度），再做 whale-listen 的结构分析：音域、常见音、力度、每 10 秒音符密度、每 15 秒音高轮廓、同时发声的“和弦”、音符间空白。另外算出按时值加权的音级分布，用它再估一次调性，和色度调性比对（`cross_checks.key_vs_notes`）。basic-pitch 是神经网络转写模型，所以 `notes` 里写明了 detector 和 caveat，第 3/9 项验证器应把它当作比 DSP 特征更嘈杂的检测结果。
- **声谱图**（`--spectrogram out.png`）：对数频率声谱图，给能看图的模型看滑音、人声、持续音这类没有离散音符的声音。坐标轴标注的是文件里的绝对时间。

basic-pitch 总是在子进程里运行，可以使用另一个 Python 解释器。它目前只在 Python ≤ 3.11 上能干净安装；默认依赖会拉进 TensorFlow（约 2 GB）。不装 TensorFlow 的方法（约 530 MB，40 秒音频峰值内存约 400 MB）：

```bash
python3.11 -m venv /opt/basic-pitch
/opt/basic-pitch/bin/pip install --no-deps basic-pitch==0.4.0
/opt/basic-pitch/bin/pip install "numpy<2" librosa mir-eval pretty-midi "resampy<0.4.3" \
    scikit-learn scipy typing-extensions onnxruntime
export BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python      # 或 FeatureConfig(basic_pitch_python=...)
```

没装 basic-pitch 或 Pillow 时，对应功能会跳过并写一条 warning，其它特征照常输出。

## 资源占用

在 4 核云容器上实测，5 分钟 44.1 kHz 立体声 WAV：

| 配置 | 用时 | 峰值内存 |
|---|---|---|
| librosa，不含 HPSS | ~12 s | ~0.68 GB |
| librosa 完整 | ~22 s | ~0.68 GB |
| librosa + Essentia | ~27 s | ~0.9 GB |

做过的优化：流式解码与重采样（soundfile + soxr，按块处理）；响度按通道、按块滤波；HPSS 按时间块计算（结果与整段计算完全相同）。内存大致随时长线性增长；`max_duration_s`（默认 600 秒）是硬上限，更长的文件用 `offset_s` / `duration_s` 分段分析。`run_isolated` 默认把 BLAS/OMP 线程数设为 1。

## 测试

```bash
python -m pytest music_cognition/features/tests -q
BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python python -m pytest music_cognition/features/tests -q   # 含音符转写
```

测试全部用合成音频，答案已知：点击音轨 120/90 BPM，A 小调与 D 大调音阶，带 2 秒静音的混音，立体声，静音文件，损坏文件，MP3，44.1 kHz 重采样。另外覆盖 BS.1770 响度参考正弦和滤波系数表、偏移与截断、子进程隔离、CLI，以及 Ombre Brain ingest 载荷（与第 8 项合并后会自动用 `AnalysisIngest` 校验）。Essentia 和 basic-pitch 的测试在未安装时自动跳过。
