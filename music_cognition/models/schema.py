"""
数据契约 / Data contracts for the model adaptation layer.

三类说法严格区分（用户要求）：
    DETECTED   —— 客观检测结果：来自 Librosa/Essentia 等确定性算法（本层只消费，不生产）
    INFERRED   —— 模型推断：音频理解模型"听到"的内容，可能是幻觉，必须经过交叉验证
    AESTHETIC  —— 主观审美评价：不存在真假，只评估它是否有听觉证据支撑

模型可替换：所有适配器都把输出归一到 ``Claim``，下游的审美系统和记忆库只依赖本文件的结构，
不依赖任何具体模型的原始输出，因此更换音频理解模型无需重建数据库。
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

SCHEMA_VERSION = "ombre.music.model_analysis/v1"
FEATURES_SCHEMA = "ombre.music.features/v1"


class ClaimKind(str, enum.Enum):
    DETECTED = "detected"
    INFERRED = "inferred"
    AESTHETIC = "aesthetic"


class Verdict(str, enum.Enum):
    SUPPORTED = "supported"          # 客观特征支持
    PARTIAL = "partial"              # 部分支持（如关系大小调、半/倍速）
    CONTRADICTED = "contradicted"    # 与客观特征矛盾 → 疑似幻觉
    UNVERIFIABLE = "unverifiable"    # 没有对应的客观特征可比对
    NOT_APPLICABLE = "not_applicable"  # 审美评价，不判真假


# 可被客观特征校验的属性名（模型输出里 attribute 字段的规范值）
VERIFIABLE_ATTRIBUTES = {
    "tempo",          # value: BPM 数值
    "key",            # value: "A minor" / "F#"
    "mode",           # value: "major" / "minor"
    "duration",       # value: 秒
    "time_signature", # value: "4/4"
    "event",          # 时间点事件：drop / build / silence / climax / quiet / loud ...
    "dynamics",       # value: crescendo / decrescendo / steady
    "vocals",         # value: true/false（有/无人声）
    "instrument",     # value: 乐器名
    "section",        # value: intro/verse/chorus/bridge/outro ...
}


@dataclass
class Claim:
    """模型给出的单条说法（归一化之后）。"""

    text: str
    kind: ClaimKind = ClaimKind.INFERRED
    attribute: Optional[str] = None
    value: Any = None
    start_s: Optional[float] = None
    end_s: Optional[float] = None
    evidence: Optional[str] = None             # 模型给出的听觉证据描述
    model_confidence: Optional[float] = None   # 模型自报置信度 0..1（不可直接信任）

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Claim":
        d = dict(d)
        d["kind"] = ClaimKind(d.get("kind", "inferred"))
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class ObjectiveFeatures:
    """
    客观特征（DETECTED）。字段与特征线程的 ombre.music.features/v1 对齐；
    ``from_dict`` 宽松接受常见别名，缺失字段 = 无法校验（不会被当作矛盾）。
    """

    duration_s: Optional[float] = None
    tempo_bpm: Optional[float] = None
    tempo_confidence: Optional[float] = None
    key: Optional[str] = None              # "A"、"F#"、"Bb"
    mode: Optional[str] = None             # "major" / "minor"
    key_confidence: Optional[float] = None
    time_signature: Optional[str] = None
    # 能量曲线：等间隔采样的 RMS（任意单位）
    rms: Optional[list[float]] = None
    rms_hop_s: Optional[float] = None
    onsets_s: Optional[list[float]] = None
    beats_s: Optional[list[float]] = None
    # 分段：[{"start": s, "end": s, "label": "A"}]
    segments: Optional[list[dict]] = None
    # 人声概率 0..1（如 Essentia voice/instrumental 分类器）
    vocal_probability: Optional[float] = None
    # 乐器/标签概率 {"piano": 0.9, ...}
    instrument_probs: Optional[dict[str, float]] = None
    source: str = "unknown"

    _ALIASES = {
        "duration": "duration_s", "length_s": "duration_s",
        "tempo": "tempo_bpm", "bpm": "tempo_bpm",
        "scale": "mode",
        "rms_curve": "rms", "energy": "rms",
        "hop_s": "rms_hop_s", "rms_hop": "rms_hop_s",
        "onsets": "onsets_s", "beats": "beats_s",
        "vocals": "vocal_probability", "voice_probability": "vocal_probability",
        "instruments": "instrument_probs", "tags": "instrument_probs",
    }

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectiveFeatures":
        """接受扁平 dict，或 {"schema":..., "features": {...}} / 嵌套 {"key": {"key":..,"scale":..}}。"""
        if not d:
            return cls()
        flat: dict[str, Any] = {}
        payload = d.get("features", d) if isinstance(d.get("features"), dict) else d
        for k, v in payload.items():
            if isinstance(v, dict) and k in ("key", "tempo", "rms", "energy"):
                # 嵌套形式：{"key": {"key": "A", "scale": "minor", "strength": .8}}
                if k == "key":
                    flat["key"] = v.get("key") or v.get("tonic")
                    flat["mode"] = v.get("scale") or v.get("mode")
                    flat["key_confidence"] = v.get("strength") or v.get("confidence")
                elif k == "tempo":
                    flat["tempo_bpm"] = v.get("bpm") or v.get("value")
                    flat["tempo_confidence"] = v.get("confidence")
                else:
                    flat["rms"] = v.get("values") or v.get("curve")
                    flat["rms_hop_s"] = v.get("hop_s") or v.get("hop")
                continue
            flat[cls._ALIASES.get(k, k)] = v
        if "source" not in flat:
            flat["source"] = d.get("schema", "unknown")
        known = {f for f in cls.__dataclass_fields__ if not f.startswith("_")}
        return cls(**{k: v for k, v in flat.items() if k in known})

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}


@dataclass
class AnalysisRequest:
    audio_path: str
    mime_type: Optional[str] = None
    duration_s: Optional[float] = None
    # 可选：只分析某一段（分段由音频获取线程完成）
    segment_start_s: Optional[float] = None
    segment_end_s: Optional[float] = None
    features: Optional[ObjectiveFeatures] = None   # 提供给模型作上下文时**不**直接给数值，避免"抄答案"
    language: str = "zh"
    extra_instructions: Optional[str] = None
    request_id: Optional[str] = None
    # 非文件来源的 provider 用（如 agy 按网易云 song_id 听歌）：{"netease_id": "186016"}
    source_ids: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_asset(cls, asset: Any, features: Optional["ObjectiveFeatures"] = None, **kw) -> "AnalysisRequest":
        """
        从 music_cognition.acquisition 的 AudioAsset 构建请求（鸭子类型，避免硬依赖）。
        依次尝试 analysis_path / path / local_path / file_path 属性。
        """
        path = next((getattr(asset, a) for a in ("analysis_path", "path", "local_path", "file_path")
                     if getattr(asset, a, None)), None)
        if path is None and isinstance(asset, dict):
            path = asset.get("path") or asset.get("local_path")
        if path is None:
            raise ValueError("AudioAsset has no usable file path")
        get = (lambda k: asset.get(k)) if isinstance(asset, dict) else (lambda k: getattr(asset, k, None))
        return cls(
            audio_path=str(path),
            mime_type=get("mime_type"),
            duration_s=get("duration_s") or get("duration"),
            segment_start_s=get("segment_start_s"),
            segment_end_s=get("segment_end_s"),
            features=features,
            request_id=get("asset_id") or get("id"),
            **kw,
        )


@dataclass
class ModelAnalysis:
    provider: str
    model: str
    claims: list[Claim] = field(default_factory=list)
    summary: Optional[str] = None
    raw_text: Optional[str] = None
    latency_s: Optional[float] = None
    usage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class VerifiedClaim:
    claim: Claim
    verdict: Verdict
    confidence: Optional[float]        # 事实类 0..1；审美类为 None
    grounding: Optional[float] = None  # 审美类：是否有可验证的听觉证据支撑 0..1
    reasons: list[str] = field(default_factory=list)
    agreement: Optional[float] = None  # 跨模型/多次采样一致性
    check_strength: float = 0.0        # 校验本身的可靠度 0..1（由特征置信度、证据窗口决定）

    def to_dict(self) -> dict:
        return {
            "claim": self.claim.to_dict(),
            "verdict": self.verdict.value,
            "confidence": self.confidence,
            "grounding": self.grounding,
            "reasons": list(self.reasons),
            "agreement": self.agreement,
            "check_strength": round(self.check_strength, 3),
        }


@dataclass
class AttemptRecord:
    adapter: str
    ok: bool
    error: Optional[str] = None
    error_type: Optional[str] = None
    latency_s: Optional[float] = None
    rejected_for_quality: bool = False


@dataclass
class VerifiedAnalysis:
    provider: str
    model: str
    claims: list[VerifiedClaim]
    hallucination_rate: float            # 可校验说法中被判矛盾的比例
    overall_confidence: float
    degraded: bool                       # 是否使用了非首选适配器
    attempts: list[AttemptRecord] = field(default_factory=list)
    summary: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    features: Optional[ObjectiveFeatures] = None
    schema: str = SCHEMA_VERSION

    # —— 给下游（审美/记忆/Telegram）的分层视图 ——
    def by_kind(self, kind: ClaimKind) -> list[VerifiedClaim]:
        return [c for c in self.claims if c.claim.kind == kind]

    def trusted(self, threshold: float = 0.6) -> list[VerifiedClaim]:
        """可写入长期记忆的模型推断：未被否定且置信度达标。"""
        return [
            c for c in self.claims
            if c.claim.kind != ClaimKind.AESTHETIC
            and c.verdict != Verdict.CONTRADICTED
            and (c.confidence or 0) >= threshold
        ]

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "provider": self.provider,
            "model": self.model,
            "summary": self.summary,
            "hallucination_rate": round(self.hallucination_rate, 4),
            "overall_confidence": round(self.overall_confidence, 4),
            "degraded": self.degraded,
            "warnings": list(self.warnings),
            "attempts": [asdict(a) for a in self.attempts],
            "detected": self.features.to_dict() if self.features else None,
            "inferred": [c.to_dict() for c in self.by_kind(ClaimKind.INFERRED)],
            "aesthetic": [c.to_dict() for c in self.by_kind(ClaimKind.AESTHETIC)],
        }
