# ============================================================
# Module: music_cognition.brain_mcp.schema — data contract
# 模块：数据契约（其它线程/worker 推送结果时遵守的格式）
#
# The single most important rule of the whole engine lives here:
# every statement about a piece of music is a Claim with a `kind`:
#   detected  — measured by a deterministic extractor (librosa,
#               essentia, fingerprinting). Reproducible.
#   inferred  — produced by an audio-understanding model. May be
#               wrong; should carry timestamped evidence + confidence.
#   aesthetic — a subjective judgement (Claude's own taste, or the
#               user's when producer.kind == "human").
# The producer that emits a claim must match its kind, so a model
# can never smuggle a guess in as a "detected" fact.
# 整个引擎最重要的规则：每条关于音乐的陈述都是带 kind 的 Claim。
# detected=确定性提取器实测；inferred=模型推断；aesthetic=主观审美。
# 生产者类型必须与 kind 匹配，模型无法把推断伪装成实测。
# ============================================================

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


class ClaimKind(str, Enum):
    DETECTED = "detected"
    INFERRED = "inferred"
    AESTHETIC = "aesthetic"


ProducerKind = Literal["extractor", "model", "aesthetic", "human"]

# Which claim kinds each producer kind may emit.
# 每类生产者允许产出的 claim 类型。
ALLOWED_KINDS: dict[str, set[ClaimKind]] = {
    "extractor": {ClaimKind.DETECTED},
    "model": {ClaimKind.INFERRED},
    "aesthetic": {ClaimKind.AESTHETIC},
    "human": {ClaimKind.AESTHETIC},
}

Verification = Literal["unverified", "consistent", "contradicted", "unverifiable"]

# For aesthetic claims: how the judgement relates to the user's known taste.
# Lets the aesthetic system (and you) notice when "my taste" is just echoing hers.
# 审美评价与用户已知口味的关系，用来察觉"我的审美"是否只是在附和。
Stance = Literal["agree", "disagree", "independent", "unknown"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Producer(_Strict):
    """Who produced the analysis. 分析结果的生产者。"""

    kind: ProducerKind
    name: str = Field(min_length=1, max_length=120, description="e.g. librosa, essentia, gemini-2.5-pro, claude")
    version: str = Field(default="", max_length=60)


class Evidence(_Strict):
    """
    A pointer into the audio that supports a claim.
    支持某条陈述的听觉证据（时间戳 + 可选特征值）。
    """

    start_sec: Optional[float] = Field(default=None, ge=0)
    end_sec: Optional[float] = Field(default=None, ge=0)
    feature: Optional[str] = Field(default=None, max_length=80)
    value: Any = None
    note: Optional[str] = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _order(self) -> "Evidence":
        if self.start_sec is not None and self.end_sec is not None and self.end_sec < self.start_sec:
            raise ValueError("evidence end_sec must be >= start_sec")
        return self

    @property
    def has_timestamp(self) -> bool:
        return self.start_sec is not None


class Claim(_Strict):
    kind: ClaimKind
    statement: str = Field(min_length=1, max_length=2000)
    attribute: Optional[str] = Field(
        default=None, max_length=80,
        description="machine key, e.g. tempo_bpm, key, mood, timbre, valence, arousal",
    )
    value: Any = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    evidence: list[Evidence] = Field(default_factory=list, max_length=50)
    verification: Verification = "unverified"
    stance: Optional[Stance] = Field(
        default=None, description="aesthetic claims only: relation to the user's stated taste"
    )

    @model_validator(mode="after")
    def _stance_only_aesthetic(self) -> "Claim":
        if self.stance is not None and self.kind != ClaimKind.AESTHETIC:
            raise ValueError("stance is only meaningful on aesthetic claims")
        return self

    @property
    def has_timestamped_evidence(self) -> bool:
        return any(e.has_timestamp for e in self.evidence)


class TrackRef(_Strict):
    """
    How a producer identifies a recording. Any identifier that matches an
    existing track resolves to it; otherwise a new track is created.
    生产者如何指认一段录音。任一 identifier 命中即复用已有曲目。
    identifiers 例：{"netease": "186016", "sha256": "...", "chromaprint": "...", "isrc": "..."}
    """

    title: str = Field(default="", max_length=300)
    artist: str = Field(default="", max_length=300)
    album: str = Field(default="", max_length=300)
    duration_sec: Optional[float] = Field(default=None, ge=0)
    version_label: str = Field(
        default="", max_length=200,
        description="distinguishes performances of the same work, e.g. 'Gould 1981', 'Live at Budokan'",
    )
    work_key: str = Field(
        default="", max_length=300,
        description="groups different performances of one work; defaults to normalized artist|title",
    )
    identifiers: dict[str, str] = Field(default_factory=dict)

    @field_validator("identifiers")
    @classmethod
    def _clean_ids(cls, v: dict[str, str]) -> dict[str, str]:
        out = {}
        for k, val in v.items():
            k = str(k).strip().lower()
            val = str(val).strip()
            if k and val:
                out[k] = val
        return out

    @model_validator(mode="after")
    def _identifiable(self) -> "TrackRef":
        if not self.identifiers and not self.title.strip():
            raise ValueError("track needs at least a title or one identifier")
        return self


class Segment(_Strict):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)


class AnalysisIngest(_Strict):
    """
    Payload a worker pushes after analysing (part of) a track.
    worker 分析完一段音频后推送的载荷。
    """

    schema_version: Literal["1.0"] = SCHEMA_VERSION
    analysis_id: Optional[str] = Field(
        default=None, max_length=120,
        description="idempotency key; re-sending the same id replaces the earlier result",
    )
    track: TrackRef
    producer: Producer
    segment: Optional[Segment] = None
    features: dict[str, Any] = Field(
        default_factory=dict,
        description="raw objective feature summary; only extractors may send it",
    )
    claims: list[Claim] = Field(default_factory=list, max_length=500)
    created_at: Optional[datetime] = None

    @model_validator(mode="after")
    def _kind_matches_producer(self) -> "AnalysisIngest":
        allowed = ALLOWED_KINDS[self.producer.kind]
        for i, c in enumerate(self.claims):
            if c.kind not in allowed:
                raise ValueError(
                    f"claims[{i}]: producer kind '{self.producer.kind}' may not emit "
                    f"'{c.kind.value}' claims (allowed: {sorted(k.value for k in allowed)})"
                )
        if self.features and self.producer.kind != "extractor":
            raise ValueError("only extractor producers may send raw `features`")
        if not self.claims and not self.features:
            raise ValueError("analysis carries neither claims nor features")
        return self

    def created_iso(self) -> str:
        dt = self.created_at or datetime.now(timezone.utc)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat(timespec="seconds")


class ListeningEventIn(_Strict):
    """
    One time the user (and/or Claude) listened to a track.
    一次聆听事件（来自 Telegram、网易云推送等）。
    """

    track: TrackRef
    source: str = Field(default="", max_length=60, description="telegram / netease / manual ...")
    context: str = Field(default="", max_length=1000)
    user_reaction: str = Field(default="", max_length=2000)
    listened_sec: Optional[float] = Field(default=None, ge=0)
    listened_at: Optional[datetime] = None


def ingest_json_schema() -> dict:
    """JSON Schema of the ingest payload (for non-Python workers)."""
    return AnalysisIngest.model_json_schema()


def listening_json_schema() -> dict:
    return ListeningEventIn.model_json_schema()
