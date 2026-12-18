"""Result schema shared by the worker, the queue and the Telegram renderer.

The three sections are kept strictly apart, as the project requires:

* ``detected``  — measured by signal processing (librosa / essentia / ffprobe).
  Reproducible: running the same tool on the same audio gives the same value.
* ``inferred``  — judged by an audio-understanding model. Can be wrong; each
  finding carries a confidence and, where possible, timestamped evidence.
* ``aesthetic`` — Rei's own subjective evaluation. Opinion, not fact.

Analyzers from other modules may return either an :class:`AnalysisResult`
or a plain dict in the same shape; :func:`AnalysisResult.from_dict` accepts
both and is tolerant of unknown keys so the model behind the analysis can be
swapped without touching the queue or the renderer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1
SECTIONS = ("detected", "inferred", "aesthetic")


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


@dataclass
class Evidence:
    """A span of the audio that supports a finding, in seconds."""

    start: float
    end: float | None = None
    note: str = ""

    @classmethod
    def from_any(cls, raw: Any) -> "Evidence | None":
        if isinstance(raw, Evidence):
            return raw
        if isinstance(raw, (int, float)):
            return cls(start=float(raw))
        if isinstance(raw, dict):
            start = _float_or_none(raw.get("start", raw.get("t")))
            if start is None:
                return None
            return cls(start=start, end=_float_or_none(raw.get("end")), note=str(raw.get("note", "") or ""))
        return None


@dataclass
class Finding:
    label: str
    value: str
    confidence: float | None = None  # 0..1, None when not applicable
    evidence: list[Evidence] = field(default_factory=list)
    source: str = ""  # tool or model that produced it, e.g. "librosa 0.10" or "gemini-2.5-pro"

    @classmethod
    def from_any(cls, raw: Any) -> "Finding | None":
        if isinstance(raw, Finding):
            return raw
        if not isinstance(raw, dict):
            return None
        label = str(raw.get("label", raw.get("descriptor", "")) or "").strip()
        value = raw.get("value", "")
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        value = str(value if value is not None else "").strip()
        if not label and not value:
            return None
        conf = _float_or_none(raw.get("confidence"))
        if conf is not None:
            if conf > 1.0 and conf <= 100.0:  # tolerate percentages
                conf = conf / 100.0
            conf = min(1.0, max(0.0, conf))
        evidence = [e for e in (Evidence.from_any(x) for x in raw.get("evidence", []) or []) if e]
        if not evidence and raw.get("t_start") is not None:  # flat span (aesthetics module style)
            ev = Evidence.from_any({"start": raw["t_start"], "end": raw.get("t_end"), "note": raw.get("note", "")})
            evidence = [ev] if ev else []
        return cls(label=label, value=value, confidence=conf, evidence=evidence, source=str(raw.get("source", "") or ""))


def _subjective_findings(sub: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn the aesthetics engine's ``subjective`` dict into findings."""
    out: list[dict[str, Any]] = []
    src = f"taste v{sub['taste_version']}" if sub.get("taste_version") is not None else "aesthetics"
    stance = sub.get("stance_zh") or sub.get("stance")
    if stance or sub.get("score") is not None:
        value = str(stance or "")
        if sub.get("score") is not None:
            value = f"{value}（{float(sub['score']):.2f}）" if value else f"{float(sub['score']):.2f}"
        out.append({"label": "总体评价", "value": value, "confidence": sub.get("confidence"), "source": src})
    for reason in sub.get("reasons", []) or []:
        text = reason if isinstance(reason, str) else (reason.get("text") or reason.get("reason") or "")
        if text:
            out.append({"label": "", "value": str(text), "source": src})
    return out


def _normalize_layers(raw: dict[str, Any]) -> dict[str, Any]:
    """Accept the shapes the sibling modules emit:
    ``{"layers": {"detected": [...], "inferred": [...]}}`` and
    ``"subjective"`` as an alias (list or engine dict) for ``aesthetic``."""
    raw = dict(raw)
    layers = raw.get("layers")
    if isinstance(layers, dict):
        for name in ("detected", "inferred"):
            raw.setdefault(name, layers.get(name, []))
        if "subjective" in layers and "subjective" not in raw:
            raw["subjective"] = layers["subjective"]
    sub = raw.get("subjective")
    if "aesthetic" not in raw and sub is not None:
        raw["aesthetic"] = _subjective_findings(sub) if isinstance(sub, dict) else sub
    return raw


@dataclass
class AnalysisResult:
    detected: list[Finding] = field(default_factory=list)
    inferred: list[Finding] = field(default_factory=list)
    aesthetic: list[Finding] = field(default_factory=list)
    summary: str = ""  # one-line overview; rendered at the top, marked as model/aesthetic text
    warnings: list[str] = field(default_factory=list)  # e.g. hallucination flags, degraded model
    meta: dict[str, Any] = field(default_factory=dict)  # models, analyzed_range, duration, ...
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, raw: Any) -> "AnalysisResult":
        if isinstance(raw, AnalysisResult):
            return raw
        if not isinstance(raw, dict):
            raise TypeError(f"analysis result must be a dict, got {type(raw).__name__}")
        raw = _normalize_layers(raw)
        sections = {
            name: [f for f in (Finding.from_any(x) for x in raw.get(name, []) or []) if f]
            for name in SECTIONS
        }
        return cls(
            **sections,
            summary=str(raw.get("summary", "") or ""),
            warnings=[str(w) for w in raw.get("warnings", []) or [] if str(w).strip()],
            meta=dict(raw.get("meta", {}) or {}),
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION) or SCHEMA_VERSION),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def is_empty(self) -> bool:
        return not (self.detected or self.inferred or self.aesthetic or self.summary)
