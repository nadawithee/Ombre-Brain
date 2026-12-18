"""
把 VerifiedAnalysis 转成 Ombre Brain 的 AnalysisIngest v1.0 载荷（见 docs/music/BRAIN_MCP.md）。

一个 VerifiedAnalysis 会拆成至多两份载荷，保证 producer.kind 与 claim.kind 匹配：
    model     → inferred claims（带 verification / confidence / 时间戳 evidence）
    aesthetic → 模型给出的主观评价（verification=unverifiable，stance=unknown，grounding 写进 evidence.note）
DETECTED 说法默认不导出：客观特征由特征线程以 producer.kind="extractor" 推送，避免重复。

只产出普通 dict，不依赖 pydantic；brain_mcp 可用时可再用 AnalysisIngest.model_validate 校验。
"""

from __future__ import annotations

from typing import Any, Optional

from .schema import ClaimKind, Verdict, VerifiedAnalysis, VerifiedClaim

# 本层属性名 → Brain 建议的 attribute 机器键
ATTRIBUTE_MAP = {"tempo": "tempo_bpm", "duration": "duration_sec"}

VERDICT_TO_VERIFICATION = {
    Verdict.SUPPORTED: "consistent",
    Verdict.PARTIAL: "consistent",        # 半/倍速、关系大小调等已知歧义；confidence 已相应降低
    Verdict.CONTRADICTED: "contradicted",
    Verdict.UNVERIFIABLE: "unverifiable",
    Verdict.NOT_APPLICABLE: "unverifiable",
}


def _evidence(vc: VerifiedClaim) -> list[dict]:
    c = vc.claim
    notes = []
    if c.evidence:
        notes.append(f"heard: {c.evidence}")
    if vc.verdict == Verdict.PARTIAL:
        notes.append("partial match")
    notes.extend(vc.reasons[:2])
    if vc.grounding is not None:
        notes.append(f"grounding={vc.grounding:.2f}")
    if vc.agreement is not None:
        notes.append(f"cross-model agreement={vc.agreement:.2f}")
    ev: dict[str, Any] = {"note": "; ".join(notes)[:500] or None}
    if c.start_s is not None:
        ev["start_sec"] = round(max(0.0, c.start_s), 3)
        if c.end_s is not None and c.end_s >= c.start_s:
            ev["end_sec"] = round(c.end_s, 3)
    return [ev] if (ev.get("note") or "start_sec" in ev) else []


def _claim(vc: VerifiedClaim, kind: str) -> dict:
    c = vc.claim
    out: dict[str, Any] = {
        "kind": kind,
        "statement": c.text[:2000],
        "attribute": ATTRIBUTE_MAP.get(c.attribute or "", c.attribute),
        "value": c.value if isinstance(c.value, (str, int, float, bool)) or c.value is None else str(c.value),
        "evidence": _evidence(vc),
        "verification": VERDICT_TO_VERIFICATION[vc.verdict],
    }
    if kind == "aesthetic":
        out["stance"] = "unknown"
        # 时间戳越界的审美评价：引用了不存在的声音
        if vc.grounding == 0.0 and vc.check_strength >= 1.0:
            out["verification"] = "contradicted"
    elif vc.confidence is not None:
        out["confidence"] = float(vc.confidence)
    return out


def to_ingest_payloads(
    va: VerifiedAnalysis,
    track: dict,
    *,
    analysis_id: Optional[str] = None,
    segment: Optional[tuple[float, float]] = None,
    include_aesthetic: bool = True,
    drop_contradicted: bool = False,
) -> list[dict]:
    """
    track: TrackRef dict，至少含 title 或 identifiers（如 {"identifiers": {"sha256": ...}}）。
    drop_contradicted: True 时不推送被判矛盾的推断（默认保留并标记，便于审计模型）。
    """
    payloads: list[dict] = []
    seg = {"segment": {"start_sec": float(segment[0]), "end_sec": float(segment[1])}} if segment else {}
    version = va.model or ""

    inferred = [vc for vc in va.by_kind(ClaimKind.INFERRED)
                if not (drop_contradicted and vc.verdict == Verdict.CONTRADICTED)]
    if inferred:
        payloads.append({
            "schema_version": "1.0",
            **({"analysis_id": f"{analysis_id}:model"} if analysis_id else {}),
            "track": track,
            "producer": {"kind": "model", "name": va.provider, "version": version[:60]},
            **seg,
            "claims": [_claim(vc, "inferred") for vc in inferred][:500],
        })

    aesthetic = va.by_kind(ClaimKind.AESTHETIC) if include_aesthetic else []
    if aesthetic:
        payloads.append({
            "schema_version": "1.0",
            **({"analysis_id": f"{analysis_id}:aesthetic"} if analysis_id else {}),
            "track": track,
            "producer": {"kind": "aesthetic", "name": f"{va.provider}-listener", "version": version[:60]},
            **seg,
            "claims": [_claim(vc, "aesthetic") for vc in aesthetic][:500],
        })
    return payloads
