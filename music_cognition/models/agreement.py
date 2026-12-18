"""
跨模型 / 多次采样一致性。

对同一段音频，用另一个适配器（或同一模型再次采样）的结果作参照：
同一属性的说法若互相一致，提高置信度；互相矛盾则降低。没有可比说法 = None（不影响）。
"""

from __future__ import annotations

from typing import Optional

from .music_theory import key_relation, parse_key, tempo_relation
from .parsing import parse_number
from .schema import Claim, ClaimKind, VerifiedClaim


def _pair_agreement(a: Claim, b: Claim, time_tol: float = 4.0) -> Optional[float]:
    if a.attribute != b.attribute or not a.attribute:
        return None
    attr = a.attribute
    if attr == "tempo":
        x, y = parse_number(a.value), parse_number(b.value)
        if not x or not y:
            return None
        rel, _ = tempo_relation(x, y)
        return {"same": 1.0, "octave": 0.6, "triplet": 0.5}.get(rel, 0.0)
    if attr == "key":
        ka, kb = parse_key(str(a.value or a.text)), parse_key(str(b.value or b.text))
        if not ka or not kb:
            return None
        rel = key_relation(ka, kb)
        return {"same": 1.0, "same_tonic_unknown_mode": 0.8, "relative": 0.6, "parallel": 0.5, "fifth": 0.4}.get(rel, 0.0)
    if attr in ("event", "section", "dynamics"):
        if a.start_s is None or b.start_s is None:
            return None
        if str(a.value).lower() != str(b.value).lower():
            return None   # 不同事件不可比
        d = abs(a.start_s - b.start_s)
        return 1.0 if d <= time_tol else max(0.0, 1 - (d - time_tol) / (2 * time_tol))
    # 分类型：mode / vocals / instrument / time_signature
    va, vb = str(a.value).strip().lower(), str(b.value).strip().lower()
    if attr == "instrument":
        return 1.0 if va == vb else None   # 另一模型没提到 ≠ 否认
    return 1.0 if va == vb else 0.0


def apply_agreement(primary: list[VerifiedClaim], reference: list[Claim]) -> list[VerifiedClaim]:
    refs = [c for c in reference if c.kind != ClaimKind.AESTHETIC]
    for vc in primary:
        if vc.claim.kind == ClaimKind.AESTHETIC:
            continue
        scores = [s for r in refs if (s := _pair_agreement(vc.claim, r)) is not None]
        if scores:
            vc.agreement = round(max(scores), 3)
    return primary
