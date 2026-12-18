"""
幻觉检测：用客观特征（DETECTED）交叉验证模型说法（INFERRED）。

原则：
  * 只有"能被客观特征否定"的说法才会被判 CONTRADICTED；缺少特征 = UNVERIFIABLE，不惩罚。
  * 容忍已知的算法歧义：半/倍速、关系大小调、五度误判、3/4 vs 6/8 → PARTIAL。
  * 模型时间戳本身有误差，事件类校验使用 ±容差窗口。
  * 审美说法（AESTHETIC）不判真假，只计算 grounding（是否锚定在真实存在的声音事件上）。
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Optional

from .music_theory import (
    key_relation,
    normalize_mode,
    parse_key,
    parse_time_signature,
    tempo_relation,
    time_signature_relation,
)
from .parsing import parse_number
from .schema import Claim, ClaimKind, ObjectiveFeatures, Verdict, VerifiedClaim

LOUD_EVENTS = {"drop", "climax", "peak", "loud", "chorus_hit", "高潮", "爆发", "最强", "drop点"}
QUIET_EVENTS = {"silence", "quiet", "breakdown", "pause", "rest", "静音", "安静", "停顿", "留白"}
RISE_EVENTS = {"build", "buildup", "build-up", "rise", "crescendo", "渐强", "铺垫", "推进"}
FALL_EVENTS = {"fade", "fade_out", "fadeout", "decrescendo", "渐弱", "淡出"}

INSTRUMENT_SYNONYMS = {
    "钢琴": "piano", "吉他": "guitar", "电吉他": "electric guitar", "木吉他": "acoustic guitar",
    "贝斯": "bass", "低音": "bass", "鼓": "drums", "架子鼓": "drums", "小提琴": "violin",
    "大提琴": "cello", "弦乐": "strings", "合成器": "synthesizer", "synth": "synthesizer",
    "萨克斯": "saxophone", "sax": "saxophone", "小号": "trumpet", "长笛": "flute", "人声": "voice",
}

HIGH_ENERGY_WORDS = ("激烈", "爆发", "强烈", "汹涌", "热烈", "张力", "intense", "explosive", "powerful", "energetic", "aggressive")
LOW_ENERGY_WORDS = ("安静", "温柔", "平静", "空灵", "克制", "轻柔", "calm", "gentle", "soft", "quiet", "tender", "sparse")

_BPM_RE = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:bpm|BPM|拍/分|拍每分钟)")
_KEY_TEXT_RE = re.compile(r"(?<![A-Za-z])[A-G]\s*[#♯b♭]?\s*(?:(?i:major|minor)|m(?![a-z])|大调|小调)")


@dataclass
class DetectorConfig:
    timestamp_tolerance_s: float = 2.0     # 时间戳越界容差
    event_window_s: float = 3.0            # 事件对齐容差（模型时间戳误差）
    tempo_tolerance: float = 0.06
    duration_tolerance: float = 0.05
    section_boundary_tol_s: float = 4.0
    section_boundary_max_s: float = 8.0
    instrument_present: float = 0.30
    instrument_absent: float = 0.05
    vocal_ambiguous: tuple[float, float] = (0.35, 0.65)


class HallucinationDetector:
    def __init__(self, config: Optional[DetectorConfig] = None):
        self.cfg = config or DetectorConfig()

    # ------------------------------------------------------------------
    def verify(self, claims: list[Claim], features: Optional[ObjectiveFeatures]) -> list[VerifiedClaim]:
        f = features or ObjectiveFeatures()
        stats = _EnergyStats.build(f)
        return [self._verify_one(c, f, stats) for c in claims]

    def _verify_one(self, c: Claim, f: ObjectiveFeatures, st: "_EnergyStats") -> VerifiedClaim:
        if c.kind == ClaimKind.DETECTED:
            return VerifiedClaim(c, Verdict.SUPPORTED, None, reasons=["objective measurement"], check_strength=1.0)

        # 1) 时间戳越界：对任何类型的说法都是硬性错误
        oob = self._timestamp_out_of_bounds(c, f)
        if c.kind == ClaimKind.AESTHETIC:
            return self._ground_aesthetic(c, f, st, oob)
        if oob:
            return VerifiedClaim(c, Verdict.CONTRADICTED, None, reasons=[oob], check_strength=1.0)

        attr = c.attribute or _infer_attribute(c)
        checker = {
            "tempo": self._check_tempo, "key": self._check_key, "mode": self._check_mode,
            "duration": self._check_duration, "time_signature": self._check_time_signature,
            "vocals": self._check_vocals, "instrument": self._check_instrument,
            "event": self._check_event, "dynamics": self._check_dynamics, "section": self._check_section,
        }.get(attr or "")
        if checker is None:
            return VerifiedClaim(c, Verdict.UNVERIFIABLE, None, reasons=["no objective feature for this attribute"])
        verdict, reasons, strength = checker(c, f, st)
        return VerifiedClaim(c, verdict, None, reasons=reasons, check_strength=strength)

    # ------------------------------------------------------------------
    def _timestamp_out_of_bounds(self, c: Claim, f: ObjectiveFeatures) -> Optional[str]:
        if not f.duration_s:
            return None
        lim = f.duration_s + self.cfg.timestamp_tolerance_s
        for label, t in (("start", c.start_s), ("end", c.end_s)):
            if t is not None and t > lim:
                return f"{label}={t:.1f}s exceeds audio duration {f.duration_s:.1f}s（时间戳越界，典型幻觉）"
        return None

    def _check_tempo(self, c, f, st):
        if not f.tempo_bpm:
            return Verdict.UNVERIFIABLE, ["no detected tempo"], 0.0
        claimed = parse_number(c.value) if c.value is not None else None
        if claimed is None:
            m = _BPM_RE.search(c.text)
            claimed = float(m.group(1)) if m else None
        if claimed is None:
            return Verdict.UNVERIFIABLE, ["no numeric tempo in claim"], 0.0
        rel, err = tempo_relation(claimed, f.tempo_bpm, self.cfg.tempo_tolerance)
        strength = _feature_conf(f.tempo_confidence)
        msg = f"claimed {claimed:g} BPM vs detected {f.tempo_bpm:.1f} BPM ({rel}, err {err:.1%})"
        if rel == "same":
            return Verdict.SUPPORTED, [msg], strength
        if rel in ("octave", "triplet"):
            return Verdict.PARTIAL, [msg + "；半/倍速或三连音歧义，算法与人耳常见分歧"], strength
        return Verdict.CONTRADICTED, [msg], strength

    def _check_key(self, c, f, st):
        if not f.key:
            return Verdict.UNVERIFIABLE, ["no detected key"], 0.0
        claimed = parse_key(str(c.value) if c.value is not None else None) or parse_key(c.text)
        detected = parse_key(f.key, default_mode=f.mode)
        if not claimed or not detected:
            return Verdict.UNVERIFIABLE, ["could not parse key"], 0.0
        rel = key_relation(claimed, detected)
        strength = _feature_conf(f.key_confidence)
        msg = f"claimed key {c.value or c.text!s} vs detected {f.key} {f.mode or ''}".strip() + f" ({rel})"
        if rel in ("same", "same_tonic_unknown_mode"):
            return Verdict.SUPPORTED, [msg], strength
        if rel in ("relative", "parallel", "fifth"):
            return Verdict.PARTIAL, [msg + "；属于常见调性检测歧义"], strength * 0.8
        return Verdict.CONTRADICTED, [msg], strength

    def _check_mode(self, c, f, st):
        claimed = normalize_mode(c.value) or normalize_mode(_mode_from_text(c.text))
        detected = normalize_mode(f.mode)
        if not detected or not claimed:
            return Verdict.UNVERIFIABLE, ["mode not comparable"], 0.0
        strength = _feature_conf(f.key_confidence)
        if claimed == detected:
            return Verdict.SUPPORTED, [f"mode {claimed} matches"], strength
        return Verdict.CONTRADICTED, [f"claimed {claimed} vs detected {detected}"], strength * 0.8

    def _check_duration(self, c, f, st):
        if not f.duration_s:
            return Verdict.UNVERIFIABLE, ["no detected duration"], 0.0
        from .parsing import parse_timestamp
        claimed = parse_timestamp(c.value)
        if claimed is None:
            return Verdict.UNVERIFIABLE, ["no duration value"], 0.0
        err = abs(claimed - f.duration_s)
        if err <= max(3.0, f.duration_s * self.cfg.duration_tolerance):
            return Verdict.SUPPORTED, [f"duration {claimed:.0f}s ≈ {f.duration_s:.0f}s"], 1.0
        return Verdict.CONTRADICTED, [f"duration {claimed:.0f}s vs {f.duration_s:.0f}s"], 1.0

    def _check_time_signature(self, c, f, st):
        a, b = parse_time_signature(c.value or c.text), parse_time_signature(f.time_signature)
        if not a or not b:
            return Verdict.UNVERIFIABLE, ["time signature not comparable"], 0.0
        rel = time_signature_relation(a, b)
        msg = f"claimed {a[0]}/{a[1]} vs detected {b[0]}/{b[1]} ({rel})"
        if rel == "same":
            return Verdict.SUPPORTED, [msg], 0.7
        if rel == "related":
            return Verdict.PARTIAL, [msg], 0.5
        return Verdict.CONTRADICTED, [msg], 0.6

    def _check_vocals(self, c, f, st):
        if f.vocal_probability is None:
            return Verdict.UNVERIFIABLE, ["no vocal detector output"], 0.0
        claimed = _truthy(c.value)
        if claimed is None:
            claimed = not any(w in c.text for w in ("无人声", "没有人声", "纯音乐", "器乐", "instrumental", "no vocal"))
        lo, hi = self.cfg.vocal_ambiguous
        p = f.vocal_probability
        if lo <= p <= hi:
            return Verdict.UNVERIFIABLE, [f"vocal detector ambiguous (p={p:.2f})"], 0.0
        detected = p > hi
        strength = abs(p - 0.5) * 2
        if claimed == detected:
            return Verdict.SUPPORTED, [f"vocals={claimed} matches detector p={p:.2f}"], strength
        return Verdict.CONTRADICTED, [f"vocals={claimed} but detector p={p:.2f}"], strength

    def _check_instrument(self, c, f, st):
        if not f.instrument_probs:
            return Verdict.UNVERIFIABLE, ["no instrument tagger output"], 0.0
        name = str(c.value or "").strip().lower()
        name = INSTRUMENT_SYNONYMS.get(name, name)
        probs = {k.lower(): v for k, v in f.instrument_probs.items()}
        p = probs.get(name)
        if p is None:  # 子串匹配：'electric guitar' ↔ 'guitar'
            hits = [v for k, v in probs.items() if name and (name in k or k in name)]
            p = max(hits) if hits else None
        if p is None:
            return Verdict.UNVERIFIABLE, [f"instrument '{name}' not in tagger vocabulary"], 0.0
        if p >= self.cfg.instrument_present:
            return Verdict.SUPPORTED, [f"{name}: tagger p={p:.2f}"], min(1.0, p)
        if p <= self.cfg.instrument_absent:
            return Verdict.CONTRADICTED, [f"{name}: tagger p={p:.2f}（几乎不存在）"], 0.6
        return Verdict.PARTIAL, [f"{name}: tagger p={p:.2f}（弱）"], 0.3

    def _check_event(self, c, f, st):
        if not st.ok or c.start_s is None:
            return Verdict.UNVERIFIABLE, ["no energy curve or no timestamp"], 0.0
        ev = str(c.value or "").strip().lower()
        if not ev:
            ev = next((w for w in LOUD_EVENTS | QUIET_EVENTS | RISE_EVENTS | FALL_EVENTS if w in c.text.lower()), "")
        w = self.cfg.event_window_s
        if ev in LOUD_EVENTS:
            # 在容差窗口内找最大的局部能量百分位
            pct = max(st.percentile_at(t) for t in _scan(c.start_s, w, st.hop))
            jump = max(st.jump_at(t) for t in _scan(c.start_s, w, st.hop))
            msg = f"'{ev}' @ {c.start_s:.1f}s: local energy pct={pct:.0%}, jump={jump:+.2f}"
            if pct >= 0.6 or (ev == "drop" and jump > 0.25):
                return Verdict.SUPPORTED, [msg], 0.7
            if pct <= 0.3:
                return Verdict.CONTRADICTED, [msg + "（此处能量偏低）"], 0.7
            return Verdict.PARTIAL, [msg], 0.4
        if ev in QUIET_EVENTS:
            pct = min(st.percentile_at(t) for t in _scan(c.start_s, w, st.hop))
            msg = f"'{ev}' @ {c.start_s:.1f}s: local energy pct={pct:.0%}"
            if pct <= 0.25:
                return Verdict.SUPPORTED, [msg], 0.7
            if pct >= 0.6:
                return Verdict.CONTRADICTED, [msg + "（此处并不安静）"], 0.7
            return Verdict.PARTIAL, [msg], 0.4
        if ev in RISE_EVENTS or ev in FALL_EVENTS:
            return self._check_dynamics(c, f, st, forced="crescendo" if ev in RISE_EVENTS else "decrescendo")
        return Verdict.UNVERIFIABLE, [f"event '{ev}' has no energy signature"], 0.0

    def _check_dynamics(self, c, f, st, forced: Optional[str] = None):
        if not st.ok or c.start_s is None:
            return Verdict.UNVERIFIABLE, ["no energy curve or no timestamp"], 0.0
        direction = forced or str(c.value or "").lower()
        if direction in RISE_EVENTS:
            direction = "crescendo"
        elif direction in FALL_EVENTS:
            direction = "decrescendo"
        end = c.end_s if c.end_s is not None and c.end_s > c.start_s + st.hop else c.start_s + 8.0
        slope = st.normalized_slope(c.start_s, end)
        msg = f"{direction} {c.start_s:.1f}–{end:.1f}s: normalized energy change {slope:+.2f}"
        if direction == "crescendo":
            v = Verdict.SUPPORTED if slope > 0.15 else Verdict.CONTRADICTED if slope < -0.15 else Verdict.PARTIAL
        elif direction == "decrescendo":
            v = Verdict.SUPPORTED if slope < -0.15 else Verdict.CONTRADICTED if slope > 0.15 else Verdict.PARTIAL
        elif direction in ("steady", "flat", "平稳"):
            v = Verdict.SUPPORTED if abs(slope) < 0.15 else Verdict.PARTIAL
        else:
            return Verdict.UNVERIFIABLE, [f"unknown dynamics '{direction}'"], 0.0
        return v, [msg], 0.6

    def _check_section(self, c, f, st):
        if not f.segments or c.start_s is None:
            return Verdict.UNVERIFIABLE, ["no segmentation or no timestamp"], 0.0
        if c.start_s <= self.cfg.section_boundary_tol_s:
            return Verdict.SUPPORTED, ["section starts at track start"], 0.4
        bounds = sorted({float(s.get("start", 0)) for s in f.segments} | {float(s.get("end", 0)) for s in f.segments})
        d = min(abs(b - c.start_s) for b in bounds)
        msg = f"nearest detected boundary {d:.1f}s from claimed {c.start_s:.1f}s"
        if d <= self.cfg.section_boundary_tol_s:
            return Verdict.SUPPORTED, [msg], 0.5
        if d <= self.cfg.section_boundary_max_s:
            return Verdict.PARTIAL, [msg], 0.3
        return Verdict.CONTRADICTED, [msg + "（附近没有段落边界）"], 0.4

    # ------------------------------------------------------------------
    def _ground_aesthetic(self, c: Claim, f, st: "_EnergyStats", oob: Optional[str]) -> VerifiedClaim:
        """审美评价：不判真假；grounding 衡量它是否指向真实存在的声音。"""
        if oob:
            return VerifiedClaim(c, Verdict.NOT_APPLICABLE, None, grounding=0.0,
                                 reasons=[oob, "审美评价引用了不存在的时间点"], check_strength=1.0)
        g, reasons = 0.2, []
        if c.start_s is not None:
            g += 0.3
            reasons.append("anchored to timestamp")
        if c.evidence and len(str(c.evidence).strip()) >= 4:
            g += 0.2
            reasons.append("cites auditory evidence")
        if st.ok and c.start_s is not None:
            text = f"{c.text} {c.evidence or ''}".lower()
            pct = st.percentile_at(c.start_s)
            hi = any(w in text for w in HIGH_ENERGY_WORDS)
            lo = any(w in text for w in LOW_ENERGY_WORDS)
            if hi and not lo:
                g += 0.3 if pct >= 0.5 else -0.2
                reasons.append(f"high-energy wording, local energy pct={pct:.0%}")
            elif lo and not hi:
                g += 0.3 if pct <= 0.5 else -0.2
                reasons.append(f"low-energy wording, local energy pct={pct:.0%}")
        return VerifiedClaim(c, Verdict.NOT_APPLICABLE, None, grounding=round(max(0.0, min(1.0, g)), 3),
                             reasons=reasons or ["subjective, not grounded"])


# ----------------------------------------------------------------------
class _EnergyStats:
    def __init__(self, rms: list[float], hop: float):
        self.rms, self.hop = rms, hop
        self.sorted = sorted(rms)
        self.ok = len(rms) >= 4 and hop > 0
        self.range = (self.sorted[-1] - self.sorted[0]) if self.ok else 0.0

    @classmethod
    def build(cls, f: ObjectiveFeatures) -> "_EnergyStats":
        if f.rms and f.rms_hop_s:
            return cls([float(x) for x in f.rms], float(f.rms_hop_s))
        return cls([], 0.0)

    def _idx(self, t: float) -> int:
        return max(0, min(len(self.rms) - 1, int(t / self.hop)))

    def _mean(self, t0: float, t1: float) -> float:
        i0, i1 = self._idx(t0), self._idx(t1)
        if i1 <= i0:
            return self.rms[i0]
        return statistics.fmean(self.rms[i0:i1 + 1])

    def percentile_at(self, t: float, half_window: float = 1.0) -> float:
        v = self._mean(t - half_window, t + half_window)
        import bisect
        return bisect.bisect_left(self.sorted, v) / max(1, len(self.sorted) - 1)

    def jump_at(self, t: float, span: float = 3.0) -> float:
        if not self.range:
            return 0.0
        return (self._mean(t, t + span) - self._mean(t - span, t)) / self.range

    def normalized_slope(self, t0: float, t1: float) -> float:
        if not self.range:
            return 0.0
        a = self._mean(t0, t0 + max(self.hop, (t1 - t0) * 0.25))
        b = self._mean(t1 - max(self.hop, (t1 - t0) * 0.25), t1)
        return (b - a) / self.range


def _scan(center: float, window: float, hop: float) -> list[float]:
    step = max(hop, 0.5)
    n = int(window / step)
    return [max(0.0, center + k * step) for k in range(-n, n + 1)]


def _feature_conf(v: Optional[float]) -> float:
    if v is None:
        return 0.7
    return max(0.2, min(1.0, float(v)))


def _truthy(v) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("true", "yes", "1", "有", "是", "present"):
        return True
    if s in ("false", "no", "0", "无", "否", "none", "absent", "instrumental"):
        return False
    return None


def _mode_from_text(t: str) -> Optional[str]:
    t = t.lower()
    if "minor" in t or "小调" in t:
        return "minor"
    if "major" in t or "大调" in t:
        return "major"
    return None


def _infer_attribute(c: Claim) -> Optional[str]:
    """模型没给 attribute 时，从文本里猜（只猜高置信模式）。"""
    if _BPM_RE.search(c.text):
        return "tempo"
    if _KEY_TEXT_RE.search(c.text):
        return "key"
    return None
