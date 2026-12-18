"""
Inference + subjective layers.
推断层与主观层。

* ``apply_rules`` turns detected findings into *inferred* findings with
  transparent, versioned rules. Each inference cites the detected ids it
  rests on and lists alternative explanations.
* ``InferenceProvider`` is the plug-in point for an audio-understanding model
  (thread 3). Its claims are validated against the measurements before they
  are admitted; contradictions are flagged and their confidence is capped.
* ``SubjectiveJudge`` is the plug-in point for the aesthetic system
  (thread 4). This module never writes subjective findings by itself.

Swapping the model or judge only replaces rows whose ``source`` matches it;
detected rows and features stay valid (see store.py).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Protocol, runtime_checkable

from .compare import fmt_time
from .schema import ComparisonReport, Finding, TimeSpan

RULES_SOURCE = "rules/v1"


class _Ids:
    def __init__(self, report: ComparisonReport, prefix: str):
        self.prefix = prefix
        self.n = sum(1 for f in report.findings if f.id.startswith(prefix))

    def __call__(self) -> str:
        self.n += 1
        return f"{self.prefix}{self.n}"


def _v(report: ComparisonReport, fid: Optional[str]) -> Any:
    f = report.get(fid) if fid else None
    return f.value if f else None


def apply_rules(report: ComparisonReport) -> list[Finding]:
    ids = report.params.get("_ids", {})
    nid = _Ids(report, "I")
    out: list[Finding] = []
    quality = (_v(report, ids.get("quality")) or {}).get("quality", 0.0)

    if quality < 0.4:
        out.append(Finding(
            nid(), "inferred", "identity.uncertain",
            "两段录音的和声内容匹配度低：可能不是同一作品，或录音质量/编配差异极大；以下推断可信度下降",
            confidence=1.0 - quality, evidence=[ids["quality"]], source=RULES_SOURCE,
            alternatives=["同一作品但改编幅度很大（例如器乐改编、爵士再诠释）",
                          "录音含大量噪声或非音乐段落（掌声、讲话）"]))
    q_scale = max(0.2, min(1.0, quality / 0.7))

    # --- tempo ------------------------------------------------------------
    tempo = _v(report, ids.get("tempo")) or {}
    ratio = tempo.get("ratio", 1.0)
    agree = tempo.get("direction_agreement", 0.0)
    if abs(ratio - 1.0) >= 0.03:
        faster = ratio > 1
        out.append(Finding(
            nid(), "inferred", "tempo.overall",
            f"对比版本整体演奏得{'更快' if faster else '更慢'}，约 {abs(ratio - 1) * 100:.0f}%",
            confidence=round(min(1.0, agree) * q_scale, 3), evidence=[ids["tempo"]],
            source=RULES_SOURCE,
            alternatives=["录音被整体变速（转录/采样率错误）——若同时出现音高偏移需重点怀疑"]))

    # --- duration decomposition -------------------------------------------------
    dur = _v(report, ids.get("duration")) or {}
    gap_ids = ids.get("gaps", [])
    removed = sum((_v(report, g) or {}).get("length_s", 0.0)
                  for g in gap_ids if report.get(g).kind == "structure.ref_only")
    added = sum((_v(report, g) or {}).get("length_s", 0.0)
                for g in gap_ids if report.get(g).kind == "structure.cand_only")
    diff = dur.get("diff_s", 0.0)
    if abs(diff) > 2.0:
        structural = added - removed
        main = "结构差异（段落增删）" if abs(structural) > 0.5 * abs(diff) else "速度差异"
        out.append(Finding(
            nid(), "inferred", "duration.explanation",
            f"时长相差 {diff:+.1f} 秒，主要来自{main}（结构增删合计 {structural:+.1f} 秒）",
            confidence=round(0.8 * q_scale, 3), evidence=[ids["duration"], ids["tempo"], *gap_ids],
            source=RULES_SOURCE,
            alternatives=["前后静音/掌声长度不同也会影响总时长"]))

    # --- structure ------------------------------------------------------------------
    for g in gap_ids:
        f = report.get(g)
        span = f.span
        if f.kind == "structure.ref_only":
            text = (f"对比版本可能省略了参考版本 {fmt_time(span.ref_start_s)}–{fmt_time(span.ref_end_s)} 的段落"
                    "（例如不演奏反复、删节或剪辑）")
            alts = ["该段在对比版本中被大幅改编，和声已无法匹配", "参考版本此处为独奏华彩/即兴，对比版本未采用"]
        else:
            text = (f"对比版本在 {fmt_time(span.cand_start_s)}–{fmt_time(span.cand_end_s)} 加入了参考版本没有的内容"
                    "（例如演奏反复、华彩段、前奏/尾奏或掌声）")
            alts = ["开头/结尾的非音乐声音（调音、掌声、讲话）", "该段在参考版本中被大幅改编"]
        edge = (span.ref_start_s or 0) < 1.0 or (span.cand_start_s or 0) < 1.0 \
            or abs((span.ref_end_s or 0) - report.reference.duration_s) < 1.0 \
            or abs((span.cand_end_s or 0) - report.candidate.duration_s) < 1.0
        conf = (f.confidence or 0.5) * (0.6 if edge else 1.0)
        out.append(Finding(
            nid(), "inferred", "structure.interpretation", text, span=span,
            confidence=round(conf, 3), evidence=[g, ids["quality"]], source=RULES_SOURCE,
            alternatives=alts + (["位于录音首尾，可能只是静音或掌声长度不同"] if edge else [])))

    # --- local tempo shaping ----------------------------------------------------------
    for lid in ids.get("local", []):
        f = report.get(lid)
        dev = f.value["deviation_from_global"]
        word = "放慢（如渐慢、延长、呼吸）" if dev < 1 else "推进（如渐快、紧凑处理）"
        out.append(Finding(
            nid(), "inferred", "tempo.local_shaping",
            f"在参考 {fmt_time(f.span.ref_start_s)}–{fmt_time(f.span.ref_end_s)} 处，两版本的速度处理不同："
            f"相对参考版本而言，对比版本在这里更明显地{word}",
            span=f.span, confidence=round(0.6 * q_scale, 3), evidence=[lid, ids["tempo"]],
            source=RULES_SOURCE,
            alternatives=["也可能是参考版本在此处做了相反方向的处理——速度比只能说明两者的相对关系",
                          "对齐在该处不稳定（重复音型、持续音）"]))

    # --- pitch ---------------------------------------------------------------------------
    tr = _v(report, ids.get("transposition")) or {}
    semis, offset = tr.get("semitones", 0), tr.get("total_offset_cents", 0.0)
    tr_conf = report.get(ids["transposition"]).confidence or 0.0
    tuning = _v(report, ids.get("tuning")) or {}
    tun_conf = report.get(ids["tuning"]).confidence or 0.0
    if semis != 0 and abs(abs(offset) - 100) < 25:
        a4 = 440 * 2 ** (((tuning.get("ref_cents", 0.0)) + offset) / 1200)
        out.append(Finding(
            nid(), "inferred", "pitch.historical_or_transposed",
            f"对比版本整体音高偏移约 {offset:+.0f} 音分：可能使用了不同的音高基准（A4≈{a4:.0f} Hz，"
            "如巴洛克音高 415 Hz），也可能是移调一个半音",
            confidence=round(0.6 * min(1.0, tr_conf + 0.3), 3),
            evidence=[ids["transposition"], ids["tuning"]], source=RULES_SOURCE,
            alternatives=["录音被变速播放（此时速度也会同比例改变）"]))
    elif semis != 0:
        out.append(Finding(
            nid(), "inferred", "pitch.transposed",
            f"对比版本可能为移调演奏（{semis:+d} 个半音）",
            confidence=round(tr_conf * q_scale, 3), evidence=[ids["transposition"]],
            source=RULES_SOURCE,
            alternatives=["调式/和声改编导致音高类分布变化，而非整体移调"]))
    elif abs(tuning.get("diff_cents", 0.0)) >= 15:
        out.append(Finding(
            nid(), "inferred", "pitch.tuning_reference",
            f"两版本的调音基准不同（相差约 {tuning['diff_cents']:+.0f} 音分）",
            confidence=round(tun_conf, 3), evidence=[ids["tuning"]], source=RULES_SOURCE,
            alternatives=["录音或转制过程中轻微变速", "乐器（如钢琴）本身调律偏差"]))
    if (abs(offset) >= 15 and abs(ratio - 1.0) >= 0.01
            and abs(math.log2(ratio) * 1200 - offset) < 30):
        out.append(Finding(
            nid(), "inferred", "transfer.speed_change",
            "音高偏移与速度变化方向、幅度一致，提示录音可能被整体变速（转录或播放速度误差），而非演奏差异",
            confidence=0.5, evidence=[ids["tempo"], ids["transposition"], ids["tuning"]],
            source=RULES_SOURCE, alternatives=["巧合：演奏者恰好同时改变了速度和音高"]))

    # --- level / dynamics --------------------------------------------------------------------
    level = _v(report, ids.get("level")) or {}
    if abs(level.get("diff_db", 0.0)) >= 3:
        out.append(Finding(
            nid(), "inferred", "level.production",
            f"对比版本整体响度{'更高' if level['diff_db'] > 0 else '更低'}（{level['diff_db']:+.1f} dB），"
            "这更可能反映录音与母带处理，而不是演奏者的力度选择",
            confidence=0.7, evidence=[ids["level"]], source=RULES_SOURCE,
            alternatives=["演奏整体力度确实不同（只有在相同录音条件下才能判断）"]))
    rng = _v(report, ids.get("range")) or {}
    if abs(rng.get("diff_db", 0.0)) >= 4:
        more = rng["diff_db"] > 0
        out.append(Finding(
            nid(), "inferred", "dynamics.contrast",
            f"对比版本的强弱对比{'更大' if more else '更小'}（动态范围 {rng['diff_db']:+.1f} dB）",
            confidence=0.55, evidence=[ids["range"]], source=RULES_SOURCE,
            alternatives=["母带压缩程度不同" if more else "对比版本经过更重的动态压缩",
                          "录音环境噪声抬高了弱音段电平"]))
    dc = (_v(report, ids.get("dyn_corr")) or {}).get("pearson_r", float("nan"))
    if not math.isnan(dc) and dc < 0.5:
        out.append(Finding(
            nid(), "inferred", "dynamics.shaping",
            f"两版本的力度起伏走向明显不同（相关 {dc:.2f}），提示乐句强弱处理的诠释差异",
            confidence=round(0.6 * q_scale, 3), evidence=[ids["dyn_corr"], ids["quality"]],
            source=RULES_SOURCE,
            alternatives=["编配/乐器不同导致响度分布不同", "对齐误差"]))

    # --- timbre -------------------------------------------------------------------------------
    cent = _v(report, ids.get("centroid")) or {}
    cr = cent.get("ratio", 1.0)
    if cr >= 1.15 or cr <= 1 / 1.15:
        out.append(Finding(
            nid(), "inferred", "timbre.brightness",
            f"对比版本音色{'更明亮' if cr > 1 else '更暗/更温暖'}（频谱质心比 {cr:.2f}）",
            confidence=0.5, evidence=[ids["centroid"]], source=RULES_SOURCE,
            alternatives=["乐器或琴型不同", "话筒距离与位置不同", "均衡/母带处理", "录音年代与介质（老录音高频衰减）"]))

    # --- density ---------------------------------------------------------------------------------
    on = _v(report, ids.get("onsets")) or {}
    nr = on.get("tempo_normalised_ratio", 1.0)
    if nr >= 1.3 or nr <= 1 / 1.3:
        out.append(Finding(
            nid(), "inferred", "articulation.density",
            f"扣除速度差异后，对比版本的起音{'更密集' if nr > 1 else '更稀疏'}（比值 {nr:.2f}）："
            f"{'可能加入了装饰音、更清晰的断奏或更丰富的织体' if nr > 1 else '可能更连贯（连奏）或织体更简化'}",
            confidence=0.4, evidence=[ids["onsets"], ids["tempo"]], source=RULES_SOURCE,
            alternatives=["起音检测对混响和录音清晰度敏感"]))

    report.findings.extend(out)
    return out


# ---------------------------------------------------------------------------
# Model provider (thread 3 plugs in here)
# ---------------------------------------------------------------------------

@runtime_checkable
class InferenceProvider(Protocol):
    """An audio-understanding model that compares two performances.

    ``infer`` receives the paths/ids and a compact summary of the detected
    layer, and returns a list of claim dicts:

        {"dimension": "tempo|dynamics|level|pitch|timbre|structure|articulation|other",
         "direction": "faster|slower|louder|softer|higher|lower|brighter|darker|more|less" (optional),
         "statement": "...", "confidence": 0..1,
         "ref_start_s"/"ref_end_s"/"cand_start_s"/"cand_end_s": optional timestamps (evidence)}
    """

    source_id: str

    def infer(self, ref_path: Optional[str], cand_path: Optional[str],
              detected_summary: dict) -> list[dict]: ...


_DIRECTION_CHECK = {
    # dimension -> (detected kind, value getter, positive direction words, negative words)
    "tempo": ("tempo.global_ratio", lambda v: v["ratio"] - 1.0, {"faster"}, {"slower"}),
    "level": ("level.median_db", lambda v: v["diff_db"], {"louder"}, {"softer"}),
    "dynamics": ("dynamics.range", lambda v: v["diff_db"], {"more"}, {"less"}),
    "pitch": ("pitch.transposition", lambda v: v["total_offset_cents"], {"higher"}, {"lower"}),
    "timbre": ("timbre.centroid", lambda v: v["ratio"] - 1.0, {"brighter"}, {"darker"}),
}
_DEADBAND = {"tempo": 0.02, "level": 1.0, "dynamics": 2.0, "pitch": 10.0, "timbre": 0.05}


def detected_summary(report: ComparisonReport) -> dict:
    return {
        "reference": {"id": report.reference.recording_id, "duration_s": report.reference.duration_s},
        "candidate": {"id": report.candidate.recording_id, "duration_s": report.candidate.duration_s},
        "detected": [{"id": f.id, "kind": f.kind, "label": f.label, "value": f.value}
                     for f in report.layer("detected")],
    }


def validate_claims(report: ComparisonReport, claims: Iterable[dict], source_id: str) -> list[Finding]:
    """Admit model claims into the inferred layer with hallucination checks."""
    nid = _Ids(report, "M")
    out: list[Finding] = []
    for c in claims:
        flags: list[str] = []
        dim = str(c.get("dimension", "other"))
        direction = c.get("direction")
        conf = float(c.get("confidence", 0.5) or 0.0)
        conf = min(max(conf, 0.0), 1.0)
        evidence: list[str] = []

        span = TimeSpan(*(c.get(k) for k in ("ref_start_s", "ref_end_s", "cand_start_s", "cand_end_s")))
        for key, lim in (("ref_start_s", report.reference.duration_s), ("ref_end_s", report.reference.duration_s),
                         ("cand_start_s", report.candidate.duration_s), ("cand_end_s", report.candidate.duration_s)):
            t = getattr(span, key)
            if t is not None and not (-0.5 <= float(t) <= lim + 0.5):
                flags.append("timestamp_out_of_range")
        if span.is_empty():
            flags.append("no_timestamp")

        if dim in _DIRECTION_CHECK:
            kind, getter, pos, neg = _DIRECTION_CHECK[dim]
            det = report.by_kind(kind)
            if det is not None:
                evidence.append(det.id)
                if direction:
                    measured = getter(det.value)
                    if abs(measured) <= _DEADBAND[dim]:
                        if direction in pos | neg:
                            flags.append("measurement_shows_no_clear_difference")
                    elif (measured > 0 and direction in neg) or (measured < 0 and direction in pos):
                        flags.append("contradicts_measurement")
        elif dim == "structure":
            gaps = [f for f in report.layer("detected") if f.kind.startswith("structure.")]
            evidence.extend(g.id for g in gaps)
            if not gaps:
                flags.append("unverified_no_structural_gap_detected")
        else:
            flags.append("unverifiable_by_measurement")

        if "contradicts_measurement" in flags or "timestamp_out_of_range" in flags:
            conf = min(conf, 0.15)
        elif "measurement_shows_no_clear_difference" in flags:
            conf = min(conf, 0.35)
        elif "unverifiable_by_measurement" in flags or "no_timestamp" in flags:
            conf = min(conf, 0.6)

        f = Finding(nid(), "inferred", f"model.{dim}", str(c.get("statement", "")).strip(),
                    value={"direction": direction, "raw_confidence": c.get("confidence")},
                    confidence=round(conf, 3), span=span, source=source_id, evidence=evidence)
        f.flags.extend(fl for fl in flags if fl not in f.flags)
        out.append(f)
    report.findings.extend(out)
    return out


def run_provider(report: ComparisonReport, provider: InferenceProvider,
                 ref_path: Optional[str] = None, cand_path: Optional[str] = None) -> list[Finding]:
    claims = provider.infer(ref_path, cand_path, detected_summary(report))
    return validate_claims(report, claims, provider.source_id)


# ---------------------------------------------------------------------------
# Subjective judge (thread 4 plugs in here)
# ---------------------------------------------------------------------------

@runtime_checkable
class SubjectiveJudge(Protocol):
    """The aesthetic system. Returns opinions, clearly attributed:

        {"statement": "...", "preference": "ref|cand|none" (optional),
         "confidence": 0..1 (how settled the judge's opinion is),
         "based_on": ["D3", "I2", ...] (optional ids it reacted to)}
    """

    source_id: str   # e.g. "judge:ombre-aesthetic/2026-12"

    def judge(self, report_dict: dict) -> list[dict]: ...


def run_judge(report: ComparisonReport, judge: SubjectiveJudge) -> list[Finding]:
    nid = _Ids(report, "S")
    out = []
    for o in judge.judge(report.to_dict()):
        known = {f.id for f in report.findings}
        based = [i for i in o.get("based_on", []) if i in known]
        conf = o.get("confidence")
        out.append(Finding(
            nid(), "subjective", "aesthetic.opinion", str(o.get("statement", "")).strip(),
            value={"preference": o.get("preference")},
            confidence=None if conf is None else min(max(float(conf), 0.0), 1.0),
            source=judge.source_id, evidence=based))
    report.findings.extend(out)
    return out
