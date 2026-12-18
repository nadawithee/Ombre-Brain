"""AestheticEngine: forms, stores and evolves an independent musical taste.

Design rules (see docs/music_cognition/AESTHETICS.md):

1. Blind-first. ``evaluate`` never reads user feedback. The judgment is
   stored before any user reaction can be attached to it.
2. Separate channels. User feedback lives in its own table and can only
   move taste through ``reflect``, with a per-cycle step cap, a lifetime
   drift budget, and an echo guard that pauses the user channel when the
   engine has started to simply agree with the user.
3. Own evolution. Taste also changes from the engine's own experience:
   habituation (preferred complexity follows what it has heard, plus an
   exploration bias) and self-consistency (values that actually
   discriminate between pieces gain weight; flat ones fade).
4. Personality anchor. Every weight is pulled gently back toward its prior
   and clamped to a band around it, so the system evolves but does not
   dissolve.
5. Model independence. Only canonical descriptors are used. Changing the
   audio model changes adapters, never this file or the database.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from .descriptors import LAYER_LABEL_ZH, Layer, Observation, consolidate
from .store import AestheticStore
from .values import AESTHETIC_VALUES, complexity_of


@dataclass
class EngineConfig:
    # habituation
    exposure_lr: float = 0.04
    exploration_bias: float = 0.06          # optimum sits slightly above what was heard
    complexity_bounds: tuple[float, float] = (0.25, 0.85)
    novelty_neighbors: int = 5
    # reflection
    reflect_window: int = 60                # recent judgments used for self-consistency
    self_lr: float = 0.05
    anchor_pull: float = 0.05
    max_step: float = 0.08                  # max change of one weight per reflection
    weight_band: tuple[float, float] = (0.4, 2.0)  # weight / prior bounds
    # user channel
    user_lr: float = 0.06
    user_max_step: float = 0.03
    min_feedback: int = 5
    user_drift_budget: float = 0.6          # lifetime sum |user-driven change|
    echo_agreement: float = 0.85            # agreement rate that triggers echo guard
    agreement_tolerance: float = 0.15

    def to_dict(self) -> dict:
        return asdict(self)


DEFAULT_PARAMS = {
    "optimal_complexity": 0.55,
    "complexity_tolerance": 0.18,
    "optimal_novelty": 0.45,
    "user_drift_used": 0.0,
}

STANCES = [  # (min score, key, zh)
    (0.78, "cherish", "非常喜欢"),
    (0.62, "appreciate", "欣赏"),
    (0.45, "neutral", "中立"),
    (0.32, "reserved", "有保留"),
    (0.0, "dislike", "不喜欢"),
]


def stance_for(score: float) -> tuple[str, str]:
    for lo, key, zh in STANCES:
        if score >= lo:
            return key, zh
    return STANCES[-1][1], STANCES[-1][2]


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class AestheticEngine:
    def __init__(self, db_path: str | Path = ":memory:", config: Optional[EngineConfig] = None) -> None:
        self.cfg = config or EngineConfig()
        self.store = AestheticStore(db_path)
        self.store.init_values({k: v[2] for k, v in AESTHETIC_VALUES.items()})
        self.store.init_params(DEFAULT_PARAMS)
        if self.store.current_version() == 0:
            self.store.add_version("init", self._state(), {})

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------ input
    def ingest(self, track_id: str, observations: Iterable[Observation],
               title: str = "", artist: str = "", external_ref: str = "") -> dict[str, Any]:
        """Store evidence for a track and update per-source trust.

        Inferred values that contradict detected facts on the same descriptor
        lower the trust of that model source for all future tracks.
        """
        obs = list(observations)
        self.store.ensure_track(track_id, title, artist, external_ref)
        self.store.add_observations(track_id, obs)

        all_obs = self.store.get_observations(track_id)
        detected: dict[str, list[float]] = {}
        for o in all_obs:
            if o.layer is Layer.DETECTED:
                detected.setdefault(o.descriptor, []).append(o.value)
        per_source: dict[str, list[int]] = {}
        conflicts_out = []
        for o in obs:
            if o.layer is Layer.INFERRED and o.descriptor in detected:
                ref = statistics.fmean(detected[o.descriptor])
                bad = abs(o.value - ref) > 0.35
                stats = per_source.setdefault(o.source, [0, 0])
                stats[0] += 1
                stats[1] += int(bad)
                if bad:
                    conflicts_out.append({
                        "descriptor": o.descriptor, "source": o.source,
                        "inferred": round(o.value, 3), "detected": round(ref, 3),
                    })
        trust = {s: self.store.update_source_trust(s, c, k) for s, (c, k) in per_source.items()}
        return {"stored": len(obs), "conflicts": conflicts_out, "source_trust": trust}

    # --------------------------------------------------------------- evaluate
    def evaluate(self, track_id: str, record_exposure: bool = True) -> dict[str, Any]:
        """Form the engine's own subjective judgment of a track.

        Does not read user feedback (blind-first).
        """
        obs = self.store.get_observations(track_id)
        if not obs:
            raise ValueError(f"no observations for track {track_id!r}")
        trust = self.store.get_source_trust()
        cons = consolidate(obs, trust)
        params = dict(self.store.get_params())
        vec = {k: v["value"] for k, v in cons.items()}
        params["novelty"] = self._novelty(vec, track_id)
        weights = self.store.get_values()

        value_scores: dict[str, dict[str, Any]] = {}
        num = den = 0.0
        cov_acc = 0.0
        for name, (zh, fn, _prior) in AESTHETIC_VALUES.items():
            r = fn(cons, params)
            w = weights[name]["weight"]
            eff = w * r.coverage
            num += r.score * eff
            den += eff
            cov_acc += r.coverage * w
            value_scores[name] = {
                "label": zh, "score": round(r.score, 4), "coverage": round(r.coverage, 4),
                "weight": round(w, 4),
                "drivers": [(d, round(c, 4)) for d, c in r.drivers],
            }
        score = num / den if den else 0.5
        coverage = cov_acc / sum(v["weight"] for v in weights.values())
        n_conf = sum(1 for v in cons.values() if v["conflict"])
        evid_strength = statistics.fmean(v["weight"] for v in cons.values())
        confidence = _clamp(coverage * evid_strength * (1 - 0.15 * n_conf), 0.0, 1.0)
        stance, stance_zh = stance_for(score)

        reasons = self._reasons(value_scores, cons)
        evidence = {
            k: {"value": round(v["value"], 4), "weight": round(v["weight"], 4),
                "layers": v["layers"], "conflict": v["conflict"]}
            for k, v in cons.items()
        }
        version = self.store.current_version()
        judgment = {
            "track_id": track_id,
            "taste_version": version,
            "score": round(score, 4),
            "stance": stance,
            "confidence": round(confidence, 4),
            "value_scores": value_scores,
            "reasons": reasons,
            "evidence": evidence,
        }
        jid = self.store.add_judgment(judgment)

        if record_exposure:
            self._habituate(track_id, vec, cons)

        return {
            "judgment_id": jid,
            "track": self.store.get_track(track_id),
            "layers": self._layered(cons),
            "subjective": {
                "label": LAYER_LABEL_ZH[Layer.SUBJECTIVE],
                "score": judgment["score"],
                "stance": stance,
                "stance_zh": stance_zh,
                "confidence": judgment["confidence"],
                "taste_version": version,
                "value_scores": value_scores,
                "reasons": reasons,
                "novelty": None if params["novelty"] is None else round(params["novelty"], 4),
                "times_heard_before": self.store.exposure_count(track_id) - (1 if record_exposure else 0),
            },
            "warnings": [
                f"{k}: 检测值与模型推断不一致" for k, v in cons.items() if v["conflict"]
            ],
        }

    def _novelty(self, vec: dict[str, float], track_id: str) -> Optional[float]:
        past = self.store.recent_exposures(exclude_track=track_id)
        if not past or not vec:
            return None
        dists = []
        for p in past:
            shared = [k for k in vec if k in p]
            if shared:
                dists.append(math.sqrt(sum((vec[k] - p[k]) ** 2 for k in shared) / len(shared)))
        if not dists:
            return None
        dists.sort()
        k = dists[: self.cfg.novelty_neighbors]
        # RMS distance in [0,1] space rarely exceeds ~0.5; rescale.
        return _clamp(statistics.fmean(k) * 2.0, 0.0, 1.0)

    def _habituate(self, track_id: str, vec: dict[str, float], cons: dict) -> None:
        self.store.add_exposure(track_id, vec)
        cx, cov, _ = complexity_of(cons)
        if cx is not None:
            p = self.store.get_params()
            opt = p["optimal_complexity"]
            target = cx + self.cfg.exploration_bias
            lo, hi = self.cfg.complexity_bounds
            new = _clamp(opt + self.cfg.exposure_lr * cov * (target - opt), lo, hi)
            self.store.set_param("optimal_complexity", new)
        self.store.commit()

    @staticmethod
    def _reasons(value_scores: dict, cons: dict) -> list[dict[str, Any]]:
        ranked = sorted(
            (v for v in value_scores.items() if v[1]["coverage"] > 0),
            key=lambda kv: (kv[1]["score"] - 0.5) * kv[1]["weight"] * kv[1]["coverage"],
        )
        pros = [kv for kv in ranked[::-1] if kv[1]["score"] >= 0.5][:2]
        cons_ = [kv for kv in ranked if kv[1]["score"] < 0.5][:1]
        picks = pros + cons_  # two strongest pros, one strongest con (if any)
        out, seen = [], set()
        for name, vs in picks:
            if name in seen:
                continue
            seen.add(name)
            cites = []
            for d, _c in sorted(vs["drivers"], key=lambda x: -abs(x[1]))[:3]:
                if d not in cons:
                    continue
                for o in cons[d]["evidence"][:3]:
                    cites.append({
                        "descriptor": d, "value": round(o.value, 3), "layer": o.layer.value,
                        "source": o.source, "confidence": o.confidence,
                        "t_start": o.t_start, "t_end": o.t_end, "note": o.note,
                    })
            out.append({
                "value": name, "label": vs["label"], "score": vs["score"],
                "polarity": "positive" if vs["score"] >= 0.5 else "negative",
                "evidence": cites,
            })
        return out

    @staticmethod
    def _layered(cons: dict) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {"detected": [], "inferred": []}
        for d, v in cons.items():
            for o in v["evidence"]:
                out[o.layer.value].append({
                    "descriptor": d, "value": round(o.value, 3), "source": o.source,
                    "source_version": o.source_version, "confidence": o.confidence,
                    "t_start": o.t_start, "t_end": o.t_end, "note": o.note,
                })
        return out

    # --------------------------------------------------------------- feedback
    def record_feedback(self, track_id: str, rating: float, comment: str = "", user_id: str = "") -> int:
        """Store a user reaction in its own channel. Does not change taste now."""
        rating = float(rating)
        if not 0.0 <= rating <= 1.0:
            raise ValueError("rating must be in [0,1]")
        j = self.store.latest_judgment(track_id)
        return self.store.add_feedback(track_id, j["id"] if j else None, rating, comment, user_id)

    # ---------------------------------------------------------------- reflect
    def reflect(self, reason: str = "scheduled") -> dict[str, Any]:
        """One evolution cycle. Writes a new taste version and returns a report."""
        cfg = self.cfg
        values = self.store.get_values()
        params = self.store.get_params()
        report: dict[str, Any] = {"reason": reason, "self": {}, "user": {}, "changes": {}}

        # 1) self-consistency: discriminative values gain weight
        recent = self.store.recent_judgments(cfg.reflect_window)
        self_delta = {k: 0.0 for k in values}
        if len(recent) >= 3:
            spreads = {}
            for k in values:
                xs = [j["value_scores"][k]["score"] for j in recent
                      if k in j["value_scores"] and j["value_scores"][k]["coverage"] > 0]
                spreads[k] = statistics.pstdev(xs) if len(xs) >= 3 else None
            known = [s for s in spreads.values() if s is not None]
            mean_spread = statistics.fmean(known) if known else 0.0
            if mean_spread > 1e-6:
                for k, s in spreads.items():
                    if s is not None:
                        self_delta[k] = cfg.self_lr * _clamp(s / mean_spread - 1.0, -1.0, 1.0)
            report["self"] = {"judgments": len(recent),
                              "spread": {k: (round(v, 4) if v is not None else None) for k, v in spreads.items()}}

        # 2) user channel: bounded, budgeted, echo-guarded
        fb = self.store.feedback_with_judgments(only_unconsumed=True)
        user_delta = {k: 0.0 for k in values}
        if len(fb) >= cfg.min_feedback:
            ratings = [f["rating"] for f in fb]
            agree = statistics.fmean(
                1.0 if abs(f["score"] - f["rating"]) <= cfg.agreement_tolerance else 0.0 for f in fb)
            echo = agree >= cfg.echo_agreement
            budget_left = max(0.0, cfg.user_drift_budget - params["user_drift_used"])
            corrs = {}
            for k in values:
                xs = [f["value_scores"].get(k, {}).get("score", 0.5) for f in fb]
                corrs[k] = _pearson(xs, ratings)
                if not echo:
                    user_delta[k] = _clamp(cfg.user_lr * corrs[k], -cfg.user_max_step, cfg.user_max_step)
            # budget: only movement *away* from the prior consumes it
            def away(k: str) -> bool:
                off = values[k]["weight"] - values[k]["prior_weight"]
                return off * user_delta[k] > 0 or (off == 0 and user_delta[k] != 0)

            away_total = sum(abs(user_delta[k]) for k in values if away(k))
            scale = 1.0 if away_total <= budget_left else budget_left / away_total
            for k in values:
                if away(k):
                    user_delta[k] *= scale
            used = sum(abs(user_delta[k]) for k in values if away(k))
            self.store.set_param("user_drift_used", params["user_drift_used"] + used)
            self.store.mark_feedback_consumed([f["fid"] for f in fb])
            report["user"] = {
                "feedback_used": len(fb), "agreement_rate": round(agree, 4), "echo_guard": echo,
                "budget_left": round(budget_left - used, 4), "budget_scale": round(scale, 4),
                "correlations": {k: round(v, 4) for k, v in corrs.items()},
            }
        else:
            report["user"] = {"feedback_used": 0, "pending": len(fb),
                              "note": f"需要至少 {cfg.min_feedback} 条未使用反馈"}

        # 3) combine, anchor, clamp, apply
        lo_b, hi_b = cfg.weight_band
        for k, v in values.items():
            w, prior = v["weight"], v["prior_weight"]
            delta = self_delta[k] + user_delta[k] + cfg.anchor_pull * (prior - w)
            delta = _clamp(delta, -cfg.max_step, cfg.max_step)
            new_w = _clamp(w + delta, prior * lo_b, prior * hi_b)
            if abs(new_w - w) > 1e-9:
                self.store.set_value_weight(k, new_w)
            report["changes"][k] = {
                "from": round(w, 4), "to": round(new_w, 4),
                "self": round(self_delta[k], 4), "user": round(user_delta[k], 4),
            }
        self.store.commit()
        version = self.store.add_version(reason, self._state(), report)
        report["version"] = version
        return report

    # ---------------------------------------------------------------- inspect
    def _state(self) -> dict[str, Any]:
        return {"values": self.store.get_values(), "params": self.store.get_params(),
                "config": self.cfg.to_dict()}

    def taste_profile(self) -> dict[str, Any]:
        values = self.store.get_values()
        all_fb = self.store.feedback_with_judgments(only_unconsumed=False)
        independence = None
        if len(all_fb) >= 3:
            r = _pearson([f["score"] for f in all_fb], [f["rating"] for f in all_fb])
            independence = round(1.0 - max(0.0, r), 4)
        total = sum(v["weight"] for v in values.values())
        return {
            "label": LAYER_LABEL_ZH[Layer.SUBJECTIVE],
            "version": self.store.current_version(),
            "values": {
                k: {"label": AESTHETIC_VALUES[k][0], "weight": round(v["weight"], 4),
                    "share": round(v["weight"] / total, 4), "prior": v["prior_weight"]}
                for k, v in sorted(values.items(), key=lambda kv: -kv[1]["weight"])
            },
            "params": {k: round(v, 4) for k, v in self.store.get_params().items()},
            "source_trust": self.store.get_source_trust(),
            "feedback_total": len(all_fb),
            "independence_index": independence,
        }

    def versions(self) -> list[dict]:
        return self.store.list_versions()

    def rollback(self, version: int) -> int:
        """Restore weights and params of an earlier version (as a new version)."""
        v = self.store.get_version(version)
        if v is None:
            raise ValueError(f"unknown taste version {version}")
        for name, d in v["state"]["values"].items():
            self.store.set_value_weight(name, d["weight"])
        for name, val in v["state"]["params"].items():
            self.store.set_param(name, val)
        self.store.commit()
        return self.store.add_version(f"rollback to v{version}", self._state(), {})
