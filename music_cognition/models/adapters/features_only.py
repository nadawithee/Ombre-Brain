"""
最后一级降级：不调用任何模型，只把客观特征翻译成说法（kind=DETECTED）。

保证在所有外部模型都不可用时，Telegram 端仍能拿到"实际检测结果"，
并且明确告知这不是模型听感，也不包含审美评价。零成本、零网络。
"""

from __future__ import annotations

from ..errors import UnsupportedInput
from ..schema import AnalysisRequest, Claim, ClaimKind, ModelAnalysis
from .base import AudioModelAdapter, Capabilities, CostTier


class FeaturesOnlyAdapter(AudioModelAdapter):
    name = "features_only"
    model = "deterministic"
    reliability_prior = 0.9

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(
            supports_timestamps=True, native_audio=False, cost_tier=CostTier.LOCAL, supported_mime=(),
        )

    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis:
        f = request.features
        if f is None:
            raise UnsupportedInput("features_only 需要客观特征（features 线程输出）", adapter=self.name)
        claims: list[Claim] = []

        def add(text, attribute, value, start=None, end=None, conf=None):
            claims.append(Claim(text=text, kind=ClaimKind.DETECTED, attribute=attribute, value=value,
                                start_s=start, end_s=end, model_confidence=conf,
                                evidence=f"algorithmic ({f.source})"))

        if f.duration_s:
            add(f"时长约 {f.duration_s:.0f} 秒", "duration", round(f.duration_s, 2))
        if f.tempo_bpm:
            add(f"速度约 {f.tempo_bpm:.0f} BPM", "tempo", round(f.tempo_bpm, 1), conf=f.tempo_confidence)
        if f.key:
            mode = f" {f.mode}" if f.mode else ""
            add(f"调性检测为 {f.key}{mode}", "key", f"{f.key}{mode}", conf=f.key_confidence)
        if f.time_signature:
            add(f"拍号 {f.time_signature}", "time_signature", f.time_signature)
        if f.vocal_probability is not None:
            has = f.vocal_probability >= 0.5
            add("含人声" if has else "以器乐为主", "vocals", has,
                conf=abs(f.vocal_probability - 0.5) * 2)
        if f.rms and f.rms_hop_s:
            peak_i = max(range(len(f.rms)), key=lambda i: f.rms[i])
            t = peak_i * f.rms_hop_s
            add(f"能量最高点约在 {int(t // 60):02d}:{int(t % 60):02d}", "event", "loud", start=t, end=t + f.rms_hop_s)
        for seg in f.segments or []:
            label = seg.get("label", "section")
            add(f"段落 {label}", "section", label, start=seg.get("start"), end=seg.get("end"))
        return ModelAnalysis(
            provider=self.name, model=self.model, claims=claims,
            summary="仅客观检测结果（音频理解模型不可用，未包含模型听感与审美评价）",
            warnings=["degraded_to_features_only"],
        )
