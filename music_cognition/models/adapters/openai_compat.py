"""
OpenAI 兼容的音频输入适配器（chat.completions + input_audio）。

可接 gpt-4o-audio 系列、通义 Qwen-Omni（DashScope 兼容模式）、本地 vLLM 部署的 Qwen2-Audio 等。
默认 cost_tier=PAID，即在未显式允许付费时**不会被调用**。
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Optional

import httpx

from ..errors import AdapterTimeout, InvalidResponse, NotConfigured, Unavailable, UnsupportedInput
from ..parsing import parse_model_output
from ..prompts import SYSTEM_PROMPT, build_user_prompt
from ..schema import AnalysisRequest, ModelAnalysis
from ._http import raise_for_status
from .base import AudioModelAdapter, Capabilities, CostTier

_FORMATS = {".mp3": "mp3", ".wav": "wav"}


class OpenAICompatAudioAdapter(AudioModelAdapter):
    reliability_prior = 0.6

    def __init__(
        self,
        *,
        name: str = "openai_compat",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cost_tier: CostTier = CostTier.PAID,
        max_duration_s: float = 600.0,
        max_bytes: int = 20 * 1024 * 1024,
        timeout_s: float = 120.0,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.name = name
        self.base_url = (base_url or os.environ.get("MUSIC_OAI_BASE_URL", "")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("MUSIC_OAI_API_KEY", "")
        self.model = model or os.environ.get("MUSIC_OAI_MODEL", "")
        self._caps = Capabilities(
            max_duration_s=max_duration_s, max_bytes=max_bytes, cost_tier=cost_tier,
            supported_mime=("audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav"),
        )
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis:
        if not self.is_configured():
            raise NotConfigured("MUSIC_OAI_BASE_URL / MUSIC_OAI_MODEL 未设置", adapter=self.name)
        path = Path(request.audio_path)
        fmt = _FORMATS.get(path.suffix.lower())
        if not fmt:
            raise UnsupportedInput(f"{self.name} 只接受 mp3/wav，收到 {path.suffix}", adapter=self.name)
        if not path.is_file() or path.stat().st_size == 0:
            raise UnsupportedInput(f"音频文件不存在或为空: {path}", adapter=self.name)
        b64 = base64.b64encode(path.read_bytes()).decode()
        body = {
            "model": self.model,
            "temperature": 0.2,
            "modalities": ["text"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": build_user_prompt(request)},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": fmt}},
                ]},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.monotonic()
        try:
            resp = await self._client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
        except httpx.TimeoutException as e:
            raise AdapterTimeout(str(e), adapter=self.name) from e
        except httpx.TransportError as e:
            raise Unavailable(str(e), adapter=self.name) from e
        raise_for_status(resp, self.name)
        data = resp.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise InvalidResponse(f"unexpected response shape: {str(data)[:200]}", adapter=self.name) from e
        if isinstance(text, list):  # 部分实现返回 content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        summary, claims, warns = parse_model_output(text or "")
        return ModelAnalysis(
            provider=self.name, model=self.model, claims=claims, summary=summary, raw_text=text,
            latency_s=time.monotonic() - t0, usage=data.get("usage", {}), warnings=warns,
        )
