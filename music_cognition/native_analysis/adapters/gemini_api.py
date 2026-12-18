"""Gemini Developer API (REST, inline audio). Optional; marked billable and OFF by default.

The engine refuses billable adapters unless ``EngineConfig.allow_billable`` is True, so
merely configuring a key never spends money. Clips are sent inline (base64); the engine
keeps clips short (≤ max_clip_seconds, mono 64 kbps mp3 ≈ 0.5 MB/min), far below the
inline request limit, so the Files API is not needed.
"""
from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path

from .base import AdapterError, AdapterErrorKind, AudioModelAdapter, ModelOutput

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
MAX_INLINE_BYTES = 18 * 1024 * 1024


class GeminiApiAdapter(AudioModelAdapter):
    name = "gemini_api"
    max_clip_seconds = 120.0
    billable = True

    def __init__(self, api_key: str | None = None, model: str | None = None, *, client=None):
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self._model = model or os.environ.get("MCE_GEMINI_AUDIO_MODEL", "")
        self._client = client      # injectable httpx.AsyncClient for tests

    @property
    def model_id(self) -> str:
        return self._model or "unset"

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "GEMINI_API_KEY not set"
        if not self._model:
            return False, "MCE_GEMINI_AUDIO_MODEL not set"
        return True, ""

    async def analyze(self, clip_path: str, prompt: str, *, timeout: float) -> ModelOutput:
        ok, why = self.available()
        if not ok:
            raise AdapterError(AdapterErrorKind.UNAVAILABLE, why)
        data = Path(clip_path).read_bytes()
        if len(data) > MAX_INLINE_BYTES:
            raise AdapterError(AdapterErrorKind.TOO_LARGE, f"{len(data)} bytes")
        mime = mimetypes.guess_type(clip_path)[0] or "audio/mpeg"
        body = {
            "contents": [{"role": "user", "parts": [
                {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}},
                {"text": prompt},
            ]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
        }
        import httpx
        client = self._client or httpx.AsyncClient()
        try:
            resp = await client.post(f"{API_ROOT}/models/{self._model}:generateContent",
                                     headers={"x-goog-api-key": self.api_key}, json=body, timeout=timeout)
        except httpx.TimeoutException:
            raise AdapterError(AdapterErrorKind.TIMEOUT, "gemini api") from None
        except httpx.HTTPError as exc:
            raise AdapterError(AdapterErrorKind.TRANSIENT, type(exc).__name__) from None
        finally:
            if self._client is None:
                await client.aclose()
        if resp.status_code in (401, 403):
            raise AdapterError(AdapterErrorKind.AUTH, str(resp.status_code))
        if resp.status_code == 429:
            raise AdapterError(AdapterErrorKind.QUOTA, "429")
        if resp.status_code == 413:
            raise AdapterError(AdapterErrorKind.TOO_LARGE, "413")
        if resp.status_code >= 500:
            raise AdapterError(AdapterErrorKind.TRANSIENT, str(resp.status_code))
        if resp.status_code != 200:
            raise AdapterError(AdapterErrorKind.BAD_OUTPUT, f"http {resp.status_code}")
        payload = resp.json()
        try:
            parts = payload["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError):
            raise AdapterError(AdapterErrorKind.BAD_OUTPUT, "no candidates") from None
        usage = payload.get("usageMetadata") or {}
        return ModelOutput(text=text, model_id=self._model, audio_consumed=None,
                           meta={"usage": usage})
