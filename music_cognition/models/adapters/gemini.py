"""
Gemini 原生音频理解适配器（REST，httpx）。

针对此前"音频分析失败"的常见原因做了防御（VPS 上的旧代码无法直接检查，以下是 Gemini 音频调用的典型坑）：
  * 内联音频超过请求体上限（约 20 MB）→ 自动改走 Files API 上传
  * Files API 上传后文件仍处于 PROCESSING 就发起生成 → 轮询直到 ACTIVE
  * MIME 类型错误（.m4a / .ncm / 无扩展名）→ 明确报 UnsupportedInput，提示由音频线程转码
  * 返回被安全策略拦截或 finishReason=MAX_TOKENS 导致 JSON 截断 → 归类为 ContentBlocked / InvalidResponse
  * 模型名下线返回 404 → PermanentError，路由器直接降级而不是无限重试
  * 返回 ```json 代码块或带解释文字 → parsing.extract_json 兜底
  * 生成后不删除上传文件导致 Files 存储配额耗尽 → finally 中删除
"""

from __future__ import annotations

import asyncio
import base64
import mimetypes
import os
import time
from pathlib import Path
from typing import Optional

import httpx

from ..errors import (
    AdapterTimeout,
    ContentBlocked,
    InvalidResponse,
    NotConfigured,
    Unavailable,
    UnsupportedInput,
)
from ..parsing import parse_model_output
from ..prompts import SYSTEM_PROMPT, build_user_prompt
from ..schema import AnalysisRequest, ModelAnalysis
from ._http import raise_for_status
from .base import AudioModelAdapter, Capabilities, CostTier

API_ROOT = "https://generativelanguage.googleapis.com"
INLINE_LIMIT_BYTES = 18 * 1024 * 1024   # 留余量：base64 膨胀 + prompt
SUPPORTED_MIME = ("audio/wav", "audio/mp3", "audio/mpeg", "audio/aiff", "audio/aac", "audio/ogg", "audio/flac")
_EXT_MIME = {
    ".mp3": "audio/mp3", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg",
    ".oga": "audio/ogg", ".opus": "audio/ogg", ".aac": "audio/aac", ".aif": "audio/aiff", ".aiff": "audio/aiff",
}


def guess_mime(path: str, declared: Optional[str] = None) -> str:
    if declared:
        d = declared.lower()
        if d == "audio/x-wav":
            return "audio/wav"
        if d in SUPPORTED_MIME:
            return d
    ext = Path(path).suffix.lower()
    if ext in _EXT_MIME:
        return _EXT_MIME[ext]
    guess, _ = mimetypes.guess_type(path)
    if guess in SUPPORTED_MIME:
        return guess
    raise UnsupportedInput(
        f"不支持的音频格式 {ext or declared or '未知'}；请先转码为 mp3/wav/flac（如 .ncm 需先解密，.m4a 需转码）",
        adapter="gemini",
    )


class GeminiAudioAdapter(AudioModelAdapter):
    name = "gemini"
    reliability_prior = 0.7

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        *,
        cost_tier: CostTier = CostTier.FREE,
        timeout_s: float = 120.0,
        file_poll_interval_s: float = 2.0,
        file_poll_timeout_s: float = 120.0,
        max_output_tokens: int = 4096,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        api_root: str = API_ROOT,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("MUSIC_GEMINI_MODEL", "gemini-2.5-flash")
        self._cost_tier = cost_tier
        self.timeout_s = timeout_s
        self.poll_interval = file_poll_interval_s
        self.poll_timeout = file_poll_timeout_s
        self.max_output_tokens = max_output_tokens
        self.api_root = api_root.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(
            max_duration_s=9.5 * 3600,
            max_bytes=2 * 1024 ** 3,
            supports_timestamps=True,
            native_audio=True,
            cost_tier=self._cost_tier,
            supported_mime=SUPPORTED_MIME,
        )

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def aclose(self) -> None:
        await self._client.aclose()

    # ------------------------------------------------------------------
    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis:
        if not self.api_key:
            raise NotConfigured("GEMINI_API_KEY 未设置", adapter=self.name)
        path = Path(request.audio_path)
        if not path.is_file():
            raise UnsupportedInput(f"音频文件不存在: {path}", adapter=self.name)
        mime = guess_mime(str(path), request.mime_type)
        size = path.stat().st_size
        if size == 0:
            raise UnsupportedInput("音频文件为空", adapter=self.name)

        t0 = time.monotonic()
        uploaded_name: Optional[str] = None
        try:
            if size <= INLINE_LIMIT_BYTES:
                audio_part = {"inline_data": {"mime_type": mime, "data": base64.b64encode(path.read_bytes()).decode()}}
            else:
                uploaded_name, uri = await self._upload(path, mime, size)
                audio_part = {"file_data": {"mime_type": mime, "file_uri": uri}}

            body = {
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": build_user_prompt(request)}, audio_part]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "responseMimeType": "application/json",
                    "maxOutputTokens": self.max_output_tokens,
                },
            }
            resp = await self._post(f"/v1beta/models/{self.model}:generateContent", json=body)
            data = resp.json()
            text, warnings = self._extract_text(data)
            summary, claims, parse_warn = parse_model_output(text)
            return ModelAnalysis(
                provider=self.name,
                model=self.model,
                claims=claims,
                summary=summary,
                raw_text=text,
                latency_s=time.monotonic() - t0,
                usage=data.get("usageMetadata", {}),
                warnings=warnings + parse_warn,
            )
        finally:
            if uploaded_name:
                await self._delete_file(uploaded_name)

    # ------------------------------------------------------------------
    def _headers(self) -> dict:
        return {"x-goog-api-key": self.api_key}

    async def _post(self, path: str, **kw) -> httpx.Response:
        try:
            resp = await self._client.post(self.api_root + path, headers={**self._headers(), **kw.pop("headers", {})}, **kw)
        except httpx.TimeoutException as e:
            raise AdapterTimeout(str(e), adapter=self.name) from e
        except httpx.TransportError as e:
            raise Unavailable(str(e), adapter=self.name) from e
        raise_for_status(resp, self.name)
        return resp

    def _extract_text(self, data: dict) -> tuple[str, list[str]]:
        warnings: list[str] = []
        fb = data.get("promptFeedback") or {}
        if fb.get("blockReason"):
            raise ContentBlocked(f"prompt blocked: {fb['blockReason']}", adapter=self.name)
        cands = data.get("candidates") or []
        if not cands:
            raise InvalidResponse("no candidates in response", adapter=self.name)
        c0 = cands[0]
        finish = c0.get("finishReason")
        if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
            raise ContentBlocked(f"generation blocked: {finish}", adapter=self.name)
        parts = (c0.get("content") or {}).get("parts") or []
        # thinking 模型会返回 thought=true 的部分，跳过
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if finish == "MAX_TOKENS":
            warnings.append("output truncated (MAX_TOKENS); partial JSON repaired")
        if not text.strip():
            raise InvalidResponse(f"empty text (finishReason={finish})", adapter=self.name)
        return text, warnings

    async def _upload(self, path: Path, mime: str, size: int) -> tuple[str, str]:
        start = await self._post(
            "/upload/v1beta/files",
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(size),
                "X-Goog-Upload-Header-Content-Type": mime,
            },
            json={"file": {"display_name": path.name}},
        )
        upload_url = start.headers.get("x-goog-upload-url")
        if not upload_url:
            raise InvalidResponse("Files API did not return upload URL", adapter=self.name)
        try:
            resp = await self._client.post(
                upload_url,
                headers={"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"},
                content=path.read_bytes(),
            )
        except httpx.TimeoutException as e:
            raise AdapterTimeout(str(e), adapter=self.name) from e
        except httpx.TransportError as e:
            raise Unavailable(str(e), adapter=self.name) from e
        raise_for_status(resp, self.name)
        f = resp.json().get("file", {})
        name, uri = f.get("name"), f.get("uri")
        if not name or not uri:
            raise InvalidResponse("Files API upload response missing name/uri", adapter=self.name)
        state = f.get("state", "PROCESSING")
        deadline = time.monotonic() + self.poll_timeout
        while state == "PROCESSING":
            if time.monotonic() > deadline:
                await self._delete_file(name)
                raise AdapterTimeout("uploaded file stuck in PROCESSING", adapter=self.name)
            await asyncio.sleep(self.poll_interval)
            r = await self._client.get(f"{self.api_root}/v1beta/{name}", headers=self._headers())
            raise_for_status(r, self.name)
            state = r.json().get("state", "PROCESSING")
        if state != "ACTIVE":
            await self._delete_file(name)
            raise UnsupportedInput(f"uploaded file state={state}（音频可能损坏或格式不符）", adapter=self.name)
        return name, uri

    async def _delete_file(self, name: str) -> None:
        try:
            await self._client.delete(f"{self.api_root}/v1beta/{name}", headers=self._headers())
        except httpx.HTTPError:
            pass  # 清理失败不影响结果；文件 48h 后自动过期
