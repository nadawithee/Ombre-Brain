"""Deterministic adapter for tests and offline development. Never touches the network."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Iterable, Union

from .base import AdapterError, AdapterErrorKind, AudioModelAdapter, ModelOutput

Response = Union[str, dict, Exception, Callable[[str, str], Any]]


def default_response(clip_seconds: float = 30.0) -> dict[str, Any]:
    return {
        "heard": True,
        "summary": "（mock）钢琴前奏后进入鼓组与女声。",
        "evidence": [
            {"start": 0, "end": min(8, clip_seconds), "category": "instrumentation",
             "observation": "（mock）钢琴分解和弦独奏前奏", "confidence": 0.8},
            {"start": min(8, clip_seconds), "end": min(9, clip_seconds), "category": "rhythm",
             "observation": "（mock）鼓组进入，约 92 BPM（估计）", "confidence": 0.6},
            {"start": min(12, clip_seconds), "end": min(20, clip_seconds), "category": "vocals",
             "observation": "（mock）轻柔气声女声进入", "confidence": 0.7},
        ],
    }


class MockAdapter(AudioModelAdapter):
    name = "mock"

    def __init__(self, responses: Iterable[Response] | None = None, *, model: str = "mock-ear-1",
                 max_clip_seconds: float = 60.0, billable: bool = False, delay: float = 0.0,
                 audio_consumed: bool | None = True, available: bool = True):
        self._responses = list(responses) if responses is not None else []
        self._model = model
        self.max_clip_seconds = max_clip_seconds
        self.billable = billable
        self.delay = delay
        self._consumed = audio_consumed
        self._available = available
        self.calls: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self._model

    def available(self) -> tuple[bool, str]:
        return (True, "") if self._available else (False, "mock disabled")

    async def analyze(self, clip_path: str, prompt: str, *, timeout: float) -> ModelOutput:
        self.calls.append({"clip_path": clip_path, "prompt": prompt, "timeout": timeout})
        if self.delay:
            await asyncio.sleep(self.delay)
        resp: Response = self._responses.pop(0) if self._responses else default_response()
        if callable(resp) and not isinstance(resp, Exception):
            resp = resp(clip_path, prompt)
        if isinstance(resp, Exception):
            raise resp
        text = json.dumps(resp, ensure_ascii=False) if isinstance(resp, dict) else str(resp)
        if not text.strip():
            raise AdapterError(AdapterErrorKind.BAD_OUTPUT, "empty")
        return ModelOutput(text=text, model_id=self._model, audio_consumed=self._consumed)
