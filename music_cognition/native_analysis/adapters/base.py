"""Adapter contract: anything that can listen to an audio file and return text.

To add a new model (Gemini API, a local Qwen-Audio worker, a future model) implement
``analyze``. The engine, validator, storage and memory never depend on which adapter ran;
results record ``adapter`` and ``model_id`` so old and new results coexist.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AdapterErrorKind(str, Enum):
    UNAVAILABLE = "unavailable"      # binary/key missing, adapter disabled
    AUTH = "auth"                    # login expired / key rejected
    QUOTA = "quota"                  # rate limit / quota exhausted
    TIMEOUT = "timeout"
    TOO_LARGE = "too_large"          # clip exceeds what the adapter accepts
    NOT_HEARD = "not_heard"          # model ran but never actually read the audio
    BAD_OUTPUT = "bad_output"        # empty / unparseable output
    TRANSIENT = "transient"          # network hiccup, 5xx
    BILLABLE_BLOCKED = "billable_blocked"


RETRYABLE = {AdapterErrorKind.TIMEOUT, AdapterErrorKind.TRANSIENT, AdapterErrorKind.BAD_OUTPUT}
# Errors that mean "this adapter is useless for the rest of the job": skip it afterwards.
DISQUALIFYING = {AdapterErrorKind.UNAVAILABLE, AdapterErrorKind.AUTH, AdapterErrorKind.QUOTA,
                 AdapterErrorKind.BILLABLE_BLOCKED}


class AdapterError(Exception):
    def __init__(self, kind: AdapterErrorKind, detail: str = ""):
        super().__init__(f"{kind.value}: {detail}" if detail else kind.value)
        self.kind = kind
        self.detail = detail


@dataclass
class ModelOutput:
    text: str
    model_id: str
    # True when the adapter has positive proof the model consumed the audio
    # (e.g. the CLI reported a finished read_file of the clip). None = no signal either way.
    audio_consumed: bool | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class AudioModelAdapter(abc.ABC):
    name: str = "base"
    #: longest clip the model handles reliably (the engine splits longer ranges)
    max_clip_seconds: float = 60.0
    #: True if calling it can cost money. The engine refuses these unless allowed.
    billable: bool = False

    @property
    @abc.abstractmethod
    def model_id(self) -> str: ...

    def available(self) -> tuple[bool, str]:
        """Cheap local check (binary exists, key configured). No network."""
        return True, ""

    @abc.abstractmethod
    async def analyze(self, clip_path: str, prompt: str, *, timeout: float) -> ModelOutput:
        """Listen to ``clip_path`` and answer ``prompt``. Raise AdapterError on failure."""
