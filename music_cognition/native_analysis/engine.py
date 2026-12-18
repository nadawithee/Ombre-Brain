"""Orchestrates: plan windows -> cut clips -> adapter chain with fallback -> parse -> validate.

Designed for a low-memory VPS: one model call at a time, clips deleted immediately, a hard
overall time budget (defaults fit inside the bot's 300 s MCP tool timeout, which the old
listen path could exceed: ffmpeg 120 s + agy 200 s).
"""
from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .adapters.base import (DISQUALIFYING, RETRYABLE, AdapterError, AdapterErrorKind,
                            AudioModelAdapter)
from .parse import parse_model_text
from .prompt import PROMPT_VERSION, build_prompt
from .schema import AnalysisResult, DetectedContext, SegmentResult
from .segment import Cutter, FfmpegCutter, Window, plan_windows
from .validate import ValidationContext, validate


@dataclass
class EngineConfig:
    max_total_seconds: float = 240.0     # most audio analysed per request (2-min listens fit)
    default_seconds: float = 120.0       # when the caller gives no duration
    overlap: float = 2.0
    call_timeout: float = 150.0          # per model call
    total_budget: float = 280.0          # whole request, < bot MCP_TOOL_TIMEOUT (300 s)
    retries: int = 1                     # per adapter per window, retryable errors only
    allow_billable: bool = False         # never spend money unless explicitly enabled
    language: str = "Chinese"
    workspace_root: str | None = None


@dataclass
class _AdapterState:
    adapter: AudioModelAdapter
    dead: str | None = None


def _asset_path_and_duration(source: Any) -> tuple[str, float | None]:
    """Accept a path or an ``AudioAsset``-like object from music_cognition.acquisition."""
    if isinstance(source, (str, Path)):
        return str(source), None
    for attr in ("path", "local_path", "file_path"):
        value = getattr(source, attr, None)
        if value:
            dur = getattr(source, "duration", None) or getattr(source, "duration_seconds", None)
            return str(value), float(dur) if dur else None
    raise TypeError("source must be a path or an object with a .path attribute")


class NativeAnalysisEngine:
    def __init__(self, adapters: Sequence[AudioModelAdapter], config: EngineConfig | None = None,
                 cutter: Cutter | None = None, clock=time.monotonic):
        if not adapters:
            raise ValueError("at least one adapter is required")
        self.adapters = list(adapters)
        self.config = config or EngineConfig()
        self.cutter = cutter or FfmpegCutter()
        self._clock = clock

    def _usable(self) -> tuple[list[_AdapterState], list[str]]:
        states, warnings = [], []
        for a in self.adapters:
            if a.billable and not self.config.allow_billable:
                warnings.append(f"{a.name}: skipped (billable, allow_billable=False)")
                continue
            ok, why = a.available()
            if not ok:
                warnings.append(f"{a.name}: unavailable ({why})")
                continue
            states.append(_AdapterState(a))
        return states, warnings

    async def analyze(self, source: Any, *, start: float = 0.0, duration: float | None = None,
                      detected: DetectedContext | None = None,
                      forbidden_terms: Sequence[str] = ()) -> AnalysisResult:
        cfg = self.config
        path, known_duration = _asset_path_and_duration(source)
        deadline = self._clock() + cfg.total_budget
        states, warnings = self._usable()
        source_duration = known_duration
        if source_duration is None:
            try:
                source_duration = await self.cutter.duration(path)
            except Exception:
                source_duration = None
        if source_duration is None and detected and detected.duration:
            source_duration = detected.duration
        start = max(0.0, float(start or 0.0))
        want = min(float(duration or cfg.default_seconds), cfg.max_total_seconds)
        end = start + want
        if source_duration:
            if start >= source_duration:
                start = max(0.0, source_duration - want)
                warnings.append("start_past_end_adjusted")
            end = min(end, source_duration)
        result = AnalysisResult(source=Path(path).name, source_duration=source_duration,
                                analysed_start=start, analysed_end=end, segments=[], warnings=warnings)
        if not states:
            result.warnings.append("no_usable_adapter")
            return result
        max_clip = min(s.adapter.max_clip_seconds for s in states)
        windows = plan_windows(start, end, max_clip, cfg.overlap)
        work = Path(tempfile.mkdtemp(prefix="mce_seg_", dir=cfg.workspace_root))
        try:
            work.chmod(0o700)
            for window in windows:
                if deadline - self._clock() < 10:
                    result.segments.append(SegmentResult(window.start, window.end, "", "", False,
                                                         error="budget_exhausted", error_kind="timeout"))
                    if "budget_exhausted" not in result.warnings:
                        result.warnings.append("budget_exhausted")
                    continue
                result.segments.append(await self._analyze_window(
                    path, window, work, states, deadline, detected, list(forbidden_terms)))
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return result

    async def _analyze_window(self, path: str, window: Window, work: Path,
                              states: list[_AdapterState], deadline: float,
                              detected: DetectedContext | None, forbidden: list[str]) -> SegmentResult:
        cfg = self.config
        t0 = self._clock()
        seg = SegmentResult(window.start, window.end, "", "", False)
        try:
            clip = await self.cutter.cut(path, window, work)
        except Exception as exc:
            seg.error, seg.error_kind = f"cut_failed: {type(exc).__name__}", "bad_input"
            return seg
        try:
            prompt = build_prompt(window.seconds, language=cfg.language)
            for state in states:
                if state.dead:
                    continue
                a = state.adapter
                for attempt in range(cfg.retries + 1):
                    remaining = deadline - self._clock()
                    if remaining < 10:
                        seg.error, seg.error_kind = "budget_exhausted", "timeout"
                        return seg
                    record = {"adapter": a.name, "model_id": a.model_id, "attempt": attempt + 1,
                              "prompt_version": PROMPT_VERSION}
                    try:
                        out = await a.analyze(str(clip), prompt, timeout=min(cfg.call_timeout, remaining - 5))
                        if out.audio_consumed is False:
                            raise AdapterError(AdapterErrorKind.NOT_HEARD, "adapter reports audio not consumed")
                        parsed = parse_model_text(out.text)
                        if not parsed.heard:
                            raise AdapterError(AdapterErrorKind.NOT_HEARD, "model says it could not hear")
                        evidence = validate(parsed, ValidationContext(
                            clip_start=window.start, clip_seconds=window.seconds,
                            detected=detected, forbidden_terms=forbidden))
                        kept = [e for e in evidence if "rejected" not in e.flags]
                        if not kept:
                            raise AdapterError(AdapterErrorKind.BAD_OUTPUT, "no usable timestamped evidence")
                    except AdapterError as err:
                        record.update(ok=False, error_kind=err.kind.value, detail=err.detail[:200])
                        seg.attempts.append(record)
                        seg.error, seg.error_kind = str(err)[:200], err.kind.value
                        if err.kind in DISQUALIFYING:
                            state.dead = err.kind.value
                            break
                        if err.kind in RETRYABLE and attempt < cfg.retries:
                            continue
                        break   # next adapter
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:   # adapter bug: never crash the request
                        record.update(ok=False, error_kind="adapter_exception", detail=type(exc).__name__)
                        seg.attempts.append(record)
                        seg.error, seg.error_kind = f"adapter_exception: {type(exc).__name__}", "adapter_exception"
                        break
                    else:
                        record.update(ok=True, parse_mode=parsed.mode, problems=parsed.problems)
                        seg.attempts.append(record)
                        seg.ok, seg.adapter, seg.model_id = True, a.name, out.model_id
                        seg.evidence, seg.summary, seg.parse_mode = evidence, parsed.summary, parsed.mode
                        seg.error = seg.error_kind = None
                        return seg
            return seg
        finally:
            seg.elapsed_s = self._clock() - t0
            Path(clip).unlink(missing_ok=True)
