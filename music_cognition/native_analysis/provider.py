"""Gemini via the Antigravity CLI (``agy``) as a provider in the ``music_cognition.models`` router.

This is the listening path that already works in production (rei_music_listen.py). Kept as-is:
  * private 0700 workspace outside $HOME, minimal env (PATH/HOME/LANG)
  * the same deny-list settings (no shell, no writes, no network, no reading the OAuth token)
  * stream-json in/out; "actually heard" = a finished ``read_file`` step on the clip
  * optional ``rei_gemini.cleanup_conversation`` hook

Fixed compared with production:
  * stderr is captured and classified into the router's error types (quota / auth / timeout /
    not heard) instead of collapsing into ``listen_failed`` with stderr sent to /dev/null
  * async subprocess, killed on timeout; the caller's time budget is respected
  * prompt and output parsing are the router's shared ones, so all providers are comparable

Fallback, retries, circuit breaking, budget and hallucination checks are the router's job
(PR 8); this class only listens.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from ..models.adapters.base import AudioModelAdapter, Capabilities, CostTier
from ..models.errors import (AdapterTimeout, InvalidResponse, NotConfigured, PermanentError,
                             QuotaExceeded, Unavailable, UnsupportedInput)
from ..models.parsing import parse_model_output
from ..models.prompts import SYSTEM_PROMPT, build_user_prompt
from ..models.factory import register_adapter
from ..models.schema import AnalysisRequest, Claim, ModelAnalysis
from .segment import FfmpegCutter, Window

TIME_TOLERANCE_S = 1.5
NeteaseFetcher = Callable[[int, int, int, Path], dict]


def production_netease_fetcher(bot_dir: Optional[str] = None) -> Optional[NeteaseFetcher]:
    """Reuse the bot's working ``rei_music_listen.fetch_clip`` (NetEase client + cookie stay in it)."""
    root = Path(bot_dir or os.environ.get("REI_BOT_DIR", str(Path.home() / "rei_bot")))
    if not (root / "rei_music_listen.py").is_file():
        return None

    def fetch(song_id: int, start: int, seconds: int, dest: Path) -> dict:
        import sys
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        import rei_music_listen as legacy
        legacy.MAX_SECONDS = max(legacy.MAX_SECONDS, seconds)   # production caps at 90 s
        return legacy.fetch_clip(song_id, start, seconds, dest)

    return fetch


def rebase_claims(claims: list[Claim], offset: float, clip_s: float) -> list[str]:
    """Clip-relative -> absolute seconds. Times outside the clip are dropped (claim kept, untimed)."""
    warnings = []
    for c in claims:
        if c.start_s is None:
            continue
        end = c.end_s if c.end_s is not None else c.start_s
        if c.start_s > clip_s + TIME_TOLERANCE_S or end < 0:
            warnings.append(f"timestamp_out_of_clip: {c.start_s:.1f}s > {clip_s:.0f}s")
            c.start_s = c.end_s = None
            continue
        c.start_s = offset + max(0.0, c.start_s)
        c.end_s = offset + min(max(end, 0.0), clip_s)
        if c.end_s < c.start_s:
            c.start_s, c.end_s = c.end_s, c.start_s
    return warnings



_AUTH_HINTS = ("login", "oauth", "unauthenticated", "permission_denied", "401", "403", "credential")
_QUOTA_HINTS = ("quota", "resource_exhausted", "429", "rate limit", "rate_limit")


def agy_settings(home: Path | None = None) -> dict:
    """Same settings as production ``rei_music_listen._agy_settings``."""
    oauth = (home or Path.home()) / ".gemini/antigravity-cli/antigravity-oauth-token"
    return {"modelProvider": "", "useG1Credits": False, "agentMode": "", "toolPermission": "request-review",
            "disableSlashCommands": True,
            "permissions": {"allow": [], "ask": [],
                            "deny": ["command(*)", "write_file(*)", "execute_url(*)", "read_url(*)",
                                     "mcp(*)", f"read_file({oauth})"]},
            "statusLine": {"enabled": False}, "title": {"enabled": False},
            "showTips": False, "showFeedbackSurvey": False}


def parse_stream(stdout: bytes, clip_name: str | None = None) -> tuple[str, bool, str | None]:
    """Return (response_text, read_file_done_on_clip, result_error) from agy stream-json."""
    text, heard, error = "", False, None
    for raw in stdout.decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        step = event.get("step_update") or {}
        if step.get("tool_name") == "read_file" and step.get("state") == "DONE":
            target = json.dumps(step.get("args") or step.get("input") or "")
            if clip_name is None or clip_name in target or target in ('""', "{}", "null"):
                heard = True
        if event.get("event") == "result":
            result = event.get("result") or {}
            text = result.get("response") or text
            if result.get("error"):
                error = str(result.get("error"))[:300]
    return text, heard, error


def _classify(stderr: str, result_error: str | None):
    blob = f"{stderr}\n{result_error or ''}".lower()
    if any(h in blob for h in _QUOTA_HINTS):
        return QuotaExceeded
    if any(h in blob for h in _AUTH_HINTS):
        return PermanentError        # login expired: retrying won't help, fall back
    return None


class AntigravityCliProvider(AudioModelAdapter):
    """Registered as ``agy``. Enable with MUSIC_ADAPTER_MODULES=music_cognition.native_analysis.provider
    and e.g. MUSIC_MODEL_CHAIN=agy,gemini,features_only."""

    name = "agy"
    reliability_prior = 0.7

    def __init__(self, binary: Optional[str] = None, model: Optional[str] = None, *,
                 max_clip_s: float = 120.0, timeout_s: float = 150.0, workspace_root: str = "/tmp",
                 cleanup: Optional[Callable[[bytes], None]] = None, nice: int = 10,
                 cutter: Optional[FfmpegCutter] = None, netease_fetcher: Optional[NeteaseFetcher] = None):
        self.binary = binary or os.environ.get("REI_GEMINI_BIN", "")
        self.model = model or os.environ.get("REI_LISTEN_MODEL", "Gemini 4 Carbon (Medium)")
        self.max_clip_s = max_clip_s
        self.timeout_s = timeout_s
        self.workspace_root = workspace_root
        self.cleanup = cleanup
        self.nice = nice
        self.cutter = cutter or FfmpegCutter()
        self.netease_fetcher = netease_fetcher

    @property
    def capabilities(self) -> Capabilities:
        # The bot's own CLI login with useG1Credits off: no metered billing.
        return Capabilities(max_duration_s=self.max_clip_s, max_bytes=None,
                            supports_timestamps=True, native_audio=True, cost_tier=CostTier.FREE)

    def is_configured(self) -> bool:
        return bool(self.binary) and (Path(self.binary).is_file() or bool(shutil.which(self.binary)))

    async def _prepare_clip(self, req: AnalysisRequest, workspace: Path) -> tuple[Path, float, float, list[str]]:
        """Return (clip, absolute offset, clip seconds, warnings)."""
        warnings: list[str] = []
        start = float(req.segment_start_s or 0.0)
        src = Path(req.audio_path) if req.audio_path else None
        if src and src.is_file() and src.stat().st_size > 0:
            total = req.duration_s or await self.cutter.duration(str(src))
            end = float(req.segment_end_s) if req.segment_end_s is not None else (total or start + self.max_clip_s)
            if end - start > self.max_clip_s:
                warnings.append(f"clip_truncated_to_{self.max_clip_s:.0f}s")
                end = start + self.max_clip_s
            if total:
                end = min(end, total)
            if start == 0 and total and end >= total - 0.5 and src.suffix.lower() in (".mp3", ".wav", ".ogg", ".flac"):
                clip = workspace / ("clip" + src.suffix.lower())
                shutil.copyfile(src, clip)
            else:
                clip = await self.cutter.cut(str(src), Window(start, end), workspace)
            return clip, start, end - start, warnings
        song_id = (req.source_ids or {}).get("netease_id")
        if song_id:
            fetch = self.netease_fetcher or production_netease_fetcher()
            if fetch is None:
                raise NotConfigured("no NetEase fetcher (REI_BOT_DIR/rei_music_listen.py)", adapter=self.name)
            seconds = int((req.segment_end_s or start + self.max_clip_s) - start)
            info = await asyncio.to_thread(fetch, int(song_id), int(start), max(10, seconds), workspace)
            if info.get("error"):
                raise UnsupportedInput(f"netease: {info['error']}", adapter=self.name)
            if info.get("trial_only"):
                warnings.append("netease_trial_only: preview window only")
            return Path(info["path"]), float(info.get("clip_start") or 0), float(info.get("clip_seconds") or seconds), warnings
        raise UnsupportedInput("no audio file and no netease_id", adapter=self.name)

    async def analyze(self, request: AnalysisRequest) -> ModelAnalysis:
        if not self.is_configured():
            raise NotConfigured("agy binary not found (REI_GEMINI_BIN)", adapter=self.name)
        t0 = time.monotonic()
        workspace = Path(tempfile.mkdtemp(prefix="mce_listen_", dir=self.workspace_root))
        try:
            workspace.chmod(0o700)
            try:
                clip, offset, clip_s, warnings = await self._prepare_clip(request, workspace)
            except (NotConfigured, UnsupportedInput):
                raise
            except Exception as exc:
                raise UnsupportedInput(f"could not prepare clip: {type(exc).__name__}", adapter=self.name) from None
            clip.chmod(0o600)
            (workspace / "settings.json").write_text(json.dumps(agy_settings()), encoding="utf-8")
            # The clip itself starts at 0: ask for clip-relative times, then rebase.
            clip_req = AnalysisRequest(audio_path=str(clip), duration_s=clip_s, language=request.language,
                                       extra_instructions=request.extra_instructions)
            prompt = (f"{SYSTEM_PROMPT}\n\n{build_user_prompt(clip_req)}\n\n"
                      f"用 read_file 读取音频文件 {clip} 并真正去听。如果听不到，只输出 "
                      '{"summary": "听不到", "claims": []}。')
            line = json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n"
            env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
            argv = [self.binary, "--input-format", "stream-json", "--output-format", "stream-json",
                    "--settings", str(workspace / "settings.json"), "--disable-slash-commands",
                    "--print-timeout", f"{max(10, int(self.timeout_s) - 5)}s", "--model", self.model]
            if self.nice and shutil.which("nice"):
                argv = ["nice", "-n", str(self.nice), *argv]
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=2 ** 24)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(line.encode("utf-8")), self.timeout_s)
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()
                raise AdapterTimeout(f"agy exceeded {self.timeout_s:.0f}s", adapter=self.name) from None
            if self.cleanup:
                try:
                    self.cleanup(stdout)
                except Exception:
                    pass
            err_text = stderr.decode("utf-8", errors="replace")[-2000:]
            text, heard, result_error = parse_stream(stdout, clip.name)
            err_cls = _classify(err_text, result_error)
            if err_cls:
                tail = (result_error or (err_text.strip().splitlines() or [""])[-1])[:200]
                raise err_cls(tail, adapter=self.name)
            if proc.returncode not in (0, None) and not text:
                raise Unavailable(f"agy exit {proc.returncode}", adapter=self.name)
            if not heard:
                raise InvalidResponse("not_heard: no finished read_file step on the clip", adapter=self.name)
            if not text.strip():
                raise InvalidResponse("empty response", adapter=self.name)
            summary, claims, parse_warn = parse_model_output(text)
            if not claims and (summary or "").strip() in ("", "听不到"):
                raise InvalidResponse("not_heard: model says it could not hear", adapter=self.name)
            warnings += parse_warn + rebase_claims(claims, offset, clip_s)
            warnings.append(f"heard {offset:.0f}-{offset + clip_s:.0f}s")
            return ModelAnalysis(provider=self.name, model=self.model, claims=claims, summary=summary,
                                 raw_text=text, latency_s=time.monotonic() - t0, warnings=warnings)
        finally:
            shutil.rmtree(workspace, ignore_errors=True)


try:
    register_adapter("agy", AntigravityCliProvider)
except ValueError:   # already registered (module reloaded)
    pass
