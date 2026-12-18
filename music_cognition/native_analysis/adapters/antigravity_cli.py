"""Gemini through the Antigravity CLI (``agy``) login — the path rei_music_listen.py already uses.

Kept from the working production code (rei_music_listen.describe):
  * private 0700 workspace outside $HOME, minimal env (PATH/HOME/LANG)
  * the same deny-list settings (no shell, no writes, no network, no reading the OAuth token)
  * stream-json in/out, and "heard" = a finished ``read_file`` step on the clip

Fixed here compared with production:
  * stderr is captured (truncated, never forwarded raw to the model) and classified, so a
    failure says *why* (auth / quota / timeout / not heard) instead of a bare ``listen_failed``
  * async subprocess with a hard kill on timeout (no orphaned agy processes)
  * the caller passes the time budget; there is no hidden 150 s + 200 s + 120 s stack
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from .base import AdapterError, AdapterErrorKind, AudioModelAdapter, ModelOutput

_AUTH_HINTS = ("login", "oauth", "unauthenticated", "permission_denied", "401", "403", "credential")
_QUOTA_HINTS = ("quota", "resource_exhausted", "429", "rate limit", "rate_limit")


def agy_settings(home: Path | None = None) -> dict:
    """Same settings as production ``_agy_settings`` (read_file allowed only implicitly)."""
    oauth = (home or Path.home()) / ".gemini/antigravity-cli/antigravity-oauth-token"
    return {"modelProvider": "", "useG1Credits": False, "agentMode": "", "toolPermission": "request-review",
            "disableSlashCommands": True,
            "permissions": {"allow": [], "ask": [],
                            "deny": ["command(*)", "write_file(*)", "execute_url(*)", "read_url(*)",
                                     "mcp(*)", f"read_file({oauth})"]},
            "statusLine": {"enabled": False}, "title": {"enabled": False},
            "showTips": False, "showFeedbackSurvey": False}


def parse_stream(stdout: bytes, clip_name: str | None = None) -> tuple[str, bool, str | None]:
    """Return (response_text, read_file_done, result_error) from agy stream-json output."""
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


def classify(stderr: str, result_error: str | None) -> AdapterErrorKind | None:
    blob = f"{stderr}\n{result_error or ''}".lower()
    if any(h in blob for h in _QUOTA_HINTS):
        return AdapterErrorKind.QUOTA
    if any(h in blob for h in _AUTH_HINTS):
        return AdapterErrorKind.AUTH
    return None


class AntigravityCliAdapter(AudioModelAdapter):
    name = "antigravity_cli"
    max_clip_seconds = 60.0
    billable = False   # uses the bot's own CLI login; useG1Credits is forced off

    def __init__(self, binary: str | None = None, model: str | None = None, *,
                 workspace_root: str = "/tmp", max_clip_seconds: float | None = None,
                 cleanup: Callable[[bytes], None] | None = None, nice: int = 10):
        self.binary = binary or os.environ.get("REI_GEMINI_BIN", "")
        self._model = model or os.environ.get("REI_LISTEN_MODEL", "Gemini 4 Carbon (Medium)")
        self.workspace_root = workspace_root
        if max_clip_seconds:
            self.max_clip_seconds = max_clip_seconds
        self.cleanup = cleanup          # e.g. rei_gemini.cleanup_conversation
        self.nice = nice

    @property
    def model_id(self) -> str:
        return self._model

    def available(self) -> tuple[bool, str]:
        if not self.binary:
            return False, "REI_GEMINI_BIN not set"
        if not (Path(self.binary).is_file() or shutil.which(self.binary)):
            return False, "agy binary not found"
        return True, ""

    async def analyze(self, clip_path: str, prompt: str, *, timeout: float) -> ModelOutput:
        ok, why = self.available()
        if not ok:
            raise AdapterError(AdapterErrorKind.UNAVAILABLE, why)
        workspace = Path(tempfile.mkdtemp(prefix="mce_listen_", dir=self.workspace_root))
        try:
            workspace.chmod(0o700)
            clip = workspace / ("clip" + Path(clip_path).suffix.lower())
            shutil.copyfile(clip_path, clip)
            clip.chmod(0o600)
            (workspace / "settings.json").write_text(json.dumps(agy_settings()), encoding="utf-8")
            # The CLI needs the path in the prompt to read it.
            full_prompt = prompt + f"\n\nAudio file to read with read_file: {clip}"
            line = json.dumps({"event": "user", "message": {"content": full_prompt}}, ensure_ascii=False) + "\n"
            env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG") if k in os.environ}
            argv = [self.binary, "--input-format", "stream-json", "--output-format", "stream-json",
                    "--settings", str(workspace / "settings.json"), "--disable-slash-commands",
                    "--print-timeout", f"{max(10, int(timeout) - 5)}s", "--model", self._model]
            if self.nice and shutil.which("nice"):
                argv = ["nice", "-n", str(self.nice), *argv]
            proc = await asyncio.create_subprocess_exec(
                *argv, cwd=workspace, env=env, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=2 ** 24)
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(line.encode("utf-8")), timeout)
            except asyncio.TimeoutError:
                if proc.returncode is None:
                    proc.kill()
                await proc.wait()
                raise AdapterError(AdapterErrorKind.TIMEOUT, f"agy exceeded {timeout:.0f}s") from None
            if self.cleanup:
                try:
                    self.cleanup(stdout)
                except Exception:
                    pass
            err_text = stderr.decode("utf-8", errors="replace")[-2000:]
            text, heard, result_error = parse_stream(stdout, clip.name)
            kind = classify(err_text, result_error)
            if kind:
                raise AdapterError(kind, (result_error or err_text.strip().splitlines()[-1:] or [""])[0][:200])
            if proc.returncode not in (0, None) and not text:
                raise AdapterError(AdapterErrorKind.TRANSIENT, f"agy exit {proc.returncode}")
            if not heard:
                raise AdapterError(AdapterErrorKind.NOT_HEARD, "no finished read_file step on the clip")
            if not text.strip():
                raise AdapterError(AdapterErrorKind.BAD_OUTPUT, "empty response")
            return ModelOutput(text=text, model_id=self._model, audio_consumed=True,
                               meta={"returncode": proc.returncode})
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
