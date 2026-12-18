"""Content-addressed, size-capped on-disk audio cache.

Layout under ``cache_dir``::

    objects/<id[:2]>/<id>/original.<ext>   bytes as received (id = sha256 of these bytes)
    objects/<id[:2]>/<id>/normalized.wav   canonical mono PCM
    objects/<id[:2]>/<id>/segments/NNN.mp3 optional exported segments
    objects/<id[:2]>/<id>/manifest.json    AudioAsset (written last = commit marker)
    keys/<sha256(source key)>.json         source key -> content id
    staging/                               in-flight downloads (safe to wipe)
    jobs/                                  recovery journal

An object without ``manifest.json`` is incomplete and is ignored/removed by
:meth:`AudioCache.gc`. Writes are atomic (temp file + ``os.replace``) so a crash
never leaves a manifest that points at a half-written file.

Analysis results from other modules are *not* stored here: they are keyed by
``content_id`` in their own stores, so the audio cache can be evicted or the
audio model swapped without touching aesthetic or memory databases.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterator

from .models import AudioAsset

try:  # POSIX advisory locks; on Windows we fall back to a lock-file.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def key_digest(source_key: str) -> str:
    return hashlib.sha256(source_key.encode("utf-8")).hexdigest()


class AudioCache:
    def __init__(self, root: Path, max_bytes: int):
        self.root = Path(root)
        self.max_bytes = max_bytes
        for sub in ("objects", "keys", "staging", "jobs"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---- paths -------------------------------------------------------------
    @property
    def staging(self) -> Path:
        return self.root / "staging"

    @property
    def jobs_dir(self) -> Path:
        return self.root / "jobs"

    def object_dir(self, content_id: str) -> Path:
        if len(content_id) != 64 or not all(c in "0123456789abcdef" for c in content_id):
            raise ValueError("content_id must be a sha256 hex digest")
        return self.root / "objects" / content_id[:2] / content_id

    def manifest_path(self, content_id: str) -> Path:
        return self.object_dir(content_id) / "manifest.json"

    # ---- locking -----------------------------------------------------------
    @contextlib.contextmanager
    def lock(self, name: str, timeout: float = 600) -> Iterator[None]:
        """Inter-process lock so two workers never build the same object twice."""
        lock_dir = self.root / "locks"
        lock_dir.mkdir(exist_ok=True)
        path = lock_dir / f"{key_digest(name)[:32]}.lock"
        if fcntl is not None:
            with open(path, "a+") as fh:
                deadline = time.monotonic() + timeout
                while True:
                    try:
                        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"cache lock {name!r} busy")
                        time.sleep(0.1)
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
        else:  # pragma: no cover - Windows dev machines
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    break
                except FileExistsError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"cache lock {name!r} busy")
                    time.sleep(0.1)
            try:
                yield
            finally:
                path.unlink(missing_ok=True)

    # ---- lookup ------------------------------------------------------------
    def get(self, content_id: str, *, verify: bool = False) -> AudioAsset | None:
        try:
            data = json.loads(self.manifest_path(content_id).read_text(encoding="utf-8"))
            asset = AudioAsset.from_dict(data)
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return None
        if not asset.normalized_path.is_file() or not asset.original_path.is_file():
            return None
        if verify and sha256_file(asset.original_path) != content_id:
            return None
        self.touch(content_id)
        return asset

    def lookup_key(self, source_key: str) -> AudioAsset | None:
        try:
            ref = json.loads((self.root / "keys" / f"{key_digest(source_key)}.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
        return self.get(ref.get("content_id", ""))  if ref.get("content_id") else None

    def link_key(self, source_key: str, content_id: str) -> None:
        path = self.root / "keys" / f"{key_digest(source_key)}.json"
        _atomic_write_text(path, json.dumps({"source_key_sha256": key_digest(source_key), "content_id": content_id}))

    def touch(self, content_id: str) -> None:
        with contextlib.suppress(OSError):
            os.utime(self.manifest_path(content_id))

    # ---- commit ------------------------------------------------------------
    def commit(self, asset: AudioAsset) -> None:
        _atomic_write_text(self.manifest_path(asset.content_id), json.dumps(asset.to_dict(), ensure_ascii=False, indent=1))

    def remove(self, content_id: str) -> None:
        shutil.rmtree(self.object_dir(content_id), ignore_errors=True)

    # ---- housekeeping ------------------------------------------------------
    def _objects(self) -> Iterator[Path]:
        for shard in (self.root / "objects").iterdir():
            if shard.is_dir():
                yield from (p for p in shard.iterdir() if p.is_dir())

    @staticmethod
    def _size(path: Path) -> int:
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    def usage_bytes(self) -> int:
        return sum(self._size(p) for p in self._objects())

    def gc(self, *, stale_seconds: float = 3600, keep: set[str] | None = None) -> dict[str, int]:
        """Remove incomplete objects and stale staging files, then evict LRU to fit."""
        keep = keep or set()
        removed_incomplete = removed_lru = removed_staging = 0
        now = time.time()
        for entry in list(self.staging.iterdir()):
            if now - entry.stat().st_mtime > stale_seconds:
                shutil.rmtree(entry, ignore_errors=True) if entry.is_dir() else entry.unlink(missing_ok=True)
                removed_staging += 1
        complete: list[tuple[float, int, Path]] = []
        for obj in self._objects():
            manifest = obj / "manifest.json"
            if not manifest.is_file():
                if now - obj.stat().st_mtime > stale_seconds:
                    shutil.rmtree(obj, ignore_errors=True)
                    removed_incomplete += 1
                continue
            complete.append((manifest.stat().st_mtime, self._size(obj), obj))
        total = sum(size for _, size, _ in complete)
        for _, size, obj in sorted(complete):
            if total <= self.max_bytes:
                break
            if obj.name in keep:
                continue
            shutil.rmtree(obj, ignore_errors=True)
            total -= size
            removed_lru += 1
        return {
            "removed_incomplete": removed_incomplete,
            "removed_lru": removed_lru,
            "removed_staging": removed_staging,
            "usage_bytes": total,
        }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
