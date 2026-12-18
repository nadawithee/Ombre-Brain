import sys
import types
from pathlib import Path

import pytest

from music_cognition.runtime import resources as r


def _write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_cgroup_v2_limits(tmp_path):
    _write(tmp_path / "memory.max", "268435456\n")
    _write(tmp_path / "memory.current", "104857600\n")
    _write(tmp_path / "meminfo", "MemTotal: 1000000 kB\nMemAvailable: 900000 kB\n")
    snap = r.snapshot(str(tmp_path), str(tmp_path / "meminfo"), str(tmp_path / "nope"))
    assert snap.limit_bytes == 256 * 1048576
    assert snap.available_bytes == 156 * 1048576
    assert snap.as_mb()["limit_bytes"] == 256.0


def test_cgroup_unlimited_falls_back_to_meminfo(tmp_path):
    _write(tmp_path / "memory.max", "max\n")
    _write(tmp_path / "meminfo", "MemTotal: 2048000 kB\nMemAvailable: 1024000 kB\n")
    snap = r.snapshot(str(tmp_path), str(tmp_path / "meminfo"), str(tmp_path / "nope"))
    assert snap.limit_bytes == 2048000 * 1024
    assert snap.available_bytes == 1024000 * 1024


def test_cgroup_v1(tmp_path):
    _write(tmp_path / "memory" / "memory.limit_in_bytes", str(512 * 1048576))
    assert r.cgroup_memory_limit_bytes(str(tmp_path)) == 512 * 1048576
    _write(tmp_path / "memory" / "memory.limit_in_bytes", str(1 << 62))  # v1 的「无限制」
    assert r.cgroup_memory_limit_bytes(str(tmp_path)) is None


def test_ensure_available():
    snap = r.MemorySnapshot(None, None, 100 * 1048576, None)
    r.ensure_available(50, snap)
    with pytest.raises(r.MemoryPressure):
        r.ensure_available(200, snap)
    r.ensure_available(10_000, r.MemorySnapshot(None, None, None, None))  # 未知时放行


def test_heavy_module_guard(monkeypatch):
    monkeypatch.delitem(sys.modules, "librosa", raising=False)
    r.assert_lightweight_process()
    monkeypatch.setitem(sys.modules, "librosa", types.ModuleType("librosa"))
    with pytest.raises(RuntimeError, match="librosa"):
        r.assert_lightweight_process()


def test_gateway_modules_do_not_import_heavy_deps():
    """网关依赖链本身不得引入任何重依赖（在干净子进程里验证）。"""
    import subprocess
    code = ("import sys, music_cognition.runtime.gateway_app as g; "
            "from music_cognition.runtime.resources import loaded_heavy_modules as h; "
            "print(','.join(h()))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=str(Path(__file__).resolve().parents[2]))
    assert out.stdout.strip() == ""
