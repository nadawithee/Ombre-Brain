"""音乐模型层测试夹具：合成的客观特征 + 临时音频文件。全部离线。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from music_cognition.models.schema import ObjectiveFeatures  # noqa: E402

HOP = 0.5


def _rms_curve():
    """0-30 安静 / 30-60 渐强 / 60-90 高潮 / 90-100 静音 / 100-200 中等。"""
    out = []
    t = 0.0
    while t < 200:
        if t < 30:
            v = 0.1
        elif t < 60:
            v = 0.1 + 0.7 * (t - 30) / 30
        elif t < 90:
            v = 0.9
        elif t < 100:
            v = 0.02
        else:
            v = 0.5
        out.append(v)
        t += HOP
    return out


@pytest.fixture
def features():
    return ObjectiveFeatures(
        duration_s=200.0,
        tempo_bpm=120.0,
        tempo_confidence=0.9,
        key="A",
        mode="minor",
        key_confidence=0.8,
        time_signature="4/4",
        rms=_rms_curve(),
        rms_hop_s=HOP,
        segments=[{"start": 0, "end": 30, "label": "A"}, {"start": 30, "end": 60, "label": "B"},
                  {"start": 60, "end": 90, "label": "C"}, {"start": 90, "end": 100, "label": "D"},
                  {"start": 100, "end": 200, "label": "E"}],
        vocal_probability=0.9,
        instrument_probs={"piano": 0.8, "guitar": 0.02, "strings": 0.4},
        source="test",
    )


@pytest.fixture
def audio_file(tmp_path):
    p = tmp_path / "song.mp3"
    p.write_bytes(b"ID3" + b"\x00" * 2048)
    return p


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """保证测试绝不发起真实网络请求（无第三方费用）。"""
    import socket

    def guard(*a, **k):
        raise RuntimeError("network access is forbidden in music model tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    for var in ("GEMINI_API_KEY", "MUSIC_OAI_BASE_URL", "MUSIC_OAI_MODEL", "MUSIC_ALLOW_PAID", "MUSIC_MODEL_CHAIN"):
        monkeypatch.delenv(var, raising=False)
