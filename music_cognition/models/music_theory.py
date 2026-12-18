"""调性、拍号、速度的比较工具（纯函数，便于测试与复用）。"""

from __future__ import annotations

import re
from typing import Optional

_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_KEY_RE = re.compile(
    r"(?<![A-Za-z])([A-G])\s*([#♯b♭]?)\s*"
    r"((?i:major|minor|maj|min|ionian|aeolian)|m(?![a-z])|大调|小调|大|小)?(?![a-z])"
)


def parse_key(text: Optional[str], default_mode: Optional[str] = None) -> Optional[tuple[int, Optional[str]]]:
    """'A minor' / 'Am' / 'F#大调' / 'B♭' → (pitch_class, 'major'|'minor'|None)。"""
    if not text:
        return None
    matches = list(_KEY_RE.finditer(str(text)))
    if not matches:
        return None
    # 优先选带调式或升降号的匹配（避免英文冠词 "A song in E minor" 误判）
    m = next((x for x in matches if x.group(3) or x.group(2)), matches[0])
    letter, acc, mode = m.group(1).upper(), m.group(2), (m.group(3) or "")
    pc = _PC[letter]
    if acc in ("#", "♯"):
        pc += 1
    elif acc in ("b", "♭"):
        pc -= 1
    mode_l = mode.lower()
    if mode_l in ("minor", "min", "m", "小调", "小", "aeolian") or mode == "m":
        md: Optional[str] = "minor"
    elif mode_l in ("major", "maj", "大调", "大", "ionian"):
        md = "major"
    else:
        md = normalize_mode(default_mode)
    return pc % 12, md


def normalize_mode(m: Optional[str]) -> Optional[str]:
    if not m:
        return None
    s = str(m).strip().lower()
    if s in ("minor", "min", "m", "小调", "小", "aeolian"):
        return "minor"
    if s in ("major", "maj", "大调", "大", "ionian"):
        return "major"
    return None


def key_relation(claimed: tuple[int, Optional[str]], detected: tuple[int, Optional[str]]) -> str:
    """返回 same / relative / parallel / fifth / same_tonic_unknown_mode / different。"""
    cpc, cm = claimed
    dpc, dm = detected
    if cm is None or dm is None:
        return "same_tonic_unknown_mode" if cpc == dpc else (
            "fifth" if (cpc - dpc) % 12 in (5, 7) else "different")
    if cpc == dpc and cm == dm:
        return "same"
    if cpc == dpc:
        return "parallel"
    # 关系大小调：C major ↔ A minor
    if cm != dm:
        major_pc, minor_pc = (cpc, dpc) if cm == "major" else (dpc, cpc)
        if (major_pc - minor_pc) % 12 == 3:
            return "relative"
    if cm == dm and (cpc - dpc) % 12 in (5, 7):
        return "fifth"
    return "different"


def tempo_relation(claimed: float, detected: float, tol: float = 0.06) -> tuple[str, float]:
    """返回 (relation, 相对误差)。relation ∈ same / octave（半/倍速）/ triplet（2:3）/ different。"""
    if claimed <= 0 or detected <= 0:
        return "different", 1.0
    best = ("different", abs(claimed - detected) / detected)
    for ratio, rel in ((1.0, "same"), (2.0, "octave"), (0.5, "octave"), (1.5, "triplet"), (2 / 3, "triplet")):
        err = abs(claimed - detected * ratio) / (detected * ratio)
        if err <= tol and (best[0] == "different" or err < best[1] or rel == "same"):
            best = (rel, err)
            if rel == "same":
                break
    return best


def parse_time_signature(v) -> Optional[tuple[int, int]]:
    if v is None:
        return None
    m = re.search(r"(\d+)\s*/\s*(\d+)", str(v))
    return (int(m.group(1)), int(m.group(2))) if m else None


def time_signature_relation(a: tuple[int, int], b: tuple[int, int]) -> str:
    if a == b:
        return "same"
    compound = {(3, 4): "triple", (6, 8): "triple", (2, 4): "duple", (4, 4): "duple", (2, 2): "duple", (12, 8): "duple"}
    if compound.get(a) and compound.get(a) == compound.get(b):
        return "related"
    return "different"
