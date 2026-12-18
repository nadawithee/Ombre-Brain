"""Prompt for audio-understanding models. Asks for strict JSON with timestamped evidence.

The model sees only the audio clip: no title, artist or lyrics are given, so anything it
"knows" about the song would be a hallucination. Times are relative to the clip start;
the engine converts them to absolute song time.
"""
from __future__ import annotations

from .schema import EvidenceCategory

PROMPT_VERSION = "native-v1"

_CATEGORIES = ", ".join(c.value for c in EvidenceCategory)

PROMPT_TEMPLATE = """You are an audio analyst. Actually listen to the attached audio clip{file_hint}.
Describe ONLY what is audible in this clip. Do not guess the song title, artist, or anything
from outside knowledge. If you cannot hear audio, return {{"heard": false}} and nothing else.

The clip is {seconds:.0f} seconds long. All times are seconds from the START OF THIS CLIP
(0 to {seconds:.0f}); never give a time outside that range.

Return ONE JSON object, no markdown fences, with this shape:
{{
  "heard": true,
  "summary": "2-3 sentences in {language}",
  "evidence": [
    {{"start": 0.0, "end": 12.5, "category": "one of: {categories}",
      "observation": "concrete audible fact in {language}, e.g. which instrument enters, what changes",
      "confidence": 0.0-1.0}}
  ]
}}

Rules:
- 6 to 16 evidence items, ordered by time, each tied to a specific time span you heard.
- Prefer observable facts (an instrument enters, drums stop, vocal harmony appears, key change)
  over adjectives. Put feelings only under category "mood" and keep them brief.
- Lyrics: quote only words you clearly heard; otherwise say they are unclear. Never invent lyrics.
- Tempo: if you estimate BPM, say it is an estimate and give your confidence.
- Use low confidence (<0.5) whenever you are unsure. Saying "unclear" is better than guessing.
"""


def build_prompt(seconds: float, *, language: str = "Chinese", file_path: str | None = None) -> str:
    hint = f" (file: {file_path}; open it with your file-reading tool and listen)" if file_path else ""
    return PROMPT_TEMPLATE.format(file_hint=hint, seconds=seconds, language=language,
                                  categories=_CATEGORIES)
