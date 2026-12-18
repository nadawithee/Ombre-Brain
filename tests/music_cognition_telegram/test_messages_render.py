from music_cognition.telegram import messages as m
from music_cognition.telegram.render import pack, render_progress, render_result
from music_cognition.telegram.schema import AnalysisResult

from .conftest import audio_message


def test_audio_with_listen_caption_and_range():
    req = m.music_request(audio_message(caption="/listen 1:10-2:30 重听"))
    assert req.audio.file_id == "FILE" and req.audio.kind == "audio"
    assert req.options == {"start": 70.0, "end": 150.0, "force": True}


def test_plain_audio_only_with_auto_audio():
    msg = audio_message()
    assert m.music_request(msg) is None
    assert m.music_request(msg, auto_audio=True).command == "auto"


def test_voice_not_auto_but_reply_command_works():
    voice = {"message_id": 3, "chat": {"id": 1}, "voice": {"file_id": "V", "duration": 5}}
    assert m.music_request(voice, auto_audio=True) is None
    reply = {"message_id": 4, "chat": {"id": 1}, "text": "/listen@ReiBot 全曲", "reply_to_message": voice}
    req = m.music_request(reply)
    assert req.audio.kind == "voice" and req.audio.message_id == 3 and req.options == {"full": True}


def test_audio_document_detected_by_mime_or_extension():
    doc = {"message_id": 1, "chat": {"id": 1}, "caption": "#听",
           "document": {"file_id": "D", "file_name": "take2.FLAC", "mime_type": "application/octet-stream"}}
    assert m.music_request(doc).audio.kind == "document"
    pdf = {"message_id": 1, "chat": {"id": 1}, "caption": "/listen",
           "document": {"file_id": "P", "file_name": "score.pdf", "mime_type": "application/pdf"}}
    assert m.music_request(pdf) is None
    assert m.is_bare_listen_command(pdf)


def test_invalid_range_ignored():
    assert m.parse_options("/listen 2:00-1:00") == {}


RESULT = {
    "summary": "安静、克制的钢琴独奏",
    "detected": [{"label": "速度", "value": "66 BPM", "confidence": 0.9, "source": "librosa"}],
    "inferred": [{"label": "乐器", "value": ["钢琴"], "confidence": 87,
                  "evidence": [{"start": 12, "end": 30.5, "note": "主旋律"}], "source": "gemini-x"}],
    "aesthetic": [{"label": "感受", "value": "<像月光>", "confidence": 0.6}],
    "warnings": ["模型提到的弦乐在音频中未检测到"],
    "meta": {"analyzed_range": [0, 120], "duration": 300, "models": {"listen": "gemini-x"}},
}
JOB = {"id": 9, "title": "Clair de Lune", "performer": "Debussy"}


def test_result_sections_are_separate_and_ordered():
    [text] = render_result(JOB, RESULT)
    i_det, i_inf, i_aes = text.index("🔬 实际检测"), text.index("🧠 模型推断"), text.index("💭 主观审美")
    assert i_det < text.index("66 BPM") < i_inf < text.index("钢琴", i_inf) < i_aes < text.index("像月光")
    assert "置信度 87%" in text  # percentages normalised
    assert "置信度 90%" not in text  # detected values don't show model confidence
    assert "<code>0:12–0:30</code>" in text
    assert "实际听了 0:00–2:00" in text and "全长 5:00" in text
    assert "&lt;像月光&gt;" in text  # escaped
    assert "概要（综合推断，非检测）" in text
    assert "⚠️" in text and "listen: gemini-x" in text


def test_aesthetics_module_shape_is_accepted():
    raw = {
        "layers": {"detected": [{"descriptor": "tempo", "value": 0.4, "source": "librosa", "t_start": 3, "t_end": 9}],
                   "inferred": [{"descriptor": "mood", "value": 0.7, "confidence": 0.5, "source": "m"}]},
        "subjective": {"stance_zh": "喜欢", "score": 0.72, "confidence": 0.4, "taste_version": 3,
                       "reasons": ["和声处理很节制"]},
        "warnings": ["tempo: 检测值与模型推断不一致"],
    }
    r = AnalysisResult.from_dict(raw)
    assert r.detected[0].label == "tempo" and r.detected[0].evidence[0].end == 9
    assert r.aesthetic[0].value == "喜欢（0.72）" and r.aesthetic[0].source == "taste v3"
    assert r.aesthetic[1].value == "和声处理很节制"


def test_long_results_are_split_under_limit():
    big = {"inferred": [{"label": f"段落{i}", "value": "很长的描述" * 40} for i in range(60)]}
    chunks = render_result(JOB, big)
    assert len(chunks) > 1 and all(len(c) <= 4096 for c in chunks)
    assert chunks[0].startswith("🎼")


def test_pack_hard_truncates_giant_line():
    out = pack(["x" * 10000], limit=100)
    assert all(len(c) <= 100 for c in out)


def test_progress_rendering_states():
    job = {"id": 1, "file_name": "a.mp3", "status": "queued", "stage": "", "progress": 0}
    assert "前面还有 2 首" in render_progress(job, queue_position=3)
    job.update(status="running", stage="model", progress=45, detail="第 2/4 段")
    text = render_progress(job)
    assert "45%" in text and "模型聆听分析" in text and "第 2/4 段" in text and "/music_cancel 1" in text
    job.update(status="failed", error="坏文件")
    assert "坏文件" in render_progress(job) and "/music_retry 1" in render_progress(job)


def test_conversation_note_is_plain_and_labelled():
    from music_cognition.telegram.render import conversation_note

    note = conversation_note({**JOB, "caption": "这首怎么样"}, RESULT)
    assert "<b>" not in note and "<像月光>" in note
    assert "不是新指令" in note and "这首怎么样" in note and "🔬 实际检测" in note
    assert len(conversation_note(JOB, RESULT, max_chars=50)) == 50
