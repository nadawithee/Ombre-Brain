"""测试辅助：假时钟与假 sleep（不真正等待）。"""


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    async def sleep(self, d):
        self.sleeps.append(d)
        self.t += d


GOOD = {"summary": "小调抒情", "claims": [
    {"text": "速度约 120 BPM", "kind": "inferred", "attribute": "tempo", "value": 120, "confidence": 0.8},
    {"text": "A 小调", "kind": "inferred", "attribute": "key", "value": "A minor", "confidence": 0.7},
    {"text": "1:01 进入高潮", "kind": "inferred", "attribute": "event", "value": "drop", "start": "1:01", "confidence": 0.8},
    {"text": "高潮处爆发力十足", "kind": "aesthetic", "start": "1:10", "evidence": "鼓与弦乐齐奏"},
]}

HALLUCINATED = {"summary": "大调舞曲", "claims": [
    {"text": "速度 95 BPM", "attribute": "tempo", "value": 95, "confidence": 0.95},
    {"text": "C# 大调", "attribute": "key", "value": "C# major", "confidence": 0.9},
    {"text": "0:10 爆发", "attribute": "event", "value": "climax", "start": "0:10", "confidence": 0.9},
    {"text": "4:30 吉他独奏", "attribute": "instrument", "value": "guitar", "start": "4:30", "confidence": 0.9},
]}
