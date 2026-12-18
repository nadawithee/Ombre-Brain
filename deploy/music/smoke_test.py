"""
端到端冒烟测试（只用标准库）：生成 3 秒正弦波 WAV → 上传到网关 → 等 worker 处理完。

    python deploy/music/smoke_test.py --url http://127.0.0.1:8100 --token $MUSIC_API_TOKEN
"""
import argparse
import io
import json
import math
import struct
import sys
import time
import urllib.request
import wave


def make_wav(seconds=3.0, freq=440.0, sr=22050) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / sr)))
                               for i in range(int(seconds * sr))))
    return buf.getvalue()


def call(url, token, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", **(headers or {})})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--token", required=True)
    ap.add_argument("--kind", default="probe")
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    job = call(f"{a.url}/v1/jobs?kind={a.kind}&filename=smoke.wav&dedupe=0", a.token, "POST",
               make_wav(), {"Content-Type": "application/octet-stream"})["job"]
    print("submitted", job["id"])
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        job = call(f"{a.url}/v1/jobs/{job['id']}", a.token)["job"]
        print(f"  {job['status']:<10} {job['progress']:.0%} {job.get('progress_note') or ''}")
        if job["status"] in ("succeeded", "failed", "cancelled"):
            print(json.dumps(job["result"] or job["error"], ensure_ascii=False, indent=2))
            return 0 if job["status"] == "succeeded" else 1
        time.sleep(1)
    print("timed out")
    return 2


if __name__ == "__main__":
    sys.exit(main())
