"""HTTP 状态码 → 适配器错误类型的统一映射。"""

from __future__ import annotations

import httpx

from ..errors import (
    AdapterError,
    PermanentError,
    QuotaExceeded,
    RateLimited,
    Unavailable,
    UnsupportedInput,
)

_QUOTA_HINTS = ("billing", "per day", "perday", "daily", "quota exceeded for quota metric", "insufficient_quota")


def raise_for_status(resp: httpx.Response, adapter: str) -> None:
    if resp.status_code < 400:
        return
    body = resp.text[:500]
    low = body.lower()
    retry_after = _retry_after(resp)
    code = resp.status_code
    if code == 429:
        if any(h in low for h in _QUOTA_HINTS):
            raise QuotaExceeded(body, adapter=adapter)
        raise RateLimited(body, adapter=adapter, retry_after_s=retry_after)
    if code == 413:
        raise UnsupportedInput(f"payload too large: {body}", adapter=adapter)
    if code in (400, 422) and ("mime" in low or "audio" in low or "format" in low or "too long" in low):
        raise UnsupportedInput(body, adapter=adapter)
    if code in (401, 403):
        raise PermanentError(f"auth/permission error {code}: {body}", adapter=adapter)
    if code == 408 or code >= 500:
        raise Unavailable(f"{code}: {body}", adapter=adapter, retry_after_s=retry_after)
    if 400 <= code < 500:
        raise PermanentError(f"{code}: {body}", adapter=adapter)
    raise AdapterError(f"{code}: {body}", adapter=adapter)  # pragma: no cover


def _retry_after(resp: httpx.Response) -> float | None:
    v = resp.headers.get("retry-after")
    try:
        return float(v) if v else None
    except ValueError:
        return None
