"""适配器错误分类。路由器依据 ``retriable`` / ``fallback`` 决定重试还是降级。"""

from __future__ import annotations


class AdapterError(Exception):
    retriable = False   # 同一适配器稍后重试可能成功
    fallback = True     # 应当降级到下一个适配器

    def __init__(self, message: str = "", *, adapter: str = "", retry_after_s: float | None = None):
        super().__init__(message)
        self.adapter = adapter
        self.retry_after_s = retry_after_s


class RateLimited(AdapterError):
    retriable = True


class AdapterTimeout(AdapterError):
    retriable = True


class Unavailable(AdapterError):
    """5xx / 网络错误 / 服务过载。"""
    retriable = True


class QuotaExceeded(AdapterError):
    """免费额度或预算耗尽：不重试，直接降级。"""


class NotConfigured(AdapterError):
    """缺少 API key 等：直接跳过。"""


class UnsupportedInput(AdapterError):
    """音频过长、格式不支持、文件过大等。"""


class InvalidResponse(AdapterError):
    """模型返回了无法解析的内容（空响应、被安全过滤、非 JSON）。重试一次常有效。"""
    retriable = True


class ContentBlocked(AdapterError):
    """被安全策略拦截（如歌词）。换模型可能可以。"""


class PermanentError(AdapterError):
    """4xx 参数错误、模型名失效等：重试无意义。"""


class AllAdaptersFailed(Exception):
    def __init__(self, attempts):
        self.attempts = attempts
        detail = "; ".join(f"{a.adapter}: {a.error_type}({a.error})" for a in attempts)
        super().__init__(f"所有音频理解适配器均失败 / all adapters failed: {detail}")
