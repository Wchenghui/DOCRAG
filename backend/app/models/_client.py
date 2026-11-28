from __future__ import annotations

import openai

from app.core.config import Settings
from app.core.errors import AppError

# openai SDK 自动重试 429/5xx 与连接错误；max_retries=2 合计 3 次尝试，
# 与旧 dashscope 封装的手写退避语义一致。
_CLIENT_MAX_RETRIES = 2
_CLIENT_TIMEOUT_SECONDS = 600.0


def resolve_client(settings: Settings, provider: str) -> openai.OpenAI:
    provider_config = settings.app.providers.get(provider)
    if provider_config is None:
        raise AppError(
            f"未注册的模型提供方：{provider}",
            code="unsupported_provider",
            status_code=500,
        )
    api_key = settings.api_key_for(provider)
    if not api_key:
        raise AppError(
            f"未配置 {provider_config.api_key_env}，无法调用 {provider} 模型",
            code="provider_not_configured",
            status_code=503,
        )
    return openai.OpenAI(
        base_url=provider_config.base_url,
        api_key=api_key,
        max_retries=_CLIENT_MAX_RETRIES,
        timeout=_CLIENT_TIMEOUT_SECONDS,
    )


def to_app_error(exc: Exception, *, code: str, prefix: str) -> AppError:
    # 密钥缺失等 AppError 直接透传，避免被二次包装成 502。
    if isinstance(exc, AppError):
        return exc
    if isinstance(exc, openai.APIStatusError):
        message = f"{prefix}：HTTP {exc.status_code} {exc.message}"
    elif isinstance(exc, openai.APIConnectionError):
        message = f"{prefix}：连接失败 {exc}"
    else:
        message = f"{prefix}：{exc}"
    return AppError(message, code=code, status_code=502)
