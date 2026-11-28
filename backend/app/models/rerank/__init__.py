from __future__ import annotations

from app.core.config import Settings
from app.core.errors import AppError
from app.domain.interfaces import Reranker
from app.models.rerank.openai import OpenAIReranker


def build_reranker(settings: Settings) -> Reranker:
    provider = settings.app.models.reranker.provider.lower()
    if provider not in settings.app.providers:
        raise AppError(
            f"暂不支持的重排提供方：{provider}",
            code="unsupported_reranker_provider",
            status_code=500,
        )
    return OpenAIReranker(settings)
