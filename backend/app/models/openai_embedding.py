from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import openai

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.models._client import resolve_client, to_app_error

logger = get_logger(__name__)

EMBEDDING_BATCH_SIZE = 10


class OpenAIEmbedding:
    provider = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        config = settings.app.models.embedding
        self._settings = settings
        self.provider_name = config.provider
        self.model_name = config.name
        self.dimension = config.dimension
        # 客户端惰性构造：未配置密钥时应用仍能启动，调用时才报 503。
        self._client: openai.OpenAI | None = None

    def _get_client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = resolve_client(self._settings, self.provider_name)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, EMBEDDING_BATCH_SIZE):
            batch = list(texts[start : start + EMBEDDING_BATCH_SIZE])
            vectors.extend(self._embed(batch))
            if total > EMBEDDING_BATCH_SIZE:
                logger.info(
                    "embedded %s/%s chunks with %s",
                    min(start + EMBEDDING_BATCH_SIZE, total),
                    total,
                    self.model_name,
                )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise AppError("查询内容为空", code="empty_query", status_code=400)
        return self._embed([text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # 不传 dimensions 与 text_type：前者是 OpenAI 可选参数但 text-embedding-v4
        # 默认维度即配置的 1024，后者是 DashScope 原生特有参数。
        try:
            response = self._get_client().embeddings.create(
                model=self.model_name,
                input=texts,
            )
        except Exception as exc:
            raise to_app_error(
                exc, code="embedding_failed", prefix="Embedding 调用失败"
            ) from exc
        return self._parse_embeddings(response, expected=len(texts))

    def _parse_embeddings(self, response: Any, *, expected: int) -> list[list[float]]:
        ordered: list[tuple[int, list[float]]] = []
        for item in response.data:
            vector = list(item.embedding)
            if len(vector) != self.dimension:
                raise AppError(
                    f"Embedding 维度不匹配：期望 {self.dimension}，实际 {len(vector)}",
                    code="embedding_dimension_mismatch",
                    status_code=502,
                )
            ordered.append((int(item.index), vector))
        ordered.sort(key=lambda pair: pair[0])
        vectors = [vector for _, vector in ordered]
        if len(vectors) != expected:
            raise AppError(
                f"Embedding 返回数量不匹配：期望 {expected}，实际 {len(vectors)}",
                code="embedding_response_invalid",
                status_code=502,
            )
        return vectors
