from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx

from app.core.config import Settings
from app.core.errors import AppError
from app.models._client import to_app_error


class OpenAIReranker:
    provider = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        config = settings.app.models.reranker
        self._settings = settings
        self.provider_name = config.provider
        self.model_name = config.name
        # 客户端惰性构造：未配置密钥时应用仍能启动，调用时才报 503。
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            # openai SDK 全版本不含 rerank 资源，此端点用 httpx 手写（见设计 spec 附录 A）。
            provider_config = self._settings.app.providers.get(self.provider_name)
            if provider_config is None:
                raise AppError(
                    f"未注册的模型提供方：{self.provider_name}",
                    code="unsupported_provider",
                    status_code=500,
                )
            api_key = self._settings.api_key_for(self.provider_name)
            if not api_key:
                raise AppError(
                    f"未配置 {provider_config.api_key_env}，无法调用 {self.provider_name} 模型",
                    code="provider_not_configured",
                    status_code=503,
                )
            self._client = httpx.Client(
                base_url=provider_config.base_url,
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=60.0,
            )
        return self._client

    def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        list_documents = list(documents)
        limit = max(1, min(top_n or len(list_documents), len(list_documents)))
        try:
            response = self._get_client().post(
                "/rerank",
                json={
                    "model": self.model_name,
                    "query": query,
                    "documents": list_documents,
                    "top_n": limit,
                    "return_documents": False,
                },
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise to_app_error(exc, code="rerank_failed", prefix="重排调用失败") from exc
        return self._parse_results(payload, document_count=len(list_documents))

    def _parse_results(
        self, payload: Any, *, document_count: int
    ) -> list[tuple[int, float]]:
        # 兼容 OpenAI /rerank 响应：results[{index, relevance_score}]。
        results = payload.get("results") if isinstance(payload, dict) else None
        if not results:
            raise AppError(
                "重排返回结果为空或格式不合法",
                code="rerank_response_invalid",
                status_code=502,
            )
        ranked: list[tuple[int, float]] = []
        seen: set[int] = set()
        for item in results:
            try:
                index = int(item["index"])
                score = float(item["relevance_score"])
            except (TypeError, ValueError, KeyError):
                continue
            # 越界或重复下标说明响应不可信，直接跳过，避免错配切片。
            if index < 0 or index >= document_count or index in seen:
                continue
            seen.add(index)
            ranked.append((index, score))
        if not ranked:
            raise AppError(
                "重排返回结果为空或格式不合法",
                code="rerank_response_invalid",
                status_code=502,
            )
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked
