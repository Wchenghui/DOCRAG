from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol

from app.domain.schemas import ParsedDocument


class DocumentParser(Protocol):
    mode: str

    async def parse(self, file_path: Path) -> ParsedDocument: ...

    async def health_check(self) -> bool: ...


class EmbeddingProvider(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class ChatProvider(Protocol):
    model_name: str

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]: ...

    def complete(self, messages: list[dict[str, str]]) -> str: ...


class Reranker(Protocol):
    model_name: str

    def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        """返回 (候选下标, 相关性分数)，按分数从高到低排序。"""
        ...


class VisionProvider(Protocol):
    model_name: str

    def describe_image(self, image_path: Path, *, prompt: str) -> str:
        """返回图片的中文描述，供上下文与引用展示。"""
        ...


class IndexStore(Protocol):
    def build(
        self,
        document_id: str,
        chunk_ids: list[str],
        vectors: list[list[float]],
        metadata: dict,
    ) -> dict: ...

    def search(
        self, document_id: str, query_vector: list[float], top_k: int
    ) -> list[tuple[str, float]]: ...

    def manifest(self, document_id: str) -> dict | None: ...
