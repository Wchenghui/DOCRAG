from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db import repository
from app.domain.interfaces import EmbeddingProvider
from app.domain.schemas import SearchHit
from app.indexing.faiss_store import FaissIndexStore

logger = get_logger(__name__)


@dataclass(frozen=True)
class DocumentRef:
    document_id: str
    file_name: str


class DenseRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        index_store: FaissIndexStore,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.index_store = index_store

    def search(
        self,
        session: Session,
        question: str,
        documents: Sequence[DocumentRef],
        *,
        top_k: int | None = None,
    ) -> list[SearchHit]:
        limit = top_k or self.settings.retrieval.dense_top_k
        limit = max(1, limit)
        if not documents:
            raise AppError(
                "没有可检索的文档", code="no_documents", status_code=409
            )
        current_signature = self.settings.index_signature()
        for document in documents:
            manifest = self.index_store.manifest(document.document_id)
            if manifest is None:
                raise AppError(
                    "文档索引不存在，请先重新索引",
                    code="index_missing",
                    status_code=409,
                    details={"document_id": document.document_id},
                )
            if manifest.get("index_signature") != current_signature:
                raise AppError(
                    "文档索引与当前 Embedding/切片配置不一致，请重新索引",
                    code="index_stale",
                    status_code=409,
                    details={"document_id": document.document_id},
                )

        query_vector = self.embedder.embed_query(question)
        per_document: list[tuple[str, float]] = []
        for document in documents:
            per_document.extend(
                self.index_store.search(
                    document.document_id,
                    query_vector,
                    limit,
                )
            )

        best_scores: dict[str, float] = {}
        for chunk_id, score in per_document:
            if chunk_id not in best_scores or score > best_scores[chunk_id]:
                best_scores[chunk_id] = score
        if not best_scores:
            raise AppError(
                "没有检索到相关内容", code="no_retrieval_hits", status_code=409
            )

        ordered = sorted(best_scores.items(), key=lambda item: item[1], reverse=True)
        top = ordered[:limit]
        chunks = repository.get_chunks_by_ids(session, [chunk_id for chunk_id, _ in top])
        hits: list[SearchHit] = []
        for chunk_id, score in top:
            chunk = chunks.get(chunk_id)
            if chunk is None:
                logger.warning("chunk %s referenced by index but missing in DB", chunk_id)
                continue
            hits.append(SearchHit(chunk=chunk, score=score, retrieval="dense"))
        return hits
