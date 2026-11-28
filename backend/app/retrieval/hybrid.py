from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db import repository
from app.domain.interfaces import EmbeddingProvider, Reranker
from app.domain.schemas import SearchHit
from app.indexing.bm25_store import BM25IndexStore
from app.indexing.faiss_store import FaissIndexStore
from app.retrieval.dense import DenseRetriever, DocumentRef
from app.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from app.retrieval.reranker import rerank_hits

logger = get_logger(__name__)

BM25_REBUILDABLE_CODES = {
    "bm25_index_missing",
    "bm25_index_stale",
    "bm25_index_invalid",
}


@dataclass
class RetrievalOutcome:
    hits: list[SearchHit]
    trace: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    bm25_used: bool = False
    bm25_error: str | None = None
    rerank_used: bool = False
    rerank_error: str | None = None
    rerank_ms: int = 0
    rerank_candidates: int = 0


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        index_store: FaissIndexStore,
        bm25_store: BM25IndexStore,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.dense = DenseRetriever(settings, embedder, index_store)
        self.bm25_store = bm25_store
        self.reranker = reranker

    def search(
        self,
        session: Session,
        question: str,
        documents: Sequence[DocumentRef],
        *,
        top_k: int | None = None,
        enable_bm25: bool = False,
        enable_rerank: bool = False,
    ) -> RetrievalOutcome:
        final_limit = max(1, top_k or self.settings.retrieval.dense_top_k)
        # 候选池同时受 BM25 融合倍数与重排倍数约束，最终统一截断到 final_limit。
        candidate_limit = final_limit
        if enable_bm25:
            candidate_limit = max(
                candidate_limit,
                final_limit * self.settings.bm25.candidate_multiplier,
            )
            candidate_limit = min(
                candidate_limit, self.settings.bm25.max_candidate_k
            )
        if enable_rerank:
            candidate_limit = max(
                candidate_limit,
                final_limit * self.settings.rerank.candidate_multiplier,
            )
            candidate_limit = min(
                candidate_limit, self.settings.rerank.max_candidate_k
            )

        dense_hits: list[SearchHit] = []
        try:
            dense_hits = self.dense.search(
                session, question, documents, top_k=candidate_limit
            )
        except AppError as exc:
            if exc.code != "no_retrieval_hits":
                raise

        bm25_items: list[tuple[str, float]] = []
        bm25_used = False
        bm25_error: str | None = None
        if enable_bm25:
            try:
                bm25_items = self._search_bm25(
                    session, question, documents, candidate_limit
                )
                bm25_used = True
            except Exception as exc:  # noqa: BLE001 - 扩展失败必须回退基础 Dense
                bm25_error = exc.message if isinstance(exc, AppError) else str(exc)
                bm25_error = bm25_error or exc.__class__.__name__
                logger.warning(
                    "bm25 retrieval failed, fallback to dense: %s", bm25_error
                )
                if not dense_hits:
                    raise AppError(
                        "没有检索到相关内容",
                        code="no_retrieval_hits",
                        status_code=409,
                    ) from exc

        if bm25_used:
            channels = {
                "dense": [(hit.chunk.chunk_id, hit.score) for hit in dense_hits],
                "bm25": bm25_items,
            }
            fused = reciprocal_rank_fusion(
                channels,
                rrf_k=self.settings.bm25.rrf_k,
                limit=candidate_limit,
            )
            if not fused:
                raise AppError(
                    "没有检索到相关内容", code="no_retrieval_hits", status_code=409
                )
            candidate_ids = {
                chunk_id for items in channels.values() for chunk_id, _ in items
            }
            chunks = repository.get_chunks_by_ids(session, list(candidate_ids))
            hits = _fused_hits(fused, chunks)
            trace = _fusion_trace(
                channels, fused, chunks, candidate_limit
            )
        else:
            hits = dense_hits
            trace = {"dense": _dense_trace(dense_hits)} if dense_hits else {}

        if not hits:
            raise AppError(
                "没有检索到相关内容", code="no_retrieval_hits", status_code=409
            )

        rerank_used = False
        rerank_error: str | None = None
        rerank_ms = 0
        rerank_candidates = 0
        if enable_rerank:
            rerank_outcome = rerank_hits(
                hits,
                question,
                self.reranker,
                top_k=final_limit,
                max_doc_chars=self.settings.rerank.max_doc_chars,
            )
            hits = rerank_outcome.hits
            rerank_used = rerank_outcome.used
            rerank_error = rerank_outcome.error
            rerank_ms = rerank_outcome.latency_ms
            rerank_candidates = rerank_outcome.candidates
            if rerank_outcome.trace:
                trace["rerank"] = rerank_outcome.trace
        else:
            hits = hits[:final_limit]

        return RetrievalOutcome(
            hits=hits,
            trace=trace,
            bm25_used=bm25_used,
            bm25_error=bm25_error,
            rerank_used=rerank_used,
            rerank_error=rerank_error,
            rerank_ms=rerank_ms,
            rerank_candidates=rerank_candidates,
        )

    def _search_bm25(
        self,
        session: Session,
        question: str,
        documents: Sequence[DocumentRef],
        limit: int,
    ) -> list[tuple[str, float]]:
        per_document: list[tuple[str, float]] = []
        for document in documents:
            chunks = repository.get_chunks(session, document.document_id)
            chunk_ids = [chunk.chunk_id for chunk in chunks]
            texts = [chunk.content for chunk in chunks]
            # 索引文件存在不代表内容最新：正文可能被重新解析改写而 ID 不变。
            if not self.bm25_store.matches(
                document.document_id,
                chunk_ids,
                texts,
                chunker_version=self.settings.chunker.version,
            ):
                per_document.extend(
                    self._rebuild_bm25(
                        session, document.document_id, question, limit, chunks=chunks
                    )
                )
                continue
            try:
                items = self.bm25_store.search(
                    document.document_id, question, limit
                )
            except AppError as exc:
                if exc.code not in BM25_REBUILDABLE_CODES:
                    raise
                items = self._rebuild_bm25(
                    session, document.document_id, question, limit, chunks=chunks
                )
            per_document.extend(items)

        best_scores: dict[str, float] = {}
        for chunk_id, score in per_document:
            if chunk_id not in best_scores or score > best_scores[chunk_id]:
                best_scores[chunk_id] = score
        ordered = sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))
        return ordered[:limit]

    def _rebuild_bm25(
        self,
        session: Session,
        document_id: str,
        question: str,
        limit: int,
        *,
        chunks=None,
    ) -> list[tuple[str, float]]:
        if chunks is None:
            chunks = repository.get_chunks(session, document_id)
        if not chunks:
            raise AppError(
                "文档没有可用于 BM25 的切片",
                code="bm25_no_chunks",
                status_code=409,
                details={"document_id": document_id},
            )
        logger.info(
            "rebuilding bm25 index document=%s chunks=%s", document_id, len(chunks)
        )
        self.bm25_store.build(
            document_id,
            [chunk.chunk_id for chunk in chunks],
            [chunk.content for chunk in chunks],
            chunker_version=self.settings.chunker.version,
        )
        return self.bm25_store.search(document_id, question, limit)


def _fused_hits(
    fused: Sequence[FusedCandidate], chunks: dict
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for candidate in fused:
        chunk = chunks.get(candidate.chunk_id)
        if chunk is None:
            logger.warning(
                "chunk %s referenced by retrieval but missing in DB",
                candidate.chunk_id,
            )
            continue
        hits.append(
            SearchHit(
                chunk=chunk,
                score=candidate.score,
                retrieval="hybrid",
                retrieval_scores={
                    **candidate.scores,
                    "rrf": candidate.score,
                },
                retrieval_ranks=dict(candidate.ranks),
            )
        )
    return hits


def _dense_trace(hits: Sequence[SearchHit]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": hit.chunk.chunk_id,
            "rank": rank,
            "score": round(hit.score, 6),
            **_chunk_summary(hit.chunk),
        }
        for rank, hit in enumerate(hits, start=1)
    ]


def _fusion_trace(
    channels: dict[str, list[tuple[str, float]]],
    fused: Sequence[FusedCandidate],
    chunks: dict,
    limit: int,
) -> dict[str, list[dict[str, Any]]]:
    trace: dict[str, list[dict[str, Any]]] = {}
    for channel, items in channels.items():
        entries: list[dict[str, Any]] = []
        for rank, (chunk_id, score) in enumerate(items[:limit], start=1):
            chunk = chunks.get(chunk_id)
            if chunk is None:
                continue
            entries.append(
                {
                    "chunk_id": chunk_id,
                    "rank": rank,
                    "score": round(float(score), 6),
                    **_chunk_summary(chunk),
                }
            )
        trace[channel] = entries

    fused_entries: list[dict[str, Any]] = []
    for rank, candidate in enumerate(fused, start=1):
        chunk = chunks.get(candidate.chunk_id)
        if chunk is None:
            continue
        fused_entries.append(
            {
                "chunk_id": candidate.chunk_id,
                "rank": rank,
                "score": round(candidate.score, 6),
                "scores": {
                    key: round(value, 6)
                    for key, value in candidate.scores.items()
                },
                "ranks": dict(candidate.ranks),
                **_chunk_summary(chunk),
            }
        )
    trace["fused"] = fused_entries
    return trace


def _chunk_summary(chunk) -> dict[str, Any]:
    return {
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "section": "/".join(chunk.section_path),
        "content": chunk.content[:400],
    }
