from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.interfaces import Reranker
from app.domain.schemas import SearchHit

logger = get_logger(__name__)


@dataclass
class RerankOutcome:
    hits: list[SearchHit] = field(default_factory=list)
    used: bool = False
    error: str | None = None
    latency_ms: int = 0
    candidates: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)


def rerank_hits(
    hits: Sequence[SearchHit],
    query: str,
    reranker: Reranker | None,
    *,
    top_k: int,
    max_doc_chars: int,
) -> RerankOutcome:
    """对候选重排；任何失败都回退原顺序的前 Top-K，保证主链路可用。"""
    candidates = list(hits)
    limit = max(1, top_k)
    if not candidates:
        return RerankOutcome(error="empty_candidates")
    if reranker is None:
        return RerankOutcome(
            hits=candidates[:limit],
            candidates=len(candidates),
            error="reranker_unavailable",
        )

    started = time.perf_counter()
    documents = [
        hit.chunk.content[: max(1, max_doc_chars)] for hit in candidates
    ]
    try:
        ranking = reranker.rerank(query, documents, top_n=min(limit, len(candidates)))
    except Exception as exc:  # noqa: BLE001 - 扩展失败必须回退基础召回
        message = exc.message if isinstance(exc, AppError) else str(exc)
        message = message or exc.__class__.__name__
        logger.warning("rerank failed, fallback to recall order: %s", message)
        return RerankOutcome(
            hits=candidates[:limit],
            latency_ms=_elapsed_ms(started),
            candidates=len(candidates),
            error=message,
        )

    latency_ms = _elapsed_ms(started)
    ranked_hits: list[SearchHit] = []
    trace: list[dict[str, Any]] = []
    selected: set[int] = set()
    for after_rank, (index, score) in enumerate(ranking, start=1):
        if index < 0 or index >= len(candidates) or index in selected:
            continue
        selected.add(index)
        base = candidates[index]
        reranked = base.model_copy(
            update={
                "score": float(score),
                "retrieval": "rerank",
                "retrieval_scores": {
                    **base.retrieval_scores,
                    "rerank": float(score),
                },
                "retrieval_ranks": {
                    **base.retrieval_ranks,
                    "rerank": after_rank,
                },
            }
        )
        ranked_hits.append(reranked)
        trace.append(
            _trace_entry(
                base=base,
                final=reranked,
                before_rank=index + 1,
                after_rank=after_rank,
                rerank_score=float(score),
            )
        )
        if len(ranked_hits) >= limit:
            break

    # 模型返回条数不足时，用未入选候选按原召回顺序补齐，避免上下文无故变短。
    if len(ranked_hits) < limit:
        for index, base in enumerate(candidates):
            if index in selected:
                continue
            ranked_hits.append(base)
            trace.append(
                _trace_entry(
                    base=base,
                    final=base,
                    before_rank=index + 1,
                    after_rank=len(ranked_hits),
                    rerank_score=None,
                )
            )
            if len(ranked_hits) >= limit:
                break

    if not ranked_hits:
        return RerankOutcome(
            hits=candidates[:limit],
            latency_ms=latency_ms,
            candidates=len(candidates),
            error="rerank_response_invalid",
        )

    return RerankOutcome(
        hits=ranked_hits,
        used=True,
        latency_ms=latency_ms,
        candidates=len(candidates),
        trace=trace,
    )


def _trace_entry(
    *,
    base: SearchHit,
    final: SearchHit,
    before_rank: int,
    after_rank: int,
    rerank_score: float | None,
) -> dict[str, Any]:
    return {
        "chunk_id": final.chunk.chunk_id,
        "before_rank": before_rank,
        "after_rank": after_rank,
        "rerank_score": (
            None if rerank_score is None else round(rerank_score, 6)
        ),
        "previous_score": round(float(base.score), 6),
        "page_start": final.chunk.page_start,
        "page_end": final.chunk.page_end,
        "section": "/".join(final.chunk.section_path),
        "sources": dict(base.retrieval_ranks),
        "content": final.chunk.content[:400],
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
