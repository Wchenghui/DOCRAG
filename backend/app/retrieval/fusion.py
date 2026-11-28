from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FusedCandidate:
    chunk_id: str
    score: float
    scores: dict[str, float]
    ranks: dict[str, int]


def reciprocal_rank_fusion(
    channels: Mapping[str, Sequence[tuple[str, float]]],
    *,
    rrf_k: int,
    limit: int,
) -> list[FusedCandidate]:
    """按 RRF 合并多路召回；只使用排名，避免 Dense/BM25 分数尺度不可比。"""
    if limit <= 0:
        return []
    fused_scores: dict[str, float] = {}
    raw_scores: dict[str, dict[str, float]] = {}
    ranks: dict[str, dict[str, int]] = {}

    for channel, items in channels.items():
        for rank, (chunk_id, score) in enumerate(items, start=1):
            if chunk_id in ranks and channel in ranks[chunk_id]:
                continue
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (
                rrf_k + rank
            )
            raw_scores.setdefault(chunk_id, {})[channel] = float(score)
            ranks.setdefault(chunk_id, {})[channel] = rank

    ordered = sorted(
        fused_scores,
        key=lambda chunk_id: (
            -fused_scores[chunk_id],
            ranks[chunk_id].get("dense", 10**9),
            ranks[chunk_id].get("bm25", 10**9),
            chunk_id,
        ),
    )
    return [
        FusedCandidate(
            chunk_id=chunk_id,
            score=fused_scores[chunk_id],
            scores=raw_scores[chunk_id],
            ranks=ranks[chunk_id],
        )
        for chunk_id in ordered[:limit]
    ]
