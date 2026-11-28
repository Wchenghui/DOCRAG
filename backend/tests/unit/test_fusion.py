from __future__ import annotations

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_prefers_chunks_hit_by_both_channels() -> None:
    fused = reciprocal_rank_fusion(
        {
            "dense": [("a", 0.9), ("b", 0.8), ("c", 0.7)],
            "bm25": [("c", 12.0), ("d", 3.0)],
        },
        rrf_k=60,
        limit=4,
    )

    assert [item.chunk_id for item in fused] == ["c", "a", "b", "d"]
    assert fused[0].ranks == {"dense": 3, "bm25": 1}
    assert fused[0].scores == {"dense": 0.7, "bm25": 12.0}
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_rrf_ignores_duplicate_chunk_in_same_channel() -> None:
    fused = reciprocal_rank_fusion(
        {"dense": [("a", 0.9), ("a", 0.8), ("b", 0.7)]},
        rrf_k=60,
        limit=2,
    )

    assert [item.chunk_id for item in fused] == ["a", "b"]
    assert fused[0].ranks == {"dense": 1}


def test_rrf_respects_limit_and_tie_break_order() -> None:
    fused = reciprocal_rank_fusion(
        {
            "dense": [("b", 0.9), ("a", 0.8)],
            "bm25": [("a", 5.0), ("b", 4.0)],
        },
        rrf_k=60,
        limit=1,
    )

    assert [item.chunk_id for item in fused] == ["b"]
