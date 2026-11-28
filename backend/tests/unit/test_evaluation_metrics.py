from __future__ import annotations

import pytest

from app.domain.schemas import (
    Chunk,
    Citation,
    EvaluationEvidence,
    SearchHit,
)
from app.evaluation.metrics import (
    citation_precision,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def _hit(chunk_id: str, page_start: int, page_end: int | None = None) -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="doc_test",
            content="测试内容",
            page_start=page_start,
            page_end=page_end or page_start,
        ),
        score=1.0,
    )


def _citation(page_start: int, page_end: int) -> Citation:
    return Citation(
        citation_id=f"cite_{page_start}",
        document_id="doc_test",
        file_name="测试.pdf",
        page_start=page_start,
        page_end=page_end,
        section="第一章",
        chunk_ids=[f"chunk_{page_start}"],
        quote="引用片段",
    )


EVIDENCE = [
    EvaluationEvidence(page_start=3, page_end=3, text="考核标准"),
    EvaluationEvidence(page_start=7, page_end=8, text="考核待遇"),
]


def test_recall_at_k_counts_covered_evidence_spans() -> None:
    hits = [_hit("a", 1), _hit("b", 3), _hit("c", 7)]

    assert recall_at_k(hits, EVIDENCE, k=2) == pytest.approx(0.5)
    assert recall_at_k(hits, EVIDENCE, k=3) == pytest.approx(1.0)
    assert recall_at_k(hits, [], k=3) == 0.0


def test_reciprocal_rank_uses_first_relevant_hit() -> None:
    hits = [_hit("a", 1), _hit("b", 3), _hit("c", 7)]

    assert reciprocal_rank(hits, EVIDENCE) == pytest.approx(0.5)
    assert reciprocal_rank([_hit("a", 1)], EVIDENCE) == 0.0
    assert reciprocal_rank(hits, []) == 0.0


def test_citation_precision_counts_evidence_overlap() -> None:
    citations = [_citation(3, 3), _citation(1, 1), _citation(7, 8)]

    assert citation_precision(citations, EVIDENCE) == pytest.approx(2 / 3)
    assert citation_precision([], EVIDENCE) == 0.0
    assert citation_precision(citations, []) == 0.0


def test_percentile_interpolates_between_values() -> None:
    values = [10.0, 20.0, 30.0, 40.0]

    assert percentile(values, 0.5) == pytest.approx(25.0)
    assert percentile(values, 0.95) == pytest.approx(38.5)
    assert percentile([], 0.5) == 0.0
    assert percentile([7], 0.95) == pytest.approx(7.0)
