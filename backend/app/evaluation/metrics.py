from __future__ import annotations

import math
from collections.abc import Sequence

from app.domain.schemas import Citation, EvaluationEvidence, SearchHit


def _overlaps(page_start: int, page_end: int, evidence: EvaluationEvidence) -> bool:
    # 页码区间相交即视为命中，避免要求切片页码与证据页码完全一致。
    return page_start <= evidence.page_end and evidence.page_start <= page_end


def recall_at_k(
    hits: Sequence[SearchHit], evidence: Sequence[EvaluationEvidence], *, k: int
) -> float:
    """Top-K 检索结果覆盖了多少条证据页码区间。"""
    if not evidence or k <= 0:
        return 0.0
    top = list(hits)[:k]
    covered = sum(
        1
        for item in evidence
        if any(_overlaps(hit.chunk.page_start, hit.chunk.page_end, item) for hit in top)
    )
    return covered / len(evidence)


def reciprocal_rank(
    hits: Sequence[SearchHit], evidence: Sequence[EvaluationEvidence]
) -> float:
    """第一个命中证据的倒数排名；没有命中时为 0。"""
    if not evidence:
        return 0.0
    for rank, hit in enumerate(hits, start=1):
        if any(
            _overlaps(hit.chunk.page_start, hit.chunk.page_end, item)
            for item in evidence
        ):
            return 1.0 / rank
    return 0.0


def citation_precision(
    citations: Sequence[Citation], evidence: Sequence[EvaluationEvidence]
) -> float:
    """引用中页码与证据区间重叠的比例。"""
    if not citations or not evidence:
        return 0.0
    valid = sum(
        1 for citation in citations if any(_overlaps(citation.page_start, citation.page_end, item) for item in evidence)
    )
    return valid / len(citations)


def percentile(values: Sequence[float], ratio: float) -> float:
    """线性插值百分位，空序列返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if ratio <= 0:
        return ordered[0]
    if ratio >= 1:
        return ordered[-1]
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def mean_metric(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)
