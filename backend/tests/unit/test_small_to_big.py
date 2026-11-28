from __future__ import annotations

from app.domain.schemas import Chunk, SearchHit
from app.retrieval.small_to_big import build_parent_index, expand_hits


def _chunk(
    order: int,
    *,
    section: list[str],
    content: str | None = None,
    page: int | None = None,
    content_type: str = "text",
    metadata: dict | None = None,
) -> Chunk:
    page = page if page is not None else order + 1
    return Chunk(
        chunk_id=f"doc_1__c{order:04d}",
        document_id="doc_1",
        content=content or ("片段" + str(order)) + "内容" * 50,
        page_start=page,
        page_end=page,
        section_path=section,
        content_type=content_type,
        order_index=order,
        metadata=metadata or {},
    )


def _doc_chunk(
    document_id: str,
    order: int,
    *,
    section: list[str],
    content: str,
) -> Chunk:
    return Chunk(
        chunk_id=f"{document_id}__c{order:04d}",
        document_id=document_id,
        content=content,
        page_start=order + 1,
        page_end=order + 1,
        section_path=section,
        order_index=order,
    )


def _hit(chunk: Chunk, score: float = 1.0) -> SearchHit:
    return SearchHit(chunk=chunk, score=score, retrieval="dense")


def test_groups_children_by_top_section_and_char_budget() -> None:
    a1 = _chunk(0, section=["第一章", "一"], content="甲" * 100)
    a2 = _chunk(1, section=["第一章", "二"], content="乙" * 100)
    a3 = _chunk(2, section=["第一章", "三"], content="丙" * 100)
    b1 = _chunk(3, section=["第二章"], content="丁" * 100)

    index = build_parent_index([a1, a2, a3, b1], target_chars=250, section_depth=1)

    first = index.groups[index.by_child[a1.chunk_id]]
    assert [child.chunk_id for child in first.children] == [
        a1.chunk_id,
        a2.chunk_id,
    ]
    assert first.parent_id == "doc_1__p0000"
    assert first.page_start == 1 and first.page_end == 2
    assert first.section_path == ["第一章"]
    assert first.content == f"{'甲' * 100}\n{'乙' * 100}"
    # 预算不足时必须在子片段边界另起父片段，不能截断。
    assert index.by_child[a3.chunk_id] != first.parent_id
    assert index.by_child[b1.chunk_id] != first.parent_id


def test_section_depth_controls_grouping_boundary() -> None:
    a1 = _chunk(0, section=["第一章", "第一节"], content="甲" * 100)
    a2 = _chunk(1, section=["第一章", "第二节"], content="乙" * 100)

    shallow = build_parent_index([a1, a2], target_chars=1000, section_depth=1)
    deep = build_parent_index([a1, a2], target_chars=1000, section_depth=2)

    assert shallow.by_child[a1.chunk_id] == shallow.by_child[a2.chunk_id]
    assert deep.by_child[a1.chunk_id] != deep.by_child[a2.chunk_id]


def test_expand_hits_dedupes_parent_and_keeps_rank_order() -> None:
    a1 = _chunk(0, section=["第一章"], content="甲" * 100)
    a2 = _chunk(1, section=["第一章"], content="丙" * 100, page=3)
    b1 = _chunk(2, section=["第二章"], content="乙" * 100, page=5)

    index = build_parent_index([a1, a2, b1], target_chars=1000, section_depth=1)
    outcome = expand_hits(
        [_hit(a1, 0.9), _hit(b1, 0.8), _hit(a2, 0.7)],
        index,
    )

    assert len(outcome.hits) == 2
    expanded, single = outcome.hits
    assert expanded.expanded is True
    assert expanded.chunk.chunk_id == index.by_child[a1.chunk_id]
    assert expanded.matched_chunk_ids == (a1.chunk_id, a2.chunk_id)
    assert expanded.chunk.content.startswith("甲")
    assert "丙" in expanded.chunk.content
    assert expanded.chunk.page_start == 1 and expanded.chunk.page_end == 3

    assert single.expanded is False
    assert single.chunk.chunk_id == b1.chunk_id
    assert single.matched_chunk_ids == (b1.chunk_id,)

    assert outcome.expanded_count == 1
    trace = outcome.trace
    assert trace["source_count"] == 2
    assert trace["expanded_sources"] == 1
    assert trace["expanded"][0]["matched_chunk_ids"] == [a1.chunk_id, a2.chunk_id]
    assert trace["expanded"][0]["page_start"] == 1
    assert trace["expanded"][0]["page_end"] == 3


def test_singleton_group_stays_a_child_chunk() -> None:
    only = _chunk(0, section=["第一章"], content="甲" * 100)

    index = build_parent_index([only], target_chars=1000, section_depth=1)
    outcome = expand_hits([_hit(only)], index)

    assert outcome.expanded_count == 0
    assert outcome.hits[0].expanded is False
    assert outcome.hits[0].chunk.chunk_id == only.chunk_id
    assert outcome.trace["expanded"] == []


def test_unknown_hit_falls_back_to_child() -> None:
    known = _chunk(0, section=["第一章"], content="甲" * 100)
    other = _chunk(1, section=["第一章"], content="乙" * 100)
    index = build_parent_index([known], target_chars=1000, section_depth=1)

    outcome = expand_hits([_hit(other)], index)

    assert outcome.expanded_count == 0
    assert outcome.hits[0].chunk.chunk_id == other.chunk_id


def test_groups_never_span_documents() -> None:
    doc_a = [
        _doc_chunk("doc_a", 0, section=["Common"], content="甲" * 100),
        _doc_chunk("doc_a", 1, section=["Common"], content="乙" * 100),
    ]
    doc_b = [
        _doc_chunk("doc_b", 0, section=["Common"], content="丙" * 100),
        _doc_chunk("doc_b", 1, section=["Common"], content="丁" * 100),
    ]

    index = build_parent_index(doc_a + doc_b, target_chars=1000, section_depth=1)

    assert index.by_child[doc_a[0].chunk_id] != index.by_child[doc_b[0].chunk_id]
    group_b = index.groups[index.by_child[doc_b[1].chunk_id]]
    # 不同文档即使章节路径和序号相同，也不能聚合成同一个父片段。
    assert [child.chunk_id for child in group_b.children] == [
        chunk.chunk_id for chunk in doc_b
    ]

    outcome = expand_hits([_hit(doc_b[1])], index)
    assert outcome.hits[0].expanded is True
    assert outcome.hits[0].chunk.document_id == "doc_b"
    assert "甲" not in outcome.hits[0].chunk.content
    assert "丁" in outcome.hits[0].chunk.content


def test_table_and_image_chunks_stay_standalone() -> None:
    text = _chunk(0, section=["第一章"], content="甲" * 100)
    table = _chunk(
        1,
        section=["第一章"],
        content="乙" * 100,
        content_type="table",
        metadata={"table": {"header_labels": ["列"]}},
    )
    image = _chunk(2, section=["第一章"], content="丙" * 100, content_type="image")

    index = build_parent_index(
        [text, table, image], target_chars=1000, section_depth=1
    )

    for chunk in (table, image):
        group = index.groups[index.by_child[chunk.chunk_id]]
        # 表格/图片依赖自身元数据展示，聚合父片段会丢失结构化信息。
        assert [child.chunk_id for child in group.children] == [chunk.chunk_id]
        assert group.as_chunk().chunk_id == chunk.chunk_id


def test_chart_chunks_stay_standalone() -> None:
    text = _chunk(0, section=["第一章"], content="甲" * 100)
    chart = _chunk(
        1,
        section=["第一章"],
        content="乙" * 100,
        content_type="chart",
        metadata={"image": {"path": "assets/images/chart_1.jpg"}},
    )

    index = build_parent_index([text, chart], target_chars=1000, section_depth=1)

    group = index.groups[index.by_child[chart.chunk_id]]
    # 图表依赖自身元数据展示，聚合父片段会丢失结构化信息。
    assert [child.chunk_id for child in group.children] == [chart.chunk_id]
    assert group.as_chunk().chunk_id == chart.chunk_id
