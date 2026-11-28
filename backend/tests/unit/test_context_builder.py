from __future__ import annotations

from app.domain.schemas import Chunk
from app.retrieval.context_builder import ContextHit, build_context


def _chunk(*, chunk_id: str = "doc_1__p0000", content: str = "父片段内容" * 10) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="doc_1",
        content=content,
        page_start=2,
        page_end=4,
        section_path=["第一章", "1.1"],
        parent_id=None,
        order_index=0,
    )


def test_build_context_marks_expanded_parent_and_keeps_child_anchor() -> None:
    parent = _chunk(chunk_id="doc_1__p0000")
    hit = ContextHit(
        chunk=parent,
        matched_chunk_ids=("doc_1__c0000", "doc_1__c0001"),
        expanded=True,
    )

    built = build_context([hit], {"doc_1": "年报.pdf"}, max_chars=2000)

    assert len(built.sources) == 1
    source = built.sources[0]
    assert source.number == 1
    assert source.expanded is True
    assert source.matched_chunk_ids == ("doc_1__c0000", "doc_1__c0001")
    assert source.section == "第一章/1.1"
    assert "年报.pdf" in built.text
    assert "页码：2-4" in built.text
    assert "父片段内容" in built.text


def test_build_context_keeps_child_hit_as_plain_source() -> None:
    child = _chunk(chunk_id="doc_1__c0000")
    hit = ContextHit(chunk=child, matched_chunk_ids=(child.chunk_id,))

    built = build_context([hit], {"doc_1": "年报.pdf"}, max_chars=2000)

    assert built.sources[0].expanded is False
    assert built.sources[0].matched_chunk_ids == ("doc_1__c0000",)


def test_build_context_truncates_second_block_without_dropping_it() -> None:
    first = Chunk(
        chunk_id="doc_1__c0000",
        document_id="doc_1",
        content="甲" * 100,
        page_start=1,
        page_end=1,
        section_path=["第一章"],
        order_index=0,
    )
    second = Chunk(
        chunk_id="doc_1__c0001",
        document_id="doc_1",
        content="乙" * 1000,
        page_start=2,
        page_end=2,
        section_path=["第二章"],
        order_index=1,
    )

    built = build_context(
        [ContextHit(chunk=first), ContextHit(chunk=second)],
        {"doc_1": "年报.pdf"},
        max_chars=500,
    )

    # 第二块截断后仍应保留来源，且总长度不超过预算。
    assert len(built.sources) == 2
    assert built.dropped_chunks == 0
    assert built.text.endswith("…")
    assert len(built.text) <= 500
    assert "第二章" in built.text


def test_build_context_truncation_uses_full_budget() -> None:
    first = Chunk(
        chunk_id="doc_1__c0000",
        document_id="doc_1",
        content="甲" * 100,
        page_start=1,
        page_end=1,
        section_path=["第一章"],
        order_index=0,
    )
    second = Chunk(
        chunk_id="doc_1__c0001",
        document_id="doc_1",
        content="乙" * 1000,
        page_start=2,
        page_end=2,
        section_path=["第二章"],
        order_index=1,
    )

    built = build_context(
        [ContextHit(chunk=first), ContextHit(chunk=second)],
        {"doc_1": "年报.pdf"},
        max_chars=500,
    )

    # 截断块按实际可用预算填充，不能因为重复扣除分隔符而提前截短。
    assert len(built.text) >= 490


def test_build_context_truncates_expanded_parent_to_budget() -> None:
    parent = _chunk(chunk_id="doc_1__p0000", content="长" * 900)
    hit = ContextHit(
        chunk=parent,
        matched_chunk_ids=("doc_1__c0000",),
        expanded=True,
    )

    built = build_context([hit], {"doc_1": "年报.pdf"}, max_chars=420)

    assert len(built.sources) == 1
    body = built.text.split("\n", 1)[1]
    assert body.endswith("…")
    assert len(built.text) <= 420
    # 内容被截断时页码仍指向父片段整体，引用可回溯到原始页。
    assert built.sources[0].chunk.page_start == 2
    assert built.sources[0].chunk.page_end == 4
