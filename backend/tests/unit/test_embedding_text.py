from __future__ import annotations

from app.domain.schemas import Chunk
from app.indexing.embedding_text import build_embedding_text


def _chunk(*, content: str, section_path: list[str], content_type: str) -> Chunk:
    return Chunk(
        chunk_id="doc__c0001",
        document_id="doc",
        content=content,
        page_start=10,
        page_end=10,
        section_path=section_path,
        content_type=content_type,
    )


def test_text_chunk_keeps_content_unchanged() -> None:
    chunk = _chunk(
        content="中芯国际2024年实现营业收入578亿元。",
        section_path=["第一章 公司简介"],
        content_type="text",
    )

    assert build_embedding_text(chunk, "中芯国际2024年年度报告") == chunk.content


def test_table_chunk_prefixes_document_title_and_section() -> None:
    chunk = _chunk(
        content="项目 第一季度\n营业收入 12593782",
        section_path=["第三节 管理层讨论与分析", "2024 年分季度主要财务数据"],
        content_type="table",
    )

    text = build_embedding_text(chunk, "中芯国际2024年年度报告")

    assert text == (
        "中芯国际2024年年度报告\n"
        "第三节 管理层讨论与分析 / 2024 年分季度主要财务数据\n"
        "项目 第一季度\n营业收入 12593782"
    )


def test_table_chunk_tolerates_missing_title_and_section() -> None:
    chunk = _chunk(
        content="项目 第一季度\n营业收入 12593782",
        section_path=[],
        content_type="table",
    )

    assert build_embedding_text(chunk, "") == chunk.content
    assert build_embedding_text(chunk, "  ") == chunk.content
