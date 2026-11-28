from __future__ import annotations

from app.domain.schemas import Chunk
from app.generation.citations import build_citations, extract_citation_numbers
from app.retrieval.context_builder import ContextSource


def _source(number: int, page: int, section: list[str]) -> ContextSource:
    chunk = Chunk(
        chunk_id=f"doc_1__c{number:04d}",
        document_id="doc_1",
        content=f"第 {page} 页的原文内容，包含测试信息。",
        page_start=page,
        page_end=page,
        section_path=section,
        order_index=number,
    )
    return ContextSource(
        number=number,
        chunk=chunk,
        document_id="doc_1",
        file_name="年报.pdf",
    )


def test_extract_citation_numbers_filters_invalid() -> None:
    assert extract_citation_numbers("结论 [1]，补充 [2][2]，越界 [9]。", 3) == [1, 2]
    assert extract_citation_numbers("没有引用", 3) == []


def test_build_citations_uses_metadata_for_cited_sources() -> None:
    sources = [_source(1, 2, ["第一章"]), _source(2, 5, ["第二章", "2.1"])]
    citations = build_citations("第一条结论 [2]，第二条结论 [1]。", sources)
    assert [citation.citation_id for citation in citations] == ["cite_1", "cite_2"]
    second = citations[1]
    assert second.file_name == "年报.pdf"
    assert second.page_start == 5
    assert second.section == "第二章/2.1"
    assert second.chunk_ids == ["doc_1__c0002"]
    assert "原文内容" in second.quote


def test_build_citations_falls_back_to_all_sources() -> None:
    sources = [_source(1, 2, ["第一章"]), _source(2, 5, ["第二章"])]
    citations = build_citations("回答没有标注编号。", sources)
    assert len(citations) == 2


def test_build_citations_uses_parent_pages_and_matched_children() -> None:
    parent = Chunk(
        chunk_id="doc_1__p0000",
        document_id="doc_1",
        content="父片段包含多个子片段的内容。",
        page_start=3,
        page_end=7,
        section_path=["第一章"],
        order_index=3,
    )
    source = ContextSource(
        number=1,
        chunk=parent,
        document_id="doc_1",
        file_name="年报.pdf",
        matched_chunk_ids=("doc_1__c0003", "doc_1__c0004"),
        expanded=True,
    )

    citations = build_citations("结论 [1]。", [source])

    assert len(citations) == 1
    citation = citations[0]
    assert citation.page_start == 3
    assert citation.page_end == 7
    assert citation.chunk_ids == ["doc_1__c0003", "doc_1__c0004"]
    assert citation.expanded is True
    assert "父片段" in citation.quote


def _structured_source(content_type: str, metadata: dict) -> ContextSource:
    chunk = Chunk(
        chunk_id="doc_1__c0009",
        document_id="doc_1",
        content="结构化内容",
        page_start=2,
        page_end=2,
        section_path=["第二章"],
        content_type=content_type,
        order_index=9,
        metadata=metadata,
    )
    return ContextSource(
        number=1,
        chunk=chunk,
        document_id="doc_1",
        file_name="年报.pdf",
    )


def test_build_citations_exposes_structured_table_when_enabled() -> None:
    source = _structured_source(
        "table",
        {
            "table": {
                "header_labels": ["姓名", "学历"],
                "headers": [["姓名", "学历"]],
                "rows": [["张三", "本科"]],
                "markdown": "| 姓名 | 学历 |\n| --- | --- |\n| 张三 | 本科 |",
                "caption": ["表1 人员学历"],
                "footnote": ["数据截至2024年"],
                "image": "assets/images/t1.jpg",
            }
        },
    )

    citation = build_citations(
        "结论 [1]。", [source], enable_table_enhancement=True
    )[0]

    assert citation.content_type == "table"
    assert citation.table is not None
    assert citation.table["rows"] == [["张三", "本科"]]
    assert citation.table["markdown"].startswith("| 姓名 | 学历 |")
    assert citation.table["caption"] == ["表1 人员学历"]
    assert citation.table["footnote"] == ["数据截至2024年"]


def test_build_citations_omits_structured_payload_when_disabled() -> None:
    source = _structured_source(
        "table",
        {
            "table": {
                "header_labels": ["姓名"],
                "rows": [["张三"]],
                "markdown": "| 姓名 |\n| --- |\n| 张三 |",
            }
        },
    )

    citation = build_citations("结论 [1]。", [source])[0]

    assert citation.content_type == "table"
    assert citation.table is None
    assert citation.quote == "结构化内容"


def test_build_citations_exposes_image_description_when_enabled() -> None:
    source = _structured_source(
        "image",
        {
            "image": {
                "path": "assets/images/i1.jpg",
                "caption": "系统流程",
                "context": "流程从上传开始。",
                "description": "图中展示了上传、解析和生成三个步骤。",
            }
        },
    )

    citation = build_citations(
        "结论 [1]。", [source], enable_image_enhancement=True
    )[0]

    assert citation.content_type == "image"
    assert citation.image is not None
    assert citation.image["path"] == "assets/images/i1.jpg"
    assert "三个步骤" in citation.image["description"]


def test_build_citations_exposes_chart_description_when_enabled() -> None:
    source = _structured_source(
        "chart",
        {
            "image": {
                "path": "assets/images/c1.jpg",
                "caption": "图6 光缆线路总长度",
                "context": "单位：万公里",
                "description": "2024年光缆线路总长度为7288万公里。",
            }
        },
    )

    citation = build_citations(
        "结论 [1]。", [source], enable_image_enhancement=True
    )[0]

    assert citation.content_type == "chart"
    assert citation.image is not None
    assert citation.image["path"] == "assets/images/c1.jpg"
    assert "7288万公里" in citation.image["description"]
