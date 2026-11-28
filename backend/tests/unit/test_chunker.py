from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import ChunkerSettings
from app.domain.schemas import ParsedBlock, ParsedDocument
from app.ingestion.chunker import chunk_document, split_long_text


def _document(blocks: list[ParsedBlock]) -> ParsedDocument:
    return ParsedDocument(
        document_id="doc_test",
        file_name="测试.pdf",
        page_count=max(block.page_no for block in blocks),
        parser_mode="local",
        parsed_at=datetime.now(timezone.utc),
        blocks=blocks,
    )


def test_chunks_follow_sections_and_keep_pages() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=1,
                block_type="title",
                text="第一章 总则",
                section_path=["第一章 总则"],
                order=0,
            ),
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="本文件规定了公司的基本制度。",
                section_path=["第一章 总则"],
                order=1,
            ),
            ParsedBlock(
                page_no=2,
                block_type="title",
                text="第二章 财务",
                section_path=["第二章 财务"],
                order=2,
            ),
            ParsedBlock(
                page_no=3,
                block_type="text",
                text="2024年营业收入为578亿元。",
                section_path=["第二章 财务"],
                order=3,
            ),
        ]
    )
    chunks = chunk_document(document, ChunkerSettings())
    assert len(chunks) == 2
    assert chunks[0].section_path == ["第一章 总则"]
    assert chunks[0].page_start == 1
    assert "本文件" in chunks[0].content
    assert chunks[1].section_path == ["第二章 财务"]
    assert chunks[1].page_start == 2
    assert chunks[1].page_end == 3
    assert all(chunk.chunk_id.startswith("doc_test__c") for chunk in chunks)


def test_table_is_isolated_and_marked() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="介绍文字。",
                section_path=["表格"],
                order=0,
            ),
            ParsedBlock(
                page_no=1,
                block_type="table",
                text="项目 金额\n收入 578",
                section_path=["表格"],
                order=1,
            ),
            ParsedBlock(
                page_no=2,
                block_type="text",
                text="表格后的说明。",
                section_path=["表格"],
                order=2,
            ),
        ]
    )
    chunks = chunk_document(document, ChunkerSettings())
    table_chunks = [chunk for chunk in chunks if chunk.content_type == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].content.startswith("项目 金额")
    assert len(chunks) == 3


def test_chart_block_creates_standalone_chunk() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="图前说明：光缆线路总长度逐年增长。",
                section_path=["图表"],
                order=0,
            ),
            ParsedBlock(
                page_no=1,
                block_type="chart",
                text="图6 光缆线路总长度（单位：万公里）",
                asset_path="parsed/doc_test/assets/images/page_0_chart_1.jpg",
                section_path=["图表"],
                order=1,
            ),
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="图后说明：2024年达到7288万公里。",
                section_path=["图表"],
                order=2,
            ),
        ]
    )

    chunks = chunk_document(document, ChunkerSettings())

    chart_chunks = [chunk for chunk in chunks if chunk.content_type == "chart"]
    assert len(chart_chunks) == 1
    chart = chart_chunks[0]
    assert "图6 光缆线路总长度" in chart.content
    assert "光缆线路总长度逐年增长" in chart.content
    assert "2024年达到7288万公里" in chart.content
    assert chart.metadata["image"]["path"] == "assets/images/page_0_chart_1.jpg"
    # 图表依赖自身元数据展示，不能与邻接正文合并成 text 切片。
    assert len(chunks) == 3
    assert all(
        chunk.chunk_id != chart.chunk_id or chunk.content_type == "chart"
        for chunk in chunks
    )


def test_long_text_is_split_with_overlap() -> None:
    text = "这是一句测试文本。" * 80
    pieces = split_long_text(text, target_chars=100, overlap_chars=20)
    assert len(pieces) > 1
    assert all(len(piece) <= 100 for piece in pieces)
    assert pieces[0][-10:] in pieces[1]


def test_short_tail_is_merged() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="正文内容比较长。" * 10,
                section_path=["一"],
                order=0,
            ),
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="结尾。",
                section_path=["一"],
                order=1,
            ),
        ]
    )
    chunks = chunk_document(
        document, ChunkerSettings(target_chars=200, overlap_chars=20, min_chars=50)
    )
    assert len(chunks) == 1
    assert chunks[0].content.endswith("结尾。")


TABLE_HEADER = "类别 | 行员级别 | 考核分值 | 准入标准"


def _html_table(rows: int = 30) -> str:
    header = "<tr><td>类别</td><td>行员级别</td><td>考核分值</td><td>准入标准</td></tr>"
    body = "".join(
        f"<tr><td>客户经理</td><td>{index}</td><td>{100 + index}</td><td>储蓄业务</td></tr>"
        for index in range(1, rows + 1)
    )
    return f"表1 考核标准\n<table>{header}{body}</table>\n说明：单位万元"


def test_html_table_is_normalized_and_split_by_rows() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=3,
                block_type="table",
                text=_html_table(),
                section_path=["第四章 个人业绩考核标准"],
                order=0,
            )
        ]
    )
    chunks = chunk_document(
        document, ChunkerSettings(target_chars=200, overlap_chars=20, min_chars=50)
    )

    assert len(chunks) > 1
    assert all(chunk.content_type == "table" for chunk in chunks)
    assert all("<" not in chunk.content and ">" not in chunk.content for chunk in chunks)
    assert all(
        chunk.content.count(TABLE_HEADER) == 1 and TABLE_HEADER in chunk.content
        for chunk in chunks
    )
    assert "表1 考核标准" in chunks[0].content
    assert "说明：单位万元" in chunks[-1].content
    assert chunks[0].metadata["table"]["caption"] == ["表1 考核标准"]
    assert chunks[0].metadata["table"]["footnote"] == []
    assert chunks[-1].metadata["table"]["caption"] == []
    assert chunks[-1].metadata["table"]["footnote"] == ["说明：单位万元"]

    combined = "\n".join(chunk.content for chunk in chunks)
    for index in range(1, 31):
        assert f"客户经理 | {index} | {100 + index} | 储蓄业务" in combined


def test_table_html_entities_are_decoded() -> None:
    text = (
        "表2 金额\n<table><tr><td>项目</td><td>金额</td></tr>"
        "<tr><td>收入</td><td>578&amp;亿元<br>2024年</td></tr></table>"
    )
    document = _document(
        [
            ParsedBlock(
                page_no=4,
                block_type="table",
                text=text,
                section_path=["第四章"],
                order=0,
            )
        ]
    )
    chunks = chunk_document(document, ChunkerSettings())

    assert "578&亿元 2024年" in chunks[0].content
    assert "&amp;" not in chunks[0].content
    assert "<br" not in chunks[0].content


def test_chunker_version_is_bumped_for_table_normalization() -> None:
    assert ChunkerSettings().version == "v4"


def test_table_chunks_store_structured_metadata() -> None:
    text = (
        "表1 准入标准\n"
        "<table><tr><td rowspan=\"2\">姓名</td><td colspan=\"2\">准入标准</td></tr>"
        "<tr><td>学历</td><td>经验</td></tr>"
        "<tr><td>张三</td><td>本科</td><td>3年</td></tr></table>"
    )
    document = _document(
        [
            ParsedBlock(
                page_no=2,
                block_type="table",
                text=text,
                asset_path="parsed/doc_test/assets/images/page_1_table_1.jpg",
                section_path=["第二章"],
                order=0,
            )
        ]
    )

    chunks = chunk_document(document, ChunkerSettings())

    assert len(chunks) == 1
    table = chunks[0].metadata["table"]
    assert table["header_labels"] == ["姓名", "准入标准/学历", "准入标准/经验"]
    assert table["headers"] == [
        ["姓名", "准入标准", "准入标准"],
        ["姓名", "学历", "经验"],
    ]
    assert table["rows"] == [["张三", "本科", "3年"]]
    assert table["image"] == "assets/images/page_1_table_1.jpg"
    assert table["markdown"].startswith("| 姓名 | 准入标准/学历 | 准入标准/经验 |")
    assert table["caption"] == ["表1 准入标准"]
    assert table["footnote"] == []
    assert "准入标准/学历" in chunks[0].content


def test_image_block_creates_chunk_with_surrounding_text() -> None:
    document = _document(
        [
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="图前说明：系统流程从上传开始。",
                section_path=["系统架构"],
                order=0,
            ),
            ParsedBlock(
                page_no=1,
                block_type="image",
                text="",
                asset_path="parsed/doc_test/assets/images/page_0_image_1.jpg",
                section_path=["系统架构"],
                order=1,
            ),
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="图后说明：随后进入检索与生成。",
                section_path=["系统架构"],
                order=2,
            ),
            ParsedBlock(
                page_no=1,
                block_type="text",
                text="后续正文内容。",
                section_path=["系统架构"],
                order=3,
            ),
        ]
    )

    chunks = chunk_document(document, ChunkerSettings())

    image_chunks = [chunk for chunk in chunks if chunk.content_type == "image"]
    assert len(image_chunks) == 1
    image = image_chunks[0]
    assert "系统流程从上传开始" in image.content
    assert "随后进入检索与生成" in image.content
    assert image.metadata["image"]["path"] == "assets/images/page_0_image_1.jpg"
    assert image.metadata["image"]["context"]
    assert image.page_start == 1
