from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.domain.schemas import ParsedBlock, ParsedDocument
from app.ingestion.sections import enrich_sections_from_markdown


def _document(blocks: list[ParsedBlock], *, section: list[str] | None = None) -> ParsedDocument:
    for block in blocks:
        if section is not None:
            block.section_path = list(section)
    return ParsedDocument(
        document_id="doc_test",
        file_name="report.pdf",
        page_count=10,
        parser_mode="online",
        parsed_at=datetime.now(timezone.utc),
        blocks=blocks,
    )


def _block(text: str, *, order: int, block_type: str = "text") -> ParsedBlock:
    return ParsedBlock(page_no=order + 1, block_type=block_type, text=text, order=order)


def test_enrich_sections_from_chinese_numbering(tmp_path: Path) -> None:
    markdown = tmp_path / "document.md"
    markdown.write_text(
        "\n".join(
            [
                "# 某公司2024年年度报告",
                "## 重要提示",
                "## 二、公司上市时未盈利且尚未实现盈利",
                "## 第一节 释义",
                "## 一、释义",
                "## 目录",
                "## √适用 □不适用",
                "## （一）主要会计数据",
                "## 1、营业收入",
                "## （1）研发投入",
            ]
        ),
        encoding="utf-8",
    )
    blocks = [
        _block("某公司2024年年度报告", order=0),
        _block("重要提示", order=1),
        _block("二、公司上市时未盈利且尚未实现盈利", order=2),
        _block("第一节 释义", order=3),
        _block("一、释义\n本报告中的术语具有如下含义。", order=4),
        _block("目录\n本报告目录如下。", order=5),
        _block("√适用 □不适用", order=6),
        _block("（一）主要会计数据\n营业收入为578亿元。", order=7),
        _block("1、营业收入\n同比增长。", order=8),
        _block("(1)研发投入\n研发投入增加。", order=9),
        _block("<table><tr><td>项目</td></tr></table>", order=10, block_type="table"),
    ]
    document = _document(blocks)

    assert enrich_sections_from_markdown(document, markdown)

    assert blocks[0].section_path == []
    assert blocks[1].section_path == ["重要提示"]
    assert blocks[2].section_path == ["重要提示", "二、公司上市时未盈利且尚未实现盈利"]
    assert blocks[3].section_path == ["第一节 释义"]
    assert blocks[4].section_path == ["第一节 释义", "一、释义"]
    assert blocks[5].section_path == ["第一节 释义", "一、释义"]
    assert blocks[6].section_path == ["第一节 释义", "一、释义"]
    assert blocks[7].section_path == ["第一节 释义", "一、释义", "（一）主要会计数据"]
    assert blocks[8].section_path == [
        "第一节 释义",
        "一、释义",
        "（一）主要会计数据",
        "1、营业收入",
    ]
    assert blocks[9].section_path == [
        "第一节 释义",
        "一、释义",
        "（一）主要会计数据",
        "1、营业收入",
        "(1)研发投入",
    ]
    assert blocks[10].section_path == blocks[9].section_path


def test_skips_document_when_sections_exist(tmp_path: Path) -> None:
    markdown = tmp_path / "document.md"
    markdown.write_text("## 第一节 释义\n## 一、释义\n", encoding="utf-8")
    blocks = [_block("第一节 释义", order=0), _block("内容", order=1)]
    document = _document(blocks, section=["已有章节"])

    assert not enrich_sections_from_markdown(document, markdown)
    assert blocks[0].section_path == ["已有章节"]
    assert blocks[1].section_path == ["已有章节"]


def test_missing_markdown_is_noop(tmp_path: Path) -> None:
    blocks = [_block("第一节 释义", order=0)]
    document = _document(blocks)

    assert not enrich_sections_from_markdown(document, tmp_path / "missing.md")
    assert blocks[0].section_path == []
