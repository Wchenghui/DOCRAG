from __future__ import annotations

from pathlib import Path

from app.ingestion.mineru.content_list import (
    build_parsed_document_from_content_list,
    normalize_bbox,
)


def test_build_parsed_document_from_content_list(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    (source / "images" / "fig1.png").write_bytes(b"fake-image")
    data_dir = tmp_path / "data"
    output_dir = data_dir / "parsed" / "doc_1"

    items = [
        {
            "type": "title",
            "text": "第一章 概述",
            "text_level": 1,
            "page_idx": 0,
            "bbox": [1, 2, 3, 4],
        },
        {
            "type": "text",
            "text": "公司主营业务为集成电路制造。",
            "page_idx": 0,
            "bbox": [[1, 2, 10, 20], [1, 25, 10, 40]],
        },
        {
            "type": "table",
            "table_caption": ["表1 收入"],
            "table_body": "<table><tr><td>收入</td></tr></table>",
            "page_idx": 1,
        },
        {
            "type": "image",
            "img_path": "images/fig1.png",
            "img_caption": ["图1 生产线"],
            "page_idx": 1,
        },
        {"type": "header", "text": "页眉", "page_idx": 1},
    ]

    parsed = build_parsed_document_from_content_list(
        items,
        content_source_root=source,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="online",
        page_count=2,
    )

    assert parsed.document_id == "doc_1"
    assert parsed.page_count == 2
    assert [block.block_type for block in parsed.blocks] == [
        "title",
        "text",
        "table",
        "image",
    ]
    assert parsed.blocks[0].page_no == 1
    assert parsed.blocks[1].section_path == ["第一章 概述"]
    assert parsed.blocks[1].bbox == [1.0, 2.0, 10.0, 40.0]
    assert parsed.blocks[2].page_no == 2
    assert "表1 收入" in parsed.blocks[2].text
    assert "<table>" in parsed.blocks[2].text
    assert parsed.blocks[3].asset_path is not None
    assert (data_dir / parsed.blocks[3].asset_path).read_bytes() == b"fake-image"


def test_chart_block_keeps_type_and_caption_text(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    (source / "images" / "chart1.png").write_bytes(b"chart")
    data_dir = tmp_path / "data"

    parsed = build_parsed_document_from_content_list(
        [
            {
                "type": "chart",
                "img_path": "images/chart1.png",
                "img_caption": ["图6 光缆线路总长度"],
                "img_footnote": ["来源：CNNIC"],
                "page_idx": 0,
            }
        ],
        content_source_root=source,
        output_dir=data_dir / "parsed" / "doc_1",
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )

    block = parsed.blocks[0]
    assert block.block_type == "chart"
    assert "图6 光缆线路总长度" in block.text
    assert "来源：CNNIC" in block.text
    assert block.asset_path is not None
    assert (data_dir / block.asset_path).read_bytes() == b"chart"


def test_section_stack_replaces_same_level_headings(tmp_path: Path) -> None:
    items = [
        {
            "type": "title",
            "text": "5. 研发人员情况",
            "text_level": 4,
            "page_idx": 0,
        },
        {
            "type": "title",
            "text": "6. 其他说明",
            "text_level": 4,
            "page_idx": 0,
        },
        {"type": "text", "text": "正文", "page_idx": 0},
    ]

    parsed = build_parsed_document_from_content_list(
        items,
        content_source_root=tmp_path,
        output_dir=tmp_path / "parsed" / "doc_1",
        data_dir=tmp_path,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )

    assert parsed.blocks[1].section_path == ["6. 其他说明"]
    assert parsed.blocks[2].section_path == ["6. 其他说明"]


def test_reparse_overwrites_changed_asset(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    image = source / "images" / "fig1.png"
    image.write_bytes(b"old-image")
    data_dir = tmp_path / "data"
    output_dir = data_dir / "parsed" / "doc_1"
    items = [{"type": "image", "img_path": "images/fig1.png", "page_idx": 0}]

    first = build_parsed_document_from_content_list(
        items,
        content_source_root=source,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )
    target = data_dir / first.blocks[0].asset_path

    image.write_bytes(b"new-image")
    second = build_parsed_document_from_content_list(
        items,
        content_source_root=source,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )

    # 同路径资源在新一轮解析中被改写时，必须覆盖旧文件而不是沿用。
    assert second.blocks[0].asset_path == first.blocks[0].asset_path
    assert target.read_bytes() == b"new-image"


def test_reparse_prunes_orphan_assets(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "images").mkdir(parents=True)
    (source / "images" / "fig1.png").write_bytes(b"one")
    (source / "images" / "fig2.png").write_bytes(b"two")
    data_dir = tmp_path / "data"
    output_dir = data_dir / "parsed" / "doc_1"

    build_parsed_document_from_content_list(
        [
            {"type": "image", "img_path": "images/fig1.png", "page_idx": 0},
            {"type": "image", "img_path": "images/fig2.png", "page_idx": 0},
        ],
        content_source_root=source,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )
    orphan = output_dir / "assets" / "images" / "fig2.png"
    assert orphan.is_file()

    build_parsed_document_from_content_list(
        [{"type": "image", "img_path": "images/fig1.png", "page_idx": 0}],
        content_source_root=source,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
    )

    assert (output_dir / "assets" / "images" / "fig1.png").is_file()
    assert not orphan.exists()


def test_normalize_bbox_rejects_invalid() -> None:
    assert normalize_bbox(None) is None
    assert normalize_bbox([1, 2]) is None
    assert normalize_bbox([1, 2, 3, 4]) == [1.0, 2.0, 3.0, 4.0]
