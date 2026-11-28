from __future__ import annotations

import asyncio
import json
import sys
import zipfile
from pathlib import Path

import fitz
import pytest

from app.core.config import Settings
from app.core.errors import AppError
from app.ingestion.mineru.artifacts import (
    extract_output_archives,
    find_artifacts,
)
from app.ingestion.mineru.build import build_parsed_document
from app.ingestion.mineru.local import MinerULocalParser
from app.ingestion.mineru.structured_content import load_structured_content

STRUCTURED_PAYLOAD = {
    "pages": [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "doc_title",
                    "level": 1,
                    "bbox": [0.1, 0.1, 0.9, 0.15],
                    "content": "2024 年年度报告",
                },
                {"type": "header", "content": "页眉"},
                {
                    "type": "paragraph_title",
                    "level": 2,
                    "bbox": [0.1, 0.2, 0.6, 0.24],
                    "content": "第一章 概述",
                },
                {
                    "type": "text",
                    "bbox": [0.1, 0.3, 0.9, 0.4],
                    "content": "公司主营业务为集成电路制造。",
                },
                {
                    "type": "table",
                    "bbox": [0.1, 0.5, 0.9, 0.6],
                    "content": "<table><tr><td>收入</td><td>100</td></tr></table>",
                    "captions": ["表1 收入"],
                    "footnotes": ["单位：万元"],
                    "image_source": "images/table_1.jpg",
                },
                {
                    "type": "image",
                    "bbox": [0.1, 0.7, 0.9, 0.9],
                    "content": "",
                    "captions": ["图1 生产线"],
                    "footnotes": [],
                    "image_source": "images/fig_1.png",
                },
                {
                    "type": "chart",
                    "bbox": [0.1, 0.75, 0.9, 0.95],
                    "content": "",
                    "captions": [],
                    "footnotes": [{"content": "来源:示例数据"}],
                    "image_source": "images/chart_1.jpg",
                },
                {"type": "page_number", "content": "1 / 10"},
            ],
        }
    ],
    "metadata": {"producer": {"name": "mineru", "version": "4.0.12"}},
}


def _write_structured_source(root: Path) -> Path:
    (root / "images").mkdir(parents=True)
    (root / "images" / "table_1.jpg").write_bytes(b"table-image")
    (root / "images" / "fig_1.png").write_bytes(b"figure-image")
    (root / "images" / "chart_1.jpg").write_bytes(b"chart-image")
    structured = root / "structured_content.json"
    structured.write_text(
        json.dumps(STRUCTURED_PAYLOAD, ensure_ascii=False), encoding="utf-8"
    )
    (root / "markdown.md").write_text("## 第一章 概述\n\n正文", encoding="utf-8")
    return structured


def test_build_parsed_document_from_mineru4_structured_content(tmp_path: Path) -> None:
    source = tmp_path / "extract"
    _write_structured_source(source)
    data_dir = tmp_path / "data"
    output_dir = data_dir / "parsed" / "doc_1"
    output_dir.mkdir(parents=True)
    markdown_target = output_dir / "document.md"
    markdown_target.write_bytes((source / "markdown.md").read_bytes())

    artifacts = find_artifacts(source)
    assert artifacts.structured_content == source / "structured_content.json"
    assert artifacts.content_list is None

    parsed = build_parsed_document(
        artifacts,
        output_dir=output_dir,
        data_dir=data_dir,
        document_id="doc_1",
        file_name="示例.pdf",
        parser_mode="local",
        page_count=1,
        markdown_path=markdown_target,
    )

    assert [block.block_type for block in parsed.blocks] == [
        "title",
        "title",
        "text",
        "table",
        "image",
        "chart",
    ]
    assert parsed.blocks[0].section_path == ["2024 年年度报告"]
    assert parsed.blocks[2].section_path == ["第一章 概述"]
    assert parsed.blocks[2].bbox == [0.1, 0.3, 0.9, 0.4]
    assert parsed.blocks[3].page_no == 1
    assert "表1 收入" in parsed.blocks[3].text
    assert "<table>" in parsed.blocks[3].text
    assert "单位：万元" in parsed.blocks[3].text
    assert parsed.blocks[3].asset_path is not None
    assert (data_dir / parsed.blocks[3].asset_path).read_bytes() == b"table-image"
    assert parsed.blocks[4].asset_path is not None
    assert (data_dir / parsed.blocks[4].asset_path).read_bytes() == b"figure-image"
    assert parsed.blocks[5].asset_path is not None
    assert (data_dir / parsed.blocks[5].asset_path).read_bytes() == b"chart-image"
    assert "来源:示例数据" in parsed.blocks[5].text
    assert parsed.metadata["source"] == "structured_content"
    assert parsed.markdown_path == "parsed/doc_1/document.md"


def test_load_structured_content_passes_through_legacy_list(tmp_path: Path) -> None:
    path = tmp_path / "structured_content.json"
    items = [{"type": "text", "text": "旧版结构", "page_idx": 0}]
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    assert load_structured_content(path) == items


def test_extract_output_archives_finds_mineru4_zip(tmp_path: Path) -> None:
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    zip_path = output_dir / "result.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("structured_content.json", json.dumps(STRUCTURED_PAYLOAD))
        archive.writestr("markdown.md", "# 标题")
        archive.writestr("images/fig_1.png", b"figure-image")
        archive.writestr("../escape.txt", "unsafe")

    extract_dir = extract_output_archives(output_dir)

    assert extract_dir == output_dir / "extract"
    assert (extract_dir / "structured_content.json").is_file()
    assert (extract_dir / "images" / "fig_1.png").is_file()
    assert not (tmp_path / "escape.txt").exists()
    artifacts = find_artifacts(extract_dir)
    assert artifacts.structured_content is not None
    assert artifacts.markdown is not None


def test_local_command_rejects_remote_flags(tmp_path: Path, test_settings: Settings) -> None:
    settings = Settings(
        root_dir=test_settings.root_dir,
        config_path=test_settings.config_path,
        data_dir=test_settings.data_dir,
        database_url=test_settings.database_url,
        app=test_settings.app,
        mineru_local_command=(
            "mineru-kit parse {input} --output {output} --format zip --remote"
        ),
    )
    parser = MinerULocalParser(settings, document_id="doc_1", file_name="示例.pdf")

    with pytest.raises(AppError) as excinfo:
        parser._build_command(tmp_path / "input.pdf", tmp_path / "out")

    assert excinfo.value.code == "mineru_local_remote_forbidden"


def test_local_parser_runs_kit_zip_pipeline(
    tmp_path: Path, test_settings: Settings
) -> None:
    fake = tmp_path / "fake_mineru_kit.py"
    fake.write_text(
        "\n".join(
            [
                "import json, sys, zipfile",
                "from pathlib import Path",
                "output = Path(sys.argv[2])",
                "payload = json.loads(%r)" % json.dumps(STRUCTURED_PAYLOAD),
                "with zipfile.ZipFile(output / 'result.zip', 'w') as archive:",
                "    archive.writestr('structured_content.json', json.dumps(payload, ensure_ascii=False))",
                "    archive.writestr('markdown.md', '## 第一章 概述')",
                "    archive.writestr('images/table_1.jpg', b'table-image')",
                "    archive.writestr('images/fig_1.png', b'figure-image')",
                "    archive.writestr('images/chart_1.jpg', b'chart-image')",
            ]
        ),
        encoding="utf-8",
    )
    pdf_path = tmp_path / "uploads" / "doc_1" / "original.pdf"
    pdf_path.parent.mkdir(parents=True)
    document = fitz.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    settings = Settings(
        root_dir=test_settings.root_dir,
        config_path=test_settings.config_path,
        data_dir=test_settings.data_dir,
        database_url=test_settings.database_url,
        app=test_settings.app,
        mineru_local_command=(
            f'"{sys.executable}" "{fake}" {{input}} {{output}}'
        ),
    )
    parser = MinerULocalParser(settings, document_id="doc_1", file_name="示例.pdf")

    parsed = asyncio.run(parser.parse(pdf_path))

    assert [block.block_type for block in parsed.blocks] == [
        "title",
        "title",
        "text",
        "table",
        "image",
        "chart",
    ]
    assert parsed.parser_mode == "local"
    assert (settings.data_dir / "parsed" / "doc_1" / "document.md").is_file()
