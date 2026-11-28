from __future__ import annotations

import asyncio
import dataclasses

import fitz
import pytest

from app.core.errors import AppError
from app.ingestion.mineru.online import MinerUOnlineParser


def _write_pdf(path, pages: int) -> None:
    document = fitz.open()
    for index in range(pages):
        page = document.new_page()
        page.insert_text((72, 72), f"page {index + 1}")
    document.save(path)
    document.close()


def test_online_parser_rejects_page_limit(test_settings) -> None:
    settings = dataclasses.replace(
        test_settings,
        mineru_online_api_key="mineru-test-key",
        mineru_max_pages=2,
    )
    pdf_path = test_settings.root_dir / "long.pdf"
    _write_pdf(pdf_path, pages=3)
    parser = MinerUOnlineParser(
        settings, document_id="doc_test", file_name="long.pdf"
    )

    with pytest.raises(AppError) as excinfo:
        asyncio.run(parser.parse(pdf_path))

    assert excinfo.value.code == "mineru_page_limit"
    assert "3 页" in excinfo.value.message


def test_online_parser_requires_key(test_settings) -> None:
    pdf_path = test_settings.root_dir / "small.pdf"
    _write_pdf(pdf_path, pages=1)
    parser = MinerUOnlineParser(
        test_settings, document_id="doc_test", file_name="small.pdf"
    )

    with pytest.raises(AppError) as excinfo:
        asyncio.run(parser.parse(pdf_path))

    assert excinfo.value.code == "mineru_online_not_configured"
