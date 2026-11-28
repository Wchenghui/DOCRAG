from __future__ import annotations

from pathlib import Path

import pymupdf

from app.core.errors import AppError


def pdf_page_count(path: Path) -> int:
    try:
        with pymupdf.open(path) as document:
            return int(document.page_count)
    except Exception as exc:
        raise AppError(
            f"无法读取 PDF 页数：{exc}", code="invalid_pdf", status_code=400
        ) from exc
