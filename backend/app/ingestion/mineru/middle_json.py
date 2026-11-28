from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.core.logging import get_logger
from app.domain.schemas import ParsedBlock, ParsedDocument
from app.ingestion.mineru.content_list import normalize_bbox

logger = get_logger(__name__)


def build_parsed_document_from_middle_json(
    path: Path,
    *,
    output_dir: Path,
    data_dir: Path,
    document_id: str,
    file_name: str,
    parser_mode: str,
    page_count: int,
    markdown_path: Path | None = None,
    parser_name: str = "mineru",
) -> ParsedDocument:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    pages = data.get("pdf_info") or data.get("pages") or []
    section_stack: list[str] = []
    blocks: list[ParsedBlock] = []
    order = 0
    max_page = 0

    for page in pages:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx", page.get("page_index", 0))
        try:
            page_no = max(1, int(page_idx) + 1)
        except (TypeError, ValueError):
            page_no = 1
        max_page = max(max_page, page_no)
        page_blocks = page.get("para_blocks") or page.get("blocks") or []
        for block in page_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "text")
            if block_type in {"header", "footer", "page_number", "discarded"}:
                continue
            text = _extract_text(block).strip()
            if block_type == "title" and text:
                level = _title_level(block)
                while len(section_stack) >= level:
                    section_stack.pop()
                section_stack.append(text)
            blocks.append(
                ParsedBlock(
                    page_no=page_no,
                    block_type=block_type,
                    text=text,
                    bbox=normalize_bbox(block.get("bbox")),
                    asset_path=None,
                    section_path=list(section_stack),
                    order=order,
                )
            )
            order += 1

    if not blocks:
        raise ValueError(f"middle.json 中未解析出文本块：{path}")

    markdown_relative = None
    if markdown_path and markdown_path.is_file():
        try:
            markdown_relative = (
                markdown_path.resolve().relative_to(data_dir.resolve()).as_posix()
            )
        except ValueError:
            markdown_relative = markdown_path.as_posix()

    return ParsedDocument(
        document_id=document_id,
        file_name=file_name,
        page_count=max(page_count, max_page),
        parser_mode=parser_mode,  # type: ignore[arg-type]
        parser_name=parser_name,
        parsed_at=datetime.now(timezone.utc),
        blocks=blocks,
        markdown_path=markdown_relative,
        metadata={"source": "middle_json"},
    )


def _extract_text(block: dict[str, Any]) -> str:
    collected: list[str] = []
    for value in _iter_text(block):
        text = value.strip()
        if text and (not collected or collected[-1] != text):
            collected.append(text)
    return "\n".join(collected)


def _iter_text(value: Any) -> Iterator[str]:
    if isinstance(value, dict):
        for key in ("content", "text", "html"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                yield candidate
        for key in ("lines", "spans", "blocks"):
            nested = value.get(key)
            if isinstance(nested, list):
                for item in nested:
                    yield from _iter_text(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_text(item)


def _title_level(block: dict[str, Any]) -> int:
    raw = block.get("level") or block.get("text_level") or 1
    try:
        return min(max(int(raw), 1), 6)
    except (TypeError, ValueError):
        return 1
