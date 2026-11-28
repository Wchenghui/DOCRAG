from __future__ import annotations

import re

from app.core.logging import get_logger
from app.domain.schemas import Citation
from app.retrieval.context_builder import ContextSource

logger = get_logger(__name__)

CITATION_PATTERN = re.compile(r"\[(\d{1,3})\]")
QUOTE_LIMIT = 300


def extract_citation_numbers(answer: str, source_count: int) -> list[int]:
    numbers: set[int] = set()
    for match in CITATION_PATTERN.finditer(answer):
        number = int(match.group(1))
        if 1 <= number <= source_count:
            numbers.add(number)
    return sorted(numbers)


def build_citations(
    answer: str,
    sources: list[ContextSource],
    *,
    enable_table_enhancement: bool = False,
    enable_image_enhancement: bool = False,
) -> list[Citation]:
    if not sources:
        return []
    numbers = extract_citation_numbers(answer, len(sources))
    if not numbers:
        logger.warning("answer contains no valid citation marker; returning all sources")
        numbers = [source.number for source in sources]

    by_number = {source.number: source for source in sources}
    citations: list[Citation] = []
    for number in numbers:
        source = by_number.get(number)
        if source is None:
            continue
        chunk = source.chunk
        quote = " ".join(chunk.content.split())
        if len(quote) > QUOTE_LIMIT:
            quote = quote[:QUOTE_LIMIT].rstrip() + "…"
        metadata = chunk.metadata or {}
        table = None
        if enable_table_enhancement and chunk.content_type == "table":
            raw = metadata.get("table") or {}
            if raw.get("markdown"):
                table = {
                    "header_labels": raw.get("header_labels") or [],
                    "headers": raw.get("headers") or [],
                    "rows": raw.get("rows") or [],
                    "markdown": raw.get("markdown") or "",
                    "caption": raw.get("caption") or [],
                    "footnote": raw.get("footnote") or [],
                    "image": raw.get("image"),
                }
        image = None
        if enable_image_enhancement and chunk.content_type in {"image", "chart"}:
            raw = metadata.get("image") or {}
            if raw.get("path"):
                image = {
                    "path": raw.get("path"),
                    "caption": raw.get("caption"),
                    "context": raw.get("context"),
                    "description": raw.get("description"),
                    "description_source": raw.get("description_source"),
                }
        citations.append(
            Citation(
                citation_id=f"cite_{number}",
                document_id=chunk.document_id,
                file_name=source.file_name,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section="/".join(chunk.section_path),
                chunk_ids=list(source.matched_chunk_ids) or [chunk.chunk_id],
                quote=quote,
                expanded=source.expanded,
                content_type=chunk.content_type,
                table=table,
                image=image,
            )
        )
    return citations
