from __future__ import annotations

from pathlib import Path

from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.schemas import ParsedDocument
from app.ingestion.mineru.artifacts import ParseArtifacts
from app.ingestion.mineru.content_list import (
    build_parsed_document_from_content_list,
    load_content_list,
)
from app.ingestion.mineru.middle_json import build_parsed_document_from_middle_json
from app.ingestion.mineru.structured_content import load_structured_content

logger = get_logger(__name__)


def build_parsed_document(
    artifacts: ParseArtifacts,
    *,
    output_dir: Path,
    data_dir: Path,
    document_id: str,
    file_name: str,
    parser_mode: str,
    page_count: int,
    markdown_path: Path | None = None,
) -> ParsedDocument:
    resolved_markdown = markdown_path or artifacts.markdown
    if artifacts.content_list is not None:
        try:
            items = load_content_list(artifacts.content_list)
            return build_parsed_document_from_content_list(
                items,
                content_source_root=artifacts.content_list.parent,
                output_dir=output_dir,
                data_dir=data_dir,
                document_id=document_id,
                file_name=file_name,
                parser_mode=parser_mode,
                page_count=page_count,
                markdown_path=resolved_markdown,
                source="content_list",
            )
        except (ValueError, TypeError) as exc:
            logger.warning(
                "failed to map %s, trying next artifact: %s",
                artifacts.content_list.name,
                exc,
            )

    if artifacts.structured_content is not None:
        try:
            items = load_structured_content(artifacts.structured_content)
            return build_parsed_document_from_content_list(
                items,
                content_source_root=artifacts.structured_content.parent,
                output_dir=output_dir,
                data_dir=data_dir,
                document_id=document_id,
                file_name=file_name,
                parser_mode=parser_mode,
                page_count=page_count,
                markdown_path=resolved_markdown,
                source="structured_content",
            )
        except (ValueError, TypeError) as exc:
            logger.warning(
                "failed to map %s, trying middle.json: %s",
                artifacts.structured_content.name,
                exc,
            )

    if artifacts.middle_json is not None:
        return build_parsed_document_from_middle_json(
            artifacts.middle_json,
            output_dir=output_dir,
            data_dir=data_dir,
            document_id=document_id,
            file_name=file_name,
            parser_mode=parser_mode,
            page_count=page_count,
            markdown_path=resolved_markdown,
        )

    raise AppError(
        "MinerU 解析产物中缺少 structured_content.json、content_list.json 或 middle.json",
        code="mineru_output_missing",
        status_code=502,
    )
