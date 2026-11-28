from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.core.config import ChunkerSettings
from app.domain.schemas import Chunk, ParsedBlock, ParsedDocument
from app.ingestion.tables import CELL_SEPARATOR, StructuredTable, parse_structured_table

# 表格和图片依赖自身元数据展示，不能与正文合并；图表同图片处理。
STANDALONE_TYPES = {"table", "image", "chart"}
# 图片上下文只取邻接正文的前后各一段，避免把整页文字塞进图片切片。
IMAGE_CONTEXT_CHARS = 300


@dataclass
class _Piece:
    text: str
    page_no: int
    section_path: list[str]
    content_type: str
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_document(
    document: ParsedDocument,
    settings: ChunkerSettings | None = None,
) -> list[Chunk]:
    chunker = settings or ChunkerSettings()
    pieces = _pieces_from_blocks(document.blocks, chunker)
    chunks: list[Chunk] = []
    current: list[_Piece] = []
    current_size = 0

    def flush() -> None:
        nonlocal current, current_size
        if not current:
            return
        content = "\n".join(piece.text for piece in current).strip()
        if not content:
            current = []
            current_size = 0
            return
        pages = [piece.page_no for piece in current]
        content_type = (
            current[0].content_type
            if all(piece.content_type == current[0].content_type for piece in current)
            else "text"
        )
        chunks.append(
            _make_chunk(
                document_id=document.document_id,
                index=len(chunks),
                content=content,
                page_start=min(pages),
                page_end=max(pages),
                section_path=current[0].section_path,
                content_type=content_type,
                metadata=current[0].metadata if len(current) == 1 else {},
            )
        )
        current = []
        current_size = 0

    for piece in pieces:
        if piece.content_type in STANDALONE_TYPES:
            # 表格块与图片块独立成片，避免被并入正文导致结构元数据丢失。
            flush()
            current = [piece]
            current_size = len(piece.text)
            flush()
            continue
        section_changed = bool(
            current and current[-1].section_path != piece.section_path
        )
        if current and (
            section_changed or current_size + len(piece.text) + 1 > chunker.target_chars
        ):
            flush()
        current.append(piece)
        current_size += len(piece.text) + 1

    flush()
    _merge_short_tail(chunks, chunker)
    return chunks


def _pieces_from_blocks(
    blocks: list[ParsedBlock], settings: ChunkerSettings
) -> list[_Piece]:
    ordered = sorted(blocks, key=lambda item: item.order)
    pieces: list[_Piece] = []
    for index, block in enumerate(ordered):
        block_type = block.block_type.lower()
        if block_type in {"image", "chart"}:
            image_piece = _image_piece(ordered, index, block, content_type=block_type)
            if image_piece is not None:
                pieces.append(image_piece)
            continue
        text = block.text.strip()
        if not text:
            continue
        if block_type == "table":
            pieces.extend(_table_pieces(text, block, settings))
            continue
        for part in split_long_text(
            text, settings.target_chars, settings.overlap_chars
        ):
            pieces.append(
                _Piece(
                    text=part,
                    page_no=block.page_no,
                    section_path=list(block.section_path),
                    content_type="text",
                )
            )
    return pieces


def _image_piece(
    blocks: list[ParsedBlock],
    index: int,
    block: ParsedBlock,
    *,
    content_type: str,
) -> _Piece | None:
    caption = block.text.strip()
    previous = _neighbor_text(blocks, index, -1)
    following = _neighbor_text(blocks, index, 1)
    context = "\n".join(part for part in (previous, following) if part)
    content = "\n".join(part for part in (caption, context) if part).strip()
    if not content:
        return None
    return _Piece(
        text=content,
        page_no=block.page_no,
        section_path=list(block.section_path),
        content_type=content_type,
        metadata={
            # 图表与图片共用 image 元数据键，视觉增强与引用展示无需分叉。
            "image": {
                "path": _asset_relative(block.asset_path),
                "caption": caption or None,
                "context": context,
            }
        },
    )


def _neighbor_text(blocks: list[ParsedBlock], index: int, step: int) -> str:
    section = blocks[index].section_path
    pointer = index + step
    while 0 <= pointer < len(blocks):
        candidate = blocks[pointer]
        if candidate.section_path != section:
            return ""
        if candidate.block_type.lower() == "text" and candidate.text.strip():
            return candidate.text.strip()[:IMAGE_CONTEXT_CHARS]
        pointer += step
    return ""


def _table_pieces(
    text: str, block: ParsedBlock, settings: ChunkerSettings
) -> list[_Piece]:
    table = parse_structured_table(text)
    if table is None:
        # 非 HTML/Markdown 表格只能按字符切分，避免直接放弃或整体超长。
        return [
            _Piece(
                text=part,
                page_no=block.page_no,
                section_path=list(block.section_path),
                content_type="table",
                metadata={"table": {"image": _asset_relative(block.asset_path)}},
            )
            for part in split_long_text(
                text, settings.target_chars, settings.overlap_chars
            )
        ]

    labels = table.column_labels
    label_text = CELL_SEPARATOR.join(labels)
    groups = _group_table_rows(
        table.body_rows,
        settings.target_chars,
        len(label_text) + 1 if label_text else 0,
    )
    image = _asset_relative(block.asset_path)
    pieces: list[_Piece] = []
    for index, rows in enumerate(groups):
        parts: list[str] = []
        # 表格标题只出现在首块，脚注只出现在末块，避免重复污染。
        if index == 0:
            parts.extend(table.before)
        if label_text:
            parts.append(label_text)
        parts.extend(CELL_SEPARATOR.join(row) for row in rows)
        if index == len(groups) - 1:
            parts.extend(table.after)
        content = "\n".join(parts).strip()
        if not content:
            continue
        subtable = StructuredTable(
            header_rows=table.header_rows,
            body_rows=rows,
        )
        # 标题与脚注只挂在首/末块，查询期渲染时不会在每块重复出现。
        pieces.append(
            _Piece(
                text=content,
                page_no=block.page_no,
                section_path=list(block.section_path),
                content_type="table",
                metadata={
                    "table": {
                        "header_labels": labels,
                        "headers": table.header_rows,
                        "rows": rows,
                        "caption": table.before if index == 0 else [],
                        "footnote": table.after if index == len(groups) - 1 else [],
                        "image": image,
                        "markdown": subtable.markdown(),
                    }
                },
            )
        )
    return pieces


def _group_table_rows(
    rows: list[list[str]], target_chars: int, header_size: int
) -> list[list[str]]:
    # 每块都重复表头，保证被切开的后续块仍能独立表达列含义。
    groups: list[list[str]] = []
    current: list[str] = []
    current_size = header_size
    for row in rows:
        row_size = len(CELL_SEPARATOR.join(row)) + 1
        if current and current_size + row_size > target_chars:
            groups.append(current)
            current = []
            current_size = header_size
        current.append(row)
        current_size += row_size
    if current:
        groups.append(current)
    return groups or [[]]


def _asset_relative(path: str | None) -> str | None:
    if not path:
        return None
    normalized = path.replace("\\", "/")
    marker = normalized.find("assets/")
    return normalized[marker:] if marker >= 0 else normalized


def split_long_text(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= target_chars:
        return [text]
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + target_chars, length)
        if end < length:
            window = text[start:end]
            cut = _find_cut(window, target_chars)
            end = start + cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        start = max(end - overlap_chars, start + 1)
    return pieces


def _find_cut(window: str, target_chars: int) -> int:
    minimum = max(int(target_chars * 0.5), 1)
    for index in range(len(window) - 1, minimum - 1, -1):
        if window[index] in "。！？；\n":
            return index + 1
    for index in range(len(window) - 1, minimum - 1, -1):
        if window[index] in "，、： ":
            return index + 1
    return len(window)


def _make_chunk(
    *,
    document_id: str,
    index: int,
    content: str,
    page_start: int,
    page_end: int,
    section_path: list[str],
    content_type: str,
    metadata: dict[str, Any] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=f"{document_id}__c{index:04d}",
        document_id=document_id,
        content=content,
        page_start=max(1, page_start),
        page_end=max(page_start, page_end),
        section_path=section_path,
        parent_id=None,
        content_type=content_type,
        order_index=index,
        metadata=dict(metadata or {}),
    )


def _merge_short_tail(chunks: list[Chunk], settings: ChunkerSettings) -> None:
    if len(chunks) < 2:
        return
    last = chunks[-1]
    previous = chunks[-2]
    if len(last.content) >= settings.min_chars:
        return
    # 表格/图片块带结构元数据，合并会破坏按行切分的边界，因此保持独立。
    if {previous.content_type, last.content_type} & STANDALONE_TYPES:
        return
    if previous.content_type != last.content_type:
        return
    if previous.section_path != last.section_path:
        return
    if len(previous.content) + len(last.content) + 1 > int(settings.target_chars * 1.5):
        return
    previous.content = f"{previous.content}\n{last.content}"
    previous.page_end = max(previous.page_end, last.page_end)
    chunks.pop()
