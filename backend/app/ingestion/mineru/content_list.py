from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.core.logging import get_logger
from app.domain.schemas import ParsedBlock, ParsedDocument

logger = get_logger(__name__)

SKIPPED_TYPES = {
    "header",
    "footer",
    "page_number",
    "page_footnote",
    "aside_text",
    "discarded",
}


def load_content_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("content_list", "blocks", "items"):
            items = data.get(key)
            if isinstance(items, list):
                return [item for item in items if isinstance(item, dict)]
    raise ValueError(f"无法识别的 content_list 结构：{path}")


def build_parsed_document_from_content_list(
    items: Iterable[dict[str, Any]],
    *,
    content_source_root: Path,
    output_dir: Path,
    data_dir: Path,
    document_id: str,
    file_name: str,
    parser_mode: str,
    page_count: int,
    markdown_path: Path | None = None,
    parser_name: str = "mineru",
    source: str = "content_list",
) -> ParsedDocument:
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    # 按 (层级, 标题) 入栈；只看栈长度无法处理“4 级标题直接出现”的情况，
    # 会把同级的后续标题误当成其子级。
    section_stack: list[tuple[int, str]] = []
    blocks: list[ParsedBlock] = []
    copied_assets: set[Path] = set()
    max_page = 0
    order = 0

    for item in items:
        if not isinstance(item, dict):
            continue
        block_type = str(item.get("type") or "text").strip()
        if block_type in SKIPPED_TYPES:
            continue

        page_idx = item.get("page_idx")
        try:
            page_no = int(page_idx) + 1
        except (TypeError, ValueError):
            page_no = max_page or 1
        page_no = max(1, page_no)
        max_page = max(max_page, page_no)

        raw_text = _block_text(block_type, item)
        text = raw_text.strip()
        asset_path = _copy_asset(
            item.get("img_path"),
            content_source_root=content_source_root,
            assets_dir=assets_dir,
            data_dir=data_dir,
            copied_assets=copied_assets,
        )

        if block_type == "title" and text:
            level = _title_level(item)
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            section_stack.append((level, text))
        section_path = [title for _, title in section_stack]

        blocks.append(
            ParsedBlock(
                page_no=page_no,
                block_type="title" if block_type == "title" else block_type,
                text=text,
                bbox=normalize_bbox(item.get("bbox")),
                asset_path=asset_path,
                section_path=section_path,
                order=order,
            )
        )
        order += 1

    _prune_assets(assets_dir, copied_assets)
    resolved_page_count = max(page_count, max_page)
    markdown_relative = None
    if markdown_path and markdown_path.is_file():
        markdown_relative = _relative_to_data(markdown_path, data_dir)

    return ParsedDocument(
        document_id=document_id,
        file_name=file_name,
        page_count=resolved_page_count,
        parser_mode=parser_mode,  # type: ignore[arg-type]
        parser_name=parser_name,
        parsed_at=datetime.now(timezone.utc),
        blocks=blocks,
        markdown_path=markdown_relative,
        metadata={"source": source},
    )


def _block_text(block_type: str, item: dict[str, Any]) -> str:
    if block_type == "table":
        parts = [
            _join_strings(item.get("table_caption")),
            str(item.get("table_body") or "").strip(),
            _join_strings(item.get("table_footnote")),
        ]
        return "\n".join(part for part in parts if part)
    if block_type in {"image", "chart"}:
        return "\n".join(
            part
            for part in (
                _join_strings(item.get("img_caption")),
                _join_strings(item.get("image_caption")),
                _join_strings(item.get("img_footnote")),
            )
            if part
        )
    if block_type == "list":
        items = item.get("list_items")
        if isinstance(items, list):
            return "\n".join(f"- {str(value).strip()}" for value in items if str(value).strip())
        return str(item.get("text") or "").strip()
    if block_type in {"equation", "interline_equation"}:
        return str(item.get("text") or item.get("latex") or "").strip()
    return str(item.get("text") or "").strip()


def _join_strings(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return ""


def _title_level(item: dict[str, Any]) -> int:
    raw = item.get("text_level") or item.get("level") or 1
    try:
        level = int(raw)
    except (TypeError, ValueError):
        level = 1
    return min(max(level, 1), 6)


def normalize_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if all(isinstance(item, (int, float)) for item in value[:4]) and len(value) >= 4:
        return [float(item) for item in value[:4]]
    coordinates: list[float] = []
    for item in value:
        if isinstance(item, (list, tuple)):
            coordinates.extend(
                float(number) for number in item if isinstance(number, (int, float))
            )
    if len(coordinates) < 4:
        return None
    xs = coordinates[0::2]
    ys = coordinates[1::2]
    if not xs or not ys or len(xs) != len(ys):
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def _copy_asset(
    raw_path: Any,
    *,
    content_source_root: Path,
    assets_dir: Path,
    data_dir: Path,
    copied_assets: set[Path],
) -> str | None:
    if not raw_path:
        return None
    raw_string = str(raw_path).strip().replace("\\", "/")
    if not raw_string:
        return None
    source = (content_source_root / raw_string).resolve()
    root = content_source_root.resolve()
    if not source.is_file() or not source.is_relative_to(root):
        return None

    relative = Path(raw_string)
    if relative.is_absolute() or ".." in relative.parts:
        relative = Path(source.name)
    target = (assets_dir / relative).resolve()
    if not target.is_relative_to(assets_dir.resolve()):
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    if target not in copied_assets:
        # 同路径资源在重新解析后可能内容变化，必须原子覆盖而不是沿用旧图。
        tmp = target.with_name(f".{target.name}.tmp")
        try:
            shutil.copyfile(source, tmp)
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        copied_assets.add(target)
    return _relative_to_data(target, data_dir)


def _prune_assets(assets_dir: Path, kept: set[Path]) -> None:
    """删除本次解析未引用的旧资源，避免资源接口继续返回上一版图片。"""
    for path in assets_dir.rglob("*"):
        if path.is_file() and path.resolve() not in kept:
            path.unlink(missing_ok=True)
    directories = sorted(
        (path for path in assets_dir.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            pass


def _relative_to_data(path: Path, data_dir: Path) -> str:
    try:
        return path.resolve().relative_to(data_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
