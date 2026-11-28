from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.ingestion.sections import infer_heading_level

TITLE_TYPES = {"title", "doc_title", "paragraph_title"}


def load_structured_content(path: Path) -> list[dict[str, Any]]:
    """读取 MinerU 4.x structured_content.json 并转换为内部 content_list 结构。

    4.x 的块字段是 content/captions/footnotes/image_source，旧 builder 使用
    text/table_body/img_path；在入口处归一化，避免下游再分叉一套解析逻辑。
    """
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        pages = data.get("pages")
        if isinstance(pages, list):
            items = _convert_pages(pages)
            if not items:
                raise ValueError(f"structured_content 中未解析出块：{path}")
            return items
        for key in ("content_list", "blocks", "items"):
            items = data.get(key)
            if isinstance(items, list):
                return [item for item in items if isinstance(item, dict)]
    raise ValueError(f"无法识别的 structured_content 结构：{path}")


def _convert_pages(pages: list[Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_idx = page.get("page_idx", page.get("page_index"))
        blocks = page.get("blocks") or page.get("para_blocks") or []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            item = _convert_block(block)
            if page_idx is not None:
                item["page_idx"] = page_idx
            items.append(item)
    return items


def _convert_block(block: dict[str, Any]) -> dict[str, Any]:
    raw_type = str(block.get("type") or "text").strip()
    content = _content_text(block.get("content"))
    item: dict[str, Any] = {"type": raw_type, "bbox": block.get("bbox")}

    if raw_type in TITLE_TYPES:
        item["type"] = "title"
        text = content or str(block.get("text") or "").strip()
        item["text"] = text
        # MinerU 4.x 常把各级 paragraph_title 统一标成 level=2，直接用会得到
        # 错误的扁平章节路径；优先按标题编号推断，无法识别时再回退其 level。
        item["text_level"] = (
            infer_heading_level(text)
            or block.get("level")
            or block.get("text_level")
            or 1
        )
        return item

    if raw_type == "table":
        item["table_caption"] = _as_list(block.get("captions"))
        item["table_body"] = content or str(block.get("table_body") or "").strip()
        item["table_footnote"] = _as_list(block.get("footnotes"))
        item["img_path"] = block.get("image_source") or block.get("img_path")
        return item

    if raw_type in {"image", "chart"}:
        # MinerU 4.x 把柱状图等图表单独标为 chart，字段与 image 一致。
        # 保留 chart 独立类型：查询期对图表使用数值提取专用提示词。
        captions = _as_list(block.get("captions") or block.get("img_caption"))
        if content and content not in captions:
            captions.append(content)
        item["type"] = raw_type
        item["img_caption"] = captions
        item["img_footnote"] = _as_list(
            block.get("footnotes") or block.get("img_footnote")
        )
        item["img_path"] = block.get("image_source") or block.get("img_path")
        return item

    item["text"] = content or str(block.get("text") or "").strip()
    for key in (
        "text_level",
        "table_caption",
        "table_body",
        "table_footnote",
        "img_caption",
        "img_footnote",
        "img_path",
    ):
        if key in block and key not in item:
            item[key] = block[key]
    return item


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_content_text(item) for item in value]
        return "\n".join(part for part in parts if part)
    if isinstance(value, dict):
        for key in ("content", "text", "html"):
            if key in value:
                text = _content_text(value[key])
                if text:
                    return text
    return ""


def _as_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        items = [_content_text(item) for item in value]
        return [item for item in items if item]
    return []
