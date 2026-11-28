from __future__ import annotations

import re
from pathlib import Path

from app.core.logging import get_logger
from app.domain.schemas import ParsedDocument

logger = get_logger(__name__)

MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
WHITESPACE = re.compile(r"\s+")

CHAPTER_HEADING = re.compile(r"^第[0-9一二三四五六七八九十百零〇]+(?:章|节|篇|部分)")
CHINESE_NUMBER_HEADING = re.compile(r"^[一二三四五六七八九十百零〇]+、")
PAREN_CHINESE_HEADING = re.compile(r"^\([一二三四五六七八九十百零〇]+\)")
LATIN_HEADING = re.compile(r"^[A-Z][.、]")
DIGIT_HEADING = re.compile(r"^(\d+(?:\.\d+)*)[、.．]")
PAREN_DIGIT_HEADING = re.compile(r"^\(\d+\)")
YEAR_PREFIX = re.compile(r"^(?:19|20)\d{2}[.\-/年]")

EXACT_LEVELS = {"重要提示": 1}
IGNORED_HEADINGS = {"目录"}


def enrich_sections_from_markdown(
    document: ParsedDocument, markdown_path: Path
) -> bool:
    if any(block.section_path for block in document.blocks):
        return False
    if not markdown_path.is_file():
        return False
    try:
        markdown = markdown_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        logger.warning("failed to read markdown for section enrichment: %s", markdown_path)
        return False

    levels = _markdown_heading_levels(markdown)
    if not levels:
        return False

    stack: list[tuple[int, str]] = []
    changed = False
    for block in sorted(document.blocks, key=lambda item: item.order):
        if block.block_type != "table":
            for line in block.text.splitlines():
                level = levels.get(_normalize(line))
                if level is None:
                    continue
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, line.strip()))
        if stack:
            block.section_path = [text for _, text in stack]
            changed = True

    if changed:
        logger.info(
            "enriched sections from markdown document=%s blocks=%s",
            document.document_id,
            len(document.blocks),
        )
    return changed


def _markdown_heading_levels(markdown: str) -> dict[str, int]:
    levels: dict[str, int] = {}
    for line in markdown.splitlines():
        match = MARKDOWN_HEADING.match(line)
        if not match:
            continue
        text = match.group(2).strip()
        if not text or text in IGNORED_HEADINGS:
            continue
        level = infer_heading_level(text)
        if level is None:
            continue
        levels.setdefault(_normalize(text), level)
    return levels


def infer_heading_level(text: str) -> int | None:
    """按中文编号规则推断标题层级；无法识别时返回 None。"""
    cleaned = _normalize(text)
    if len(cleaned) < 2:
        return None
    if cleaned in EXACT_LEVELS:
        return EXACT_LEVELS[cleaned]
    if CHAPTER_HEADING.match(cleaned):
        return 1
    if CHINESE_NUMBER_HEADING.match(cleaned):
        return 2
    if PAREN_CHINESE_HEADING.match(cleaned):
        return 3
    if LATIN_HEADING.match(cleaned):
        return 4
    if PAREN_DIGIT_HEADING.match(cleaned):
        return 5
    if YEAR_PREFIX.match(cleaned):
        return None
    digit_match = DIGIT_HEADING.match(cleaned)
    if digit_match:
        parts = digit_match.group(1).count(".") + 1
        return min(3 + parts, 6)
    return None


def _normalize(text: str) -> str:
    text = MARKDOWN_LINK.sub(r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = text.replace("（", "(").replace("）", ")")
    return WHITESPACE.sub("", text).strip("#").strip()
