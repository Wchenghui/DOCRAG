from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from app.domain.interfaces import VisionProvider
from app.retrieval.context_builder import ContextHit
from app.retrieval.image_cache import ImageDescriptionCache

IMAGE_DESCRIPTION_PROMPT = (
    "请用中文客观描述这张文档图片，重点说明图片类型、可见文字与数字、"
    "图表结构和结论。只输出描述正文，不要寒暄或复述要求。"
)

# 图表切片用数值提取提示词：柱状图等问题的答案在具体数值里，通用描述
# 往往会漏掉关键年份对应的数据点。
CHART_DESCRIPTION_PROMPT = (
    "这是一张数据图表。请用中文提取图表中的具体数据：先说明图表类型与"
    "坐标轴、图例的含义，再逐项列出每个数据系列在各年份或类别下的具体"
    "数值，最后给出图表反映的核心结论。只输出提取结果，不要寒暄或复述要求。"
)


@dataclass
class EnhancementOutcome:
    hits: list[ContextHit]
    table_count: int = 0
    image_count: int = 0
    image_candidates: int = 0
    # 实际发起的视觉调用次数（含失败），用于与成功数、缓存命中数区分。
    image_attempts: int = 0
    cache_hits: int = 0
    errors: list[str] = field(default_factory=list)
    latency_ms: int = 0
    # 逐张记录被描述的图片切片，日志据此直接看到"找到了哪些图"。
    details: list[dict[str, Any]] = field(default_factory=list)


def enhance_hits(
    hits: Sequence[ContextHit],
    *,
    enable_table: bool,
    enable_image: bool,
    assets_root: Path,
    vision: VisionProvider | None,
    cache: ImageDescriptionCache | None,
    prompt: str,
    prompt_version: str,
    max_images: int,
    max_description_chars: int,
) -> EnhancementOutcome:
    """按查询开关替换上下文正文；返回新的片段，不改动原始命中。"""
    started = time.perf_counter()
    outcome = EnhancementOutcome(hits=[])
    image_budget = max(0, max_images)

    def reserve_attempt() -> bool:
        # 外部调用发起前先占预算，失败也不会让后续图片继续突破上限。
        if outcome.image_attempts >= image_budget:
            return False
        outcome.image_attempts += 1
        return True

    for hit in hits:
        chunk = hit.chunk
        metadata = dict(chunk.metadata)
        content = chunk.content
        changed = False

        if enable_table and chunk.content_type == "table":
            table = dict(metadata.get("table") or {})
            if table.get("markdown"):
                content = _render_table(table)
                table["rendered"] = True
                metadata["table"] = table
                outcome.table_count += 1
                changed = True

        if enable_image and chunk.content_type in {"image", "chart"}:
            image = dict(metadata.get("image") or {})
            if image:
                outcome.image_candidates += 1
                is_chart = chunk.content_type == "chart"
                description, source, error = _describe_image(
                    chunk.chunk_id,
                    chunk.document_id,
                    image,
                    assets_root=assets_root,
                    vision=vision,
                    cache=cache,
                    prompt=CHART_DESCRIPTION_PROMPT if is_chart else prompt,
                    # 图表描述与图片描述的提示词不同，缓存键必须区分版本。
                    prompt_version=(
                        f"{prompt_version}-chart" if is_chart else prompt_version
                    ),
                    max_chars=max_description_chars,
                    reserve_attempt=reserve_attempt,
                )
                outcome.details.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "content_type": chunk.content_type,
                        "path": image.get("path"),
                        "caption": image.get("caption"),
                        "context": image.get("context"),
                        # 描述失败（source 为空）时也记录，便于和 errors 对照。
                        "source": source or None,
                    }
                )
                if error:
                    outcome.errors.append(error)
                if description:
                    image["description"] = description
                    image["description_source"] = source
                    content = _render_image(image, fallback=content)
                    metadata["image"] = image
                    outcome.image_count += 1
                    if source == "cache":
                        outcome.cache_hits += 1
                    changed = True

        if changed:
            chunk = chunk.model_copy(update={"content": content, "metadata": metadata})
        outcome.hits.append(
            ContextHit(
                chunk=chunk,
                matched_chunk_ids=hit.matched_chunk_ids,
                expanded=hit.expanded,
            )
        )

    return EnhancementOutcome(
        hits=outcome.hits,
        table_count=outcome.table_count,
        image_count=outcome.image_count,
        image_candidates=outcome.image_candidates,
        image_attempts=outcome.image_attempts,
        cache_hits=outcome.cache_hits,
        errors=outcome.errors,
        latency_ms=int((time.perf_counter() - started) * 1000),
        details=outcome.details,
    )


def _describe_image(
    chunk_id: str,
    document_id: str,
    image: dict,
    *,
    assets_root: Path,
    vision: VisionProvider | None,
    cache: ImageDescriptionCache | None,
    prompt: str,
    prompt_version: str,
    max_chars: int,
    reserve_attempt,
) -> tuple[str | None, str, str | None]:
    if vision is None:
        return None, "", f"{chunk_id}: 未配置视觉模型"
    image_path = _resolve_asset(assets_root, document_id, image.get("path"))
    if image_path is None:
        return None, "", f"{chunk_id}: 图片文件不存在"
    try:
        key = cache.key_for(image_path, vision.model_name, prompt_version) if cache else None
    except OSError as exc:
        return None, "", f"{chunk_id}: 图片文件不可读：{exc}"

    if cache and key:
        cached = cache.get(key)
        if cached:
            return cached[:max_chars], "cache", None

    # 缓存命中不占预算；真正要调用外部模型时才扣减。
    if not reserve_attempt():
        return None, "", None

    try:
        description = vision.describe_image(image_path, prompt=prompt)
    except Exception as exc:  # noqa: BLE001 - 单张图片失败不能中断问答
        return None, "", f"{chunk_id}: 视觉模型调用失败：{exc}"
    description = str(description or "").strip()
    if not description:
        return None, "", f"{chunk_id}: 视觉模型返回空描述"
    description = description[:max_chars]
    if cache and key:
        cache.put(key, description)
    return description, "vision", None


def _resolve_asset(
    assets_root: Path, document_id: str, raw_path: object
) -> Path | None:
    if not raw_path:
        return None
    root = (assets_root / document_id).resolve()
    candidate = (root / str(raw_path)).resolve()
    # 防止切片元数据中被注入 ../ 读取文档目录之外的文件。
    if not candidate.is_relative_to(root) or not candidate.is_file():
        return None
    return candidate


def _render_table(table: dict) -> str:
    parts: list[str] = []
    parts.extend(str(item) for item in table.get("caption") or [] if str(item).strip())
    parts.append(str(table.get("markdown") or "").strip())
    parts.extend(str(item) for item in table.get("footnote") or [] if str(item).strip())
    return "\n".join(part for part in parts if part)


def _render_image(image: dict, *, fallback: str) -> str:
    parts: list[str] = []
    caption = str(image.get("caption") or "").strip()
    context = str(image.get("context") or "").strip()
    description = str(image.get("description") or "").strip()
    if caption:
        parts.append(f"图片说明：{caption}")
    if context:
        parts.append(f"上下文：{context}")
    if description:
        parts.append(f"图片内容：{description}")
    return "\n".join(parts) or fallback
