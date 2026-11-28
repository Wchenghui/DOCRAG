from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from app.domain.schemas import Chunk, SearchHit


@dataclass(frozen=True)
class ParentGroup:
    """由相邻子片段聚合出的虚拟父片段，不写入向量/BM25 索引。"""

    parent_id: str
    children: tuple[Chunk, ...]
    content: str
    page_start: int
    page_end: int
    section_path: list[str]
    content_type: str
    order_index: int

    def as_chunk(self) -> Chunk:
        # 单子片段分组必须返回原切片，否则表格/图片的结构元数据会丢失。
        if len(self.children) == 1:
            return self.children[0]
        first = self.children[0]
        return Chunk(
            chunk_id=self.parent_id,
            document_id=first.document_id,
            content=self.content,
            page_start=self.page_start,
            page_end=self.page_end,
            section_path=list(self.section_path),
            parent_id=None,
            content_type=self.content_type,
            order_index=self.order_index,
        )


@dataclass(frozen=True)
class ParentIndex:
    groups: dict[str, ParentGroup]
    by_child: dict[str, str]


@dataclass(frozen=True)
class ExpandedHit:
    chunk: Chunk
    matched_chunk_ids: tuple[str, ...]
    expanded: bool = False


@dataclass
class ExpansionOutcome:
    hits: list[ExpandedHit] = field(default_factory=list)
    expanded_count: int = 0
    trace: dict[str, Any] = field(default_factory=dict)


def build_parent_index(
    children: Sequence[Chunk],
    *,
    target_chars: int,
    section_depth: int = 1,
) -> ParentIndex:
    """按章节前缀把连续子片段聚成父片段，父片段不跨预算、不截断子片段。"""
    target = max(1, target_chars)
    depth = max(0, section_depth)
    ordered = sorted(children, key=lambda chunk: (chunk.document_id, chunk.order_index))

    groups: dict[str, ParentGroup] = {}
    by_child: dict[str, str] = {}
    current: list[Chunk] = []
    current_key: tuple[str, ...] = ()
    current_size = 0

    def flush() -> None:
        nonlocal current, current_size
        if not current:
            return
        first = current[0]
        # “虚拟父片段 ID”，用于标识整个组，文档ID + "__p" + 组内第一个子片段的原文顺序号（补齐4位）
        parent_id = f"{first.document_id}__p{first.order_index:04d}"
        content_type = (
            first.content_type
            if all(chunk.content_type == first.content_type for chunk in current)
            else "text"
        )
        groups[parent_id] = ParentGroup(
            parent_id=parent_id,
            children=tuple(current),
            content="\n".join(chunk.content for chunk in current),
            page_start=min(chunk.page_start for chunk in current),
            page_end=max(chunk.page_end for chunk in current),
            section_path=list(current_key[1:]),
            content_type=content_type,
            order_index=first.order_index,
        )
        for chunk in current:
            by_child[chunk.chunk_id] = parent_id
        current = []
        current_size = 0

    for chunk in ordered:
        # 文档 ID 参与分组键：多文档同章节名/同序号时不能合并父片段。
        key = (chunk.document_id, *chunk.section_path[:depth])
        if _is_standalone(chunk):
            # 结构化表格/图片依赖自身元数据展示，不参与父片段聚合。
            flush()
            current = [chunk]
            current_key = key
            current_size = len(chunk.content) + 1
            flush()
            continue
        same_section = bool(current) and key == current_key
        if current and (
            not same_section or current_size + len(chunk.content) + 1 > target
        ):
            flush()
        current.append(chunk)
        current_key = key
        current_size += len(chunk.content) + 1

    flush()
    return ParentIndex(groups=groups, by_child=by_child)


def _is_standalone(chunk: Chunk) -> bool:
    if chunk.content_type in {"image", "chart"}:
        return True
    if chunk.content_type == "table":
        # 只有解析出层级表头的表格才需要独立展示；纯文本兜底表格仍可聚合。
        table = chunk.metadata.get("table") or {}
        return bool(table.get("header_labels"))
    return False


def expand_hits(
    hits: Sequence[SearchHit],
    index: ParentIndex,
) -> ExpansionOutcome:
    """用父片段替换命中子片段；同一父片段只保留一个上下文块。"""
    outcome = ExpansionOutcome()
    positions: dict[str, int] = {}
    entries: dict[str, dict[str, Any]] = {}
    expanded_order: list[str] = []

    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        parent_id = index.by_child.get(chunk.chunk_id)
        group = index.groups.get(parent_id) if parent_id else None
        if group is None or len(group.children) < 2:
            outcome.hits.append(
                ExpandedHit(
                    chunk=chunk,
                    matched_chunk_ids=(chunk.chunk_id,),
                )
            )
            continue

        existing = positions.get(group.parent_id)
        if existing is not None:
            previous = outcome.hits[existing]
            outcome.hits[existing] = replace(
                previous,
                matched_chunk_ids=previous.matched_chunk_ids + (chunk.chunk_id,),
            )
            entry = entries[group.parent_id]
            entry["matched_chunk_ids"].append(chunk.chunk_id)
            entry["matched_hit_ranks"].append(rank)
            continue

        positions[group.parent_id] = len(outcome.hits)
        outcome.hits.append(
            ExpandedHit(
                chunk=group.as_chunk(),
                matched_chunk_ids=(chunk.chunk_id,),
                expanded=True,
            )
        )
        expanded_order.append(group.parent_id)
        entries[group.parent_id] = {
            "parent_id": group.parent_id,
            "page_start": group.page_start,
            "page_end": group.page_end,
            "section": "/".join(group.section_path),
            "content_chars": len(group.content),
            "child_count": len(group.children),
            "matched_chunk_ids": [chunk.chunk_id],
            "matched_hit_ranks": [rank],
        }

    outcome.expanded_count = len(expanded_order)
    outcome.trace = {
        "expanded_sources": outcome.expanded_count,
        "source_count": len(outcome.hits),
        "expanded": [entries[parent_id] for parent_id in expanded_order],
    }
    return outcome
