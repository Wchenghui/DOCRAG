from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from app.domain.schemas import Chunk


@dataclass(frozen=True)
class ContextHit:
    """进入上下文的片段；扩展后 chunk 为父片段，matched 保留命中子片段。"""

    chunk: Chunk
    matched_chunk_ids: tuple[str, ...] = ()
    expanded: bool = False


@dataclass(frozen=True)
class ContextSource:
    number: int
    chunk: Chunk
    document_id: str
    file_name: str
    matched_chunk_ids: tuple[str, ...] = ()
    expanded: bool = False

    @property
    def section(self) -> str:
        return "/".join(self.chunk.section_path)


@dataclass
class BuiltContext:
    text: str
    sources: list[ContextSource] = field(default_factory=list)
    dropped_chunks: int = 0


def build_context(
    hits: Sequence[ContextHit],
    file_names: dict[str, str],
    *,
    max_chars: int,
) -> BuiltContext:
    blocks: list[str] = []
    sources: list[ContextSource] = []
    used = 0
    dropped = 0

    for hit in hits:
        chunk = hit.chunk
        file_name = file_names.get(chunk.document_id)
        if not file_name:
            continue
        number = len(sources) + 1
        section = "/".join(chunk.section_path) or "未标注章节"
        header = (
            f"[{number}] 文件：{file_name} | 页码：{chunk.page_start}-{chunk.page_end}"
            f" | 章节：{section}"
        )
        body = chunk.content.strip()
        block = f"{header}\n{body}"
        separator = 2 if blocks else 0
        available = max_chars - used - separator
        if len(block) > available:
            if available < 200:
                dropped += len(hits) - len(sources)
                break
            body_limit = available - len(header) - 2
            if body_limit <= 0:
                dropped += len(hits) - len(sources)
                break
            body = body[:body_limit].rstrip() + "…"
            block = f"{header}\n{body}"
        blocks.append(block)
        used += len(block) + separator
        sources.append(
            ContextSource(
                number=number,
                chunk=chunk,
                document_id=chunk.document_id,
                file_name=file_name,
                matched_chunk_ids=hit.matched_chunk_ids,
                expanded=hit.expanded,
            )
        )

    return BuiltContext(
        text="\n\n".join(blocks),
        sources=sources,
        dropped_chunks=dropped,
    )
