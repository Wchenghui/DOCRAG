from __future__ import annotations

from app.domain.schemas import Chunk


def build_embedding_text(chunk: Chunk, document_title: str) -> str:
    # 表格切片内容多为数字矩阵，缺少文档与章节语境时向量语义差，检索容易漏召回；
    # 仅用于嵌入输入，落库 content、BM25 与引用展示仍保持原文。
    if chunk.content_type != "table":
        return chunk.content
    title = document_title.strip()
    section = " / ".join(part.strip() for part in chunk.section_path if part.strip())
    prefix = "\n".join(part for part in (title, section) if part)
    if not prefix:
        return chunk.content
    return f"{prefix}\n{chunk.content}"
