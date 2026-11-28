from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

from sqlalchemy.orm import Session

from app.core.config import Settings, normalize_features
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db import repository
from app.domain.interfaces import ChatProvider, EmbeddingProvider, Reranker, VisionProvider
from app.domain.schemas import ChatRequest, SearchHit
from app.generation.prompts import build_messages
from app.indexing.bm25_store import BM25IndexStore
from app.indexing.faiss_store import FaissIndexStore
from app.retrieval.context_builder import ContextHit, ContextSource, build_context
from app.retrieval.dense import DocumentRef
from app.retrieval.enhancements import IMAGE_DESCRIPTION_PROMPT, enhance_hits
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.image_cache import ImageDescriptionCache
from app.retrieval.small_to_big import build_parent_index, expand_hits

logger = get_logger(__name__)

FINAL_SOURCE_PREVIEW_CHARS = 300

RETRIEVAL_STAGE_LABELS = (
    ("dense", "Dense 向量召回"),
    ("bm25", "BM25 关键词召回"),
    ("fused", "RRF 融合排序"),
    ("rerank", "重排"),
    ("small_to_big", "small-to-big 上下文扩展"),
)


def _log_retrieval_trace(
    question: str,
    retrieval_trace: dict[str, Any],
    *,
    sources: list[ContextSource],
    context_sources: int,
    context_chars: int,
    dropped_chunks: int,
    elapsed_ms: int,
    table_enhancement: dict[str, Any] | None = None,
    image_enhancement: dict[str, Any] | None = None,
) -> None:
    # 分段多行打印：每阶段一个中文标题 + 缩进 JSON，空行分隔，便于逐层查看检索效果。
    lines = [
        "===== 检索轨迹开始 =====",
        f"问题：{question}",
        f"检索耗时：{elapsed_ms} ms",
    ]
    step = 0
    for channel, label in RETRIEVAL_STAGE_LABELS:
        items = retrieval_trace.get(channel)
        if not items:
            continue
        step += 1
        header = f"── 第{step}步 {label}"
        if isinstance(items, list):
            header += f" · {len(items)} 条"
        header += " ──"
        lines.append("")
        lines.append(header)
        lines.append(json.dumps(items, ensure_ascii=False, indent=2))
    if table_enhancement is not None:
        step += 1
        lines.append("")
        lines.append(
            f"── 第{step}步 表格增强 · 命中 {table_enhancement.get('tables', 0)} 张 ──"
        )
        lines.append(json.dumps(table_enhancement, ensure_ascii=False, indent=2))
    if image_enhancement is not None:
        step += 1
        lines.append("")
        lines.append(
            f"── 第{step}步 图片增强 · 描述 {image_enhancement.get('images', 0)}/"
            f"{image_enhancement.get('candidates', 0)} 张"
            f" · 缓存命中 {image_enhancement.get('cache_hits', 0)}"
            f" · 耗时 {image_enhancement.get('latency_ms', 0)} ms ──"
        )
        lines.append(json.dumps(image_enhancement, ensure_ascii=False, indent=2))
    step += 1
    final_sources = [
        {
            "number": source.number,
            "file_name": source.file_name,
            "page_start": source.chunk.page_start,
            "page_end": source.chunk.page_end,
            "section": source.section,
            "matched_chunk_ids": list(source.matched_chunk_ids),
            "expanded": source.expanded,
            "content": source.chunk.content[:FINAL_SOURCE_PREVIEW_CHARS],
        }
        for source in sources
    ]
    lines.append("")
    lines.append(
        f"── 第{step}步 最终进入上下文的切片 · {context_sources} 个"
        f" · 共 {context_chars} 字 · 预算丢弃 {dropped_chunks} 个 ──"
    )
    lines.append(json.dumps(final_sources, ensure_ascii=False, indent=2))
    lines.append("")
    lines.append("===== 检索轨迹结束 =====")
    logger.info("\n".join(lines))

# Phase 6 起支持表格与图片增强；其余扩展开关在对应阶段接入前强制关闭。
SUPPORTED_FEATURES = {
    "enable_streaming",
    "enable_bm25",
    "enable_small_to_big",
    "enable_rerank",
    "enable_table_enhancement",
    "enable_image_enhancement",
}


@dataclass
class PreparedAnswer:
    question: str
    messages: list[dict[str, str]]
    sources: list[ContextSource]
    config_hash: str
    config_snapshot: dict[str, Any]
    features: dict[str, bool]
    requested_features: dict[str, bool] = field(default_factory=dict)
    retrieval_ms: int = 0
    rerank_ms: int = 0
    enhancement_ms: int = 0
    # 保留原始 Top-K 检索结果和上下文，供评测计算 Recall@K、MRR 与评审指标。
    hits: list[SearchHit] = field(default_factory=list)
    context_text: str = ""
    # dense / bm25 / fused 三路召回轨迹，评测时落库便于定位漏召回。
    retrieval_trace: dict[str, Any] = field(default_factory=dict)


class AnswerService:
    def __init__(
        self,
        settings: Settings,
        session: Session,
        embedder: EmbeddingProvider,
        chat: ChatProvider,
        index_store: FaissIndexStore,
        bm25_store: BM25IndexStore,
        reranker: Reranker | None = None,
        *,
        retrieval_k: int | None = None,
        vision: VisionProvider | None = None,
        image_cache: ImageDescriptionCache | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.chat = chat
        self.retriever = HybridRetriever(
            settings, embedder, index_store, bm25_store, reranker
        )
        self.index_store = index_store
        # 评测允许覆盖 Top-K；普通问答保持配置中的默认值。
        self.retrieval_k = retrieval_k
        self.vision = vision
        self.image_cache = image_cache or ImageDescriptionCache(
            settings.data_dir / "cache" / "image_descriptions.json"
        )

    def prepare(self, request: ChatRequest) -> PreparedAnswer:
        requested = normalize_features(request.options.model_dump())
        applied = {
            key: (value if key in SUPPORTED_FEATURES else False)
            for key, value in requested.items()
        }
        unavailable = [key for key, value in requested.items() if value and key not in SUPPORTED_FEATURES]
        if unavailable:
            logger.info("features requested but not available: %s", unavailable)

        documents = self.resolve_documents(request.document_ids)
        file_names = {document.document_id: document.file_name for document in documents}
        top_k = self.retrieval_k or request.options.retrieval_top_k

        started = time.perf_counter()
        outcome = self.retriever.search(
            self.session,
            request.question,
            documents,
            top_k=top_k,
            enable_bm25=applied["enable_bm25"],
            enable_rerank=applied["enable_rerank"],
        )
        # BM25 / 重排不可用时检索器会回退基础链路；实际生效值必须如实记录。
        if applied["enable_bm25"] and not outcome.bm25_used:
            applied["enable_bm25"] = False
        if applied["enable_rerank"] and not outcome.rerank_used:
            applied["enable_rerank"] = False
        hits = outcome.hits
        context_hits = [
            ContextHit(chunk=hit.chunk, matched_chunk_ids=(hit.chunk.chunk_id,))
            for hit in hits
        ]
        expansion_trace: dict[str, Any] | None = None
        if applied["enable_small_to_big"]:
            children = []
            for document in documents:
                children.extend(
                    repository.get_chunks(self.session, document.document_id)
                )
            index = build_parent_index(
                children,
                target_chars=self.settings.small_to_big.parent_target_chars,
                section_depth=self.settings.small_to_big.section_depth,
            )
            expansion = expand_hits(hits, index)
            context_hits = expansion.hits
            expansion_trace = {
                "parent_target_chars": self.settings.small_to_big.parent_target_chars,
                "section_depth": self.settings.small_to_big.section_depth,
                **expansion.trace,
            }
        retrieval_trace = dict(outcome.trace)
        if expansion_trace is not None:
            retrieval_trace["small_to_big"] = expansion_trace

        vision_missing = bool(
            requested.get("enable_image_enhancement") and self.vision is None
        )
        if vision_missing:
            applied["enable_image_enhancement"] = False
        enhancement = enhance_hits(
            context_hits,
            enable_table=applied["enable_table_enhancement"],
            enable_image=applied["enable_image_enhancement"],
            assets_root=self.settings.parsed_dir,
            vision=self.vision,
            cache=self.image_cache,
            prompt=IMAGE_DESCRIPTION_PROMPT,
            prompt_version=self.settings.enhancement.image_prompt_version,
            max_images=self.settings.enhancement.max_images_per_request,
            max_description_chars=self.settings.enhancement.image_description_chars,
        )
        context_hits = enhancement.hits
        # 有图片命中但全部失败时按回退处理，避免快照声称已启用视觉增强。
        if (
            applied["enable_image_enhancement"]
            and enhancement.image_candidates > 0
            and enhancement.image_count == 0
        ):
            applied["enable_image_enhancement"] = False
        context = build_context(
            context_hits,
            file_names,
            max_chars=self.settings.retrieval.max_context_chars,
        )
        retrieval_ms = int((time.perf_counter() - started) * 1000)
        if not context.sources:
            raise AppError(
                "未检索到可用的上下文", code="empty_context", status_code=409
            )

        config_hash = self.settings.query_config_hash(
            applied, retrieval_top_k=top_k
        )
        snapshot = self.settings.config_snapshot(
            applied, retrieval_top_k=top_k
        )
        snapshot["features_requested"] = requested
        snapshot["features_applied"] = applied
        snapshot["documents"] = [
            {"document_id": document.document_id, "file_name": document.file_name}
            for document in documents
        ]
        snapshot["context_sources"] = len(context.sources)
        runtime = {
            "bm25_used": outcome.bm25_used,
            "bm25_error": outcome.bm25_error,
            "channels": {
                channel: len(items)
                for channel, items in outcome.trace.items()
                if channel != "rerank"
            },
        }
        if requested.get("enable_rerank"):
            runtime["rerank"] = {
                "used": outcome.rerank_used,
                "model": getattr(self.retriever.reranker, "model_name", None),
                "candidates": outcome.rerank_candidates,
                "returned": len(hits),
                "latency_ms": outcome.rerank_ms,
                "error": outcome.rerank_error,
            }
        if expansion_trace is not None:
            runtime["small_to_big"] = {
                "used": True,
                "expanded": expansion_trace["expanded_sources"],
                "sources": len(context.sources),
                "parent_target_chars": expansion_trace["parent_target_chars"],
                "section_depth": expansion_trace["section_depth"],
            }
        if requested.get("enable_table_enhancement"):
            runtime["table_enhancement"] = {
                "used": enhancement.table_count > 0,
                "tables": enhancement.table_count,
            }
        if requested.get("enable_image_enhancement"):
            errors = list(enhancement.errors)
            if vision_missing:
                errors.append("未配置视觉模型")
            runtime["image_enhancement"] = {
                "used": enhancement.image_count > 0,
                "images": enhancement.image_count,
                "candidates": enhancement.image_candidates,
                "attempts": enhancement.image_attempts,
                "cache_hits": enhancement.cache_hits,
                "model": getattr(self.vision, "model_name", None),
                "latency_ms": enhancement.latency_ms,
                "errors": errors,
                # 逐张列出被描述的图片切片，排查"为什么描述了这些图"时无需复现。
                "details": enhancement.details,
            }
        snapshot["retrieval_runtime"] = runtime
        if self.retrieval_k:
            snapshot["retrieval_k"] = self.retrieval_k
        _log_retrieval_trace(
            request.question,
            retrieval_trace,
            sources=context.sources,
            context_sources=len(context.sources),
            context_chars=len(context.text),
            dropped_chunks=context.dropped_chunks,
            elapsed_ms=retrieval_ms,
            table_enhancement=runtime.get("table_enhancement"),
            image_enhancement=runtime.get("image_enhancement"),
        )
        return PreparedAnswer(
            question=request.question,
            messages=build_messages(request.question, context.text),
            sources=context.sources,
            config_hash=config_hash,
            config_snapshot=snapshot,
            features=applied,
            requested_features=requested,
            retrieval_ms=retrieval_ms,
            rerank_ms=outcome.rerank_ms,
            enhancement_ms=enhancement.latency_ms,
            hits=hits,
            context_text=context.text,
            retrieval_trace=retrieval_trace,
        )

    def complete(self, prepared: PreparedAnswer) -> str:
        started = time.perf_counter()
        answer = self.chat.complete(prepared.messages)
        logger.info(
            "answer generated model=%s chars=%s elapsed_ms=%s",
            getattr(self.chat, "model_name", "unknown"),
            len(answer),
            int((time.perf_counter() - started) * 1000),
        )
        return answer

    def stream(self, prepared: PreparedAnswer) -> Iterator[str]:
        return self.chat.stream(prepared.messages)

    def resolve_documents(self, document_ids: list[str]) -> list[DocumentRef]:
        current_signature = self.settings.index_signature()
        explicit = bool(document_ids)

        if explicit:
            documents = []
            missing = []
            for document_id in dict.fromkeys(document_ids):
                document = repository.get_document(self.session, document_id)
                if document is None:
                    missing.append(document_id)
                else:
                    documents.append(document)
            if missing:
                raise AppError(
                    "部分文档不存在",
                    code="document_not_found",
                    status_code=404,
                    details={"document_ids": missing},
                )
        else:
            documents = repository.list_indexed_documents(self.session)
            if not documents:
                raise AppError(
                    "没有已建立索引的文档，请先上传并完成解析",
                    code="no_indexed_documents",
                    status_code=409,
                )

        resolved: list[DocumentRef] = []
        invalid: list[dict[str, str]] = []
        for document in documents:
            problem = None
            if document.index_status != "indexed":
                problem = f"索引状态为 {document.index_status}"
            elif document.index_signature != current_signature:
                problem = "索引配置已过期"
            else:
                manifest = self.index_store.manifest(document.document_id)
                if manifest is None:
                    problem = "索引文件缺失"
                elif manifest.get("index_signature") != current_signature:
                    problem = "索引签名已过期"
            if problem:
                invalid.append(
                    {"document_id": document.document_id, "reason": problem}
                )
                continue
            resolved.append(
                DocumentRef(
                    document_id=document.document_id,
                    file_name=document.file_name,
                )
            )

        if invalid:
            if explicit:
                raise AppError(
                    "所选文档的索引不可用或已过期，请重新索引",
                    code="document_index_invalid",
                    status_code=409,
                    details={"documents": invalid},
                )
            logger.warning("skipping documents with invalid index: %s", invalid)
        if not resolved:
            raise AppError(
                "没有可用的文档索引，请重新索引后再提问",
                code="no_usable_index",
                status_code=409,
            )
        return resolved
