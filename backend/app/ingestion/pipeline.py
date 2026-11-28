from __future__ import annotations

import asyncio
from pathlib import Path

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db import repository
from app.domain.schemas import (
    DocumentStatus,
    IndexStatus,
    ParsedDocument,
    TaskStatus,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.sections import enrich_sections_from_markdown
from app.indexing.embedding_text import build_embedding_text
from app.services import Services

logger = get_logger(__name__)


def parsed_document_path(settings: Settings, document_id: str) -> Path:
    return settings.parsed_dir / document_id / "parsed.json"


def save_parsed_document(settings: Settings, parsed: ParsedDocument) -> Path:
    path = parsed_document_path(settings, parsed.document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
    tmp_path.replace(path)
    return path


def load_parsed_document(
    settings: Settings, document_id: str
) -> ParsedDocument | None:
    path = parsed_document_path(settings, document_id)
    if not path.is_file():
        return None
    try:
        return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AppError(
            "已保存的解析结果损坏，请重新解析",
            code="parsed_document_invalid",
            status_code=500,
        ) from exc


def _enrich_sections(settings: Settings, parsed: ParsedDocument) -> bool:
    if not parsed.markdown_path:
        return False
    path = Path(parsed.markdown_path)
    if not path.is_absolute():
        path = settings.data_dir / path
    return enrich_sections_from_markdown(parsed, path)


async def run_ingestion(
    services: Services,
    document_id: str,
    task_id: str,
    *,
    reparse: bool,
    parser_mode: str | None = None,
) -> None:
    settings = services.settings
    db = services.db
    try:
        with db.session_factory() as session:
            document = repository.get_document(session, document_id)
            task = repository.get_task(session, task_id)
            if document is None or task is None:
                logger.error(
                    "ingestion started for missing document/task id=%s task=%s",
                    document_id,
                    task_id,
                )
                return
            if task.status != TaskStatus.pending.value:
                logger.warning("task %s is not pending, skip", task_id)
                return
            target_mode = parser_mode or document.parser_mode
            repository.start_task(session, task, stage="preparing", message="准备处理文档")
            document.status = (
                DocumentStatus.parsing.value if reparse else DocumentStatus.chunking.value
            )
            document.index_status = IndexStatus.building.value
            document.error_message = None
            session.commit()

        parsed_path = parsed_document_path(settings, document_id)
        parsed: ParsedDocument | None = None
        reused = False
        if not reparse and parsed_path.is_file():
            # 解析结果可达数十 MB，读取与 JSON 反序列化不能在事件循环上执行。
            parsed = await asyncio.to_thread(
                load_parsed_document, settings, document_id
            )
            reused = True
            logger.info("reusing parsed document id=%s", document_id)
            _update_progress(
                db,
                document_id,
                task_id,
                status=DocumentStatus.chunking,
                stage="chunking",
                progress=45,
                message="复用已有解析结果",
            )
        else:
            parsed = await _parse_document(
                services,
                document_id,
                task_id,
                target_mode=target_mode,
            )
            target_mode = parsed.parser_mode

        if parsed is None:
            raise AppError(
                "解析结果为空", code="parsed_document_missing", status_code=500
            )

        enriched = await asyncio.to_thread(_enrich_sections, settings, parsed)
        if enriched or not reused:
            await asyncio.to_thread(save_parsed_document, settings, parsed)
        if not reused:
            _update_after_parse(db, document_id, task_id, parsed)

        chunks = await asyncio.to_thread(chunk_document, parsed, settings.chunker)
        if not chunks:
            raise AppError(
                "解析结果中没有可用于索引的文本",
                code="no_chunks",
                status_code=422,
            )
        _update_chunks(db, document_id, task_id, chunks)

        # BM25 是查询侧可选扩展，构建失败不能阻塞基础 Dense 闭环；
        # 查询时若缺少索引会从数据库切片懒构建。
        try:
            await asyncio.to_thread(
                services.bm25_store.build,
                document_id,
                [chunk.chunk_id for chunk in chunks],
                [chunk.content for chunk in chunks],
                chunker_version=settings.chunker.version,
            )
        except Exception:
            logger.exception("bm25 index build failed document=%s", document_id)
            # 构建失败时必须清掉旧索引，避免查询继续命中上一版正文。
            try:
                services.bm25_store.delete(document_id)
            except OSError:
                logger.exception("failed to remove stale bm25 index document=%s", document_id)

        document_title = Path(parsed.file_name).stem
        embedding_inputs = [
            build_embedding_text(chunk, document_title) for chunk in chunks
        ]
        vectors = await asyncio.to_thread(
            services.embedder.embed_documents, embedding_inputs
        )
        if len(vectors) != len(chunks):
            raise AppError(
                "向量数量与切片数量不一致",
                code="embedding_response_invalid",
                status_code=502,
            )
        manifest = await asyncio.to_thread(
            services.index_store.build,
            document_id,
            [chunk.chunk_id for chunk in chunks],
            vectors,
            index_signature=settings.index_signature(),
            embedding_model=services.embedder.model_name,
            chunker_version=settings.chunker.version,
        )

        with db.session_factory() as session:
            document = repository.get_document(session, document_id)
            task = repository.get_task(session, task_id)
            if document is None or task is None:
                return
            document.status = DocumentStatus.ready.value
            document.index_status = IndexStatus.indexed.value
            document.index_signature = settings.index_signature()
            document.embedding_model = services.embedder.model_name
            document.page_count = parsed.page_count
            document.chunk_count = len(chunks)
            document.parser_mode = target_mode
            document.error_message = None
            repository.advance_task(
                session,
                task,
                stage="completed",
                progress=100,
                message=f"索引完成，共 {manifest['count']} 个切片",
            )
            repository.finish_task(
                session, task, message=f"处理完成，共 {len(chunks)} 个切片"
            )
            session.commit()
        logger.info(
            "ingestion completed document=%s task=%s chunks=%s mode=%s",
            document_id,
            task_id,
            len(chunks),
            target_mode,
        )
    except Exception as exc:  # noqa: BLE001
        message = exc.message if isinstance(exc, AppError) else str(exc)
        message = message or exc.__class__.__name__
        logger.exception(
            "ingestion failed document=%s task=%s: %s", document_id, task_id, message
        )
        try:
            with db.session_factory() as session:
                document = repository.get_document(session, document_id)
                task = repository.get_task(session, task_id)
                if task is not None and task.status != TaskStatus.succeeded.value:
                    repository.fail_task(session, task, message)
                if document is not None:
                    document.status = DocumentStatus.failed.value
                    document.index_status = IndexStatus.failed.value
                    document.error_message = message[:4000]
                session.commit()
        except Exception:
            logger.exception("failed to record ingestion failure id=%s", document_id)


async def _parse_document(
    services: Services,
    document_id: str,
    task_id: str,
    *,
    target_mode: str,
) -> ParsedDocument:
    settings = services.settings
    db = services.db
    with db.session_factory() as session:
        document = repository.get_document(session, document_id)
        task = repository.get_task(session, task_id)
        if document is None or task is None:
            raise AppError(
                "文档或任务不存在", code="document_not_found", status_code=404
            )
        document.status = DocumentStatus.parsing.value
        repository.advance_task(
            session,
            task,
            stage="parsing",
            progress=10,
            message=f"正在使用 {target_mode} MinerU 解析 PDF",
        )
        session.commit()
        upload_path = settings.uploads_dir / document_id / "original.pdf"
        file_name = document.file_name
        if not upload_path.is_file():
            raise AppError(
                "上传的 PDF 文件不存在，请重新上传",
                code="file_missing",
                status_code=404,
            )

    parser = services.parser_factory.get(
        target_mode, document_id=document_id, file_name=file_name
    )
    try:
        return await parser.parse(upload_path)
    except Exception as exc:
        fallback_enabled = (
            target_mode == "online"
            and settings.app.parser.fallback_enabled
            and settings.local_mineru_available()
        )
        if not fallback_enabled:
            raise
        logger.warning(
            "online parse failed for %s, falling back to local: %s", document_id, exc
        )
        local_parser = services.parser_factory.get(
            "local", document_id=document_id, file_name=file_name
        )
        parsed = await local_parser.parse(upload_path)
        parsed.metadata["fallback_from"] = "online"
        parsed.metadata["fallback_reason"] = str(exc)[:500]
        return parsed


def _update_progress(
    db,
    document_id: str,
    task_id: str,
    *,
    status: DocumentStatus,
    stage: str,
    progress: int,
    message: str,
) -> None:
    with db.session_factory() as session:
        document = repository.get_document(session, document_id)
        task = repository.get_task(session, task_id)
        if document is None or task is None:
            return
        document.status = status.value
        repository.advance_task(
            session, task, stage=stage, progress=progress, message=message
        )
        session.commit()


def _update_after_parse(
    db, document_id: str, task_id: str, parsed: ParsedDocument
) -> None:
    with db.session_factory() as session:
        document = repository.get_document(session, document_id)
        task = repository.get_task(session, task_id)
        if document is None or task is None:
            return
        document.status = DocumentStatus.chunking.value
        document.page_count = parsed.page_count
        document.parser_mode = parsed.parser_mode
        document.index_status = IndexStatus.building.value
        repository.advance_task(
            session,
            task,
            stage="chunking",
            progress=55,
            message=f"解析完成，共 {parsed.page_count} 页，正在切片",
        )
        session.commit()


def _update_chunks(db, document_id: str, task_id: str, chunks) -> None:
    with db.session_factory() as session:
        document = repository.get_document(session, document_id)
        task = repository.get_task(session, task_id)
        if document is None or task is None:
            return
        repository.replace_chunks(session, document_id, chunks)
        document.chunk_count = len(chunks)
        document.status = DocumentStatus.indexing.value
        document.index_status = IndexStatus.building.value
        repository.advance_task(
            session,
            task,
            stage="indexing",
            progress=70,
            message=f"正在生成向量并建立索引（{len(chunks)} 个切片）",
        )
        session.commit()
