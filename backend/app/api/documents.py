from __future__ import annotations

import mimetypes
import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.exc import IntegrityError

from app.api.deps import DbDep, ServicesDep, SettingsDep
from app.core.errors import AppError
from app.db import repository
from app.domain.schemas import (
    DocumentInfo,
    DocumentStatus,
    IndexStatus,
    ParserMode,
    ReindexRequest,
    TaskType,
)
from app.ingestion.pipeline import run_ingestion

router = APIRouter(prefix="/documents", tags=["documents"])

PDF_MAGIC = b"%PDF-"


def validate_pdf_name(filename: str | None) -> str:
    if not filename or Path(filename).suffix.lower() != ".pdf":
        raise AppError("目前仅支持 PDF 文件", code="unsupported_file_type", status_code=400)
    return Path(filename).name


def _document_response(
    db, document, settings
) -> DocumentInfo:
    task = repository.latest_task(db, document)
    return repository.document_info(
        document, task, current_index_signature=settings.index_signature()
    )


@router.get("", response_model=list[DocumentInfo])
def list_documents(
    db: DbDep, settings: SettingsDep
) -> list[DocumentInfo]:
    signature = settings.index_signature()
    result = []
    for document in repository.list_documents(db):
        task = repository.latest_task(db, document)
        result.append(
            repository.document_info(
                document, task, current_index_signature=signature
            )
        )
    return result


@router.get("/{document_id}", response_model=DocumentInfo)
def get_document(
    document_id: str, db: DbDep, settings: SettingsDep
) -> DocumentInfo:
    document = repository.get_document(db, document_id)
    if document is None:
        raise AppError("文档不存在", code="document_not_found", status_code=404)
    return _document_response(db, document, settings)


@router.get("/{document_id}/assets/{asset_path:path}")
def get_document_asset(
    document_id: str, asset_path: str, db: DbDep, settings: SettingsDep
) -> FileResponse:
    document = repository.get_document(db, document_id)
    if document is None:
        raise AppError("文档不存在", code="document_not_found", status_code=404)
    root = (settings.parsed_dir / document_id).resolve()
    candidate = (root / asset_path).resolve()
    # 解析产物目录之外的文件（包括 ../ 穿越）一律不对外暴露。
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise AppError("资源文件不存在", code="asset_not_found", status_code=404)
    media_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    return FileResponse(candidate, media_type=media_type)


@router.post("", response_model=DocumentInfo, status_code=201)
def upload_document(
    background_tasks: BackgroundTasks,
    db: DbDep,
    settings: SettingsDep,
    services: ServicesDep,
    file: UploadFile = File(...),
    parser_mode: ParserMode | None = Form(None),
) -> DocumentInfo:
    file_name = validate_pdf_name(file.filename)
    mode = parser_mode or settings.app.parser.mode
    document = repository.create_document(
        db,
        file_name=file_name,
        file_size=0,
        parser_mode=mode,
    )
    document_dir = settings.uploads_dir / document.document_id
    document_dir.mkdir(parents=True, exist_ok=True)
    target = document_dir / "original.pdf"
    max_bytes = settings.mineru_max_file_mb * 1024 * 1024

    try:
        size = 0
        with target.open("wb") as output:
            header = file.file.read(5)
            if header != PDF_MAGIC:
                raise AppError(
                    "文件内容不是有效的 PDF", code="invalid_pdf", status_code=400
                )
            output.write(header)
            size += len(header)
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise AppError(
                        f"PDF 超过大小限制（{settings.mineru_max_file_mb} MB）",
                        code="file_too_large",
                        status_code=413,
                    )
                output.write(chunk)

        document.file_size = size
        document.status = DocumentStatus.parsing.value
        task = repository.create_task(
            db,
            document=document,
            task_type=TaskType.parse.value,
            parser_mode=mode,
            message="已收到文件，等待解析",
        )
        db.commit()
    except AppError:
        db.rollback()
        _remove_document_dir(document_dir)
        raise
    except OSError as exc:
        db.rollback()
        _remove_document_dir(document_dir)
        raise AppError(f"文件保存失败：{exc}", code="upload_failed", status_code=500) from exc

    background_tasks.add_task(
        run_ingestion,
        services,
        document.document_id,
        task.task_id,
        reparse=True,
        parser_mode=mode,
    )
    return _document_response(db, document, settings)


@router.post("/{document_id}/reindex", response_model=DocumentInfo)
def reindex_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    db: DbDep,
    settings: SettingsDep,
    services: ServicesDep,
    body: ReindexRequest | None = None,
) -> DocumentInfo:
    document = repository.get_document(db, document_id)
    if document is None:
        raise AppError("文档不存在", code="document_not_found", status_code=404)
    if repository.has_active_task(db, document_id):
        raise AppError(
            "该文档已有任务正在执行，请稍后再试",
            code="task_in_progress",
            status_code=409,
        )

    payload = body or ReindexRequest()
    if (
        payload.parser_mode
        and not payload.reparse
        and payload.parser_mode != document.parser_mode
    ):
        raise AppError(
            "更改解析模式需要同时选择重新解析",
            code="parser_mode_requires_reparse",
            status_code=400,
        )
    mode = (payload.parser_mode or document.parser_mode) if payload.reparse else None

    document.status = (
        DocumentStatus.parsing.value if payload.reparse else DocumentStatus.chunking.value
    )
    document.index_status = IndexStatus.building.value
    document.error_message = None
    try:
        task = repository.create_task(
            db,
            document=document,
            task_type=TaskType.reindex.value,
            parser_mode=mode or document.parser_mode,
            message="重新解析并建立索引" if payload.reparse else "使用已有解析结果重建索引",
        )
        db.commit()
    except IntegrityError as exc:
        # 并发请求可能都通过了上面的空闲检查，唯一索引负责最终拦截。
        db.rollback()
        raise AppError(
            "该文档已有任务正在执行，请稍后再试",
            code="task_in_progress",
            status_code=409,
        ) from exc

    background_tasks.add_task(
        run_ingestion,
        services,
        document.document_id,
        task.task_id,
        reparse=payload.reparse,
        parser_mode=mode,
    )
    return _document_response(db, document, settings)


def _remove_document_dir(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
