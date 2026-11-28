from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.models import (
    ChunkRecord,
    Document,
    EvaluationRun,
    EvaluationSampleResult,
    Task,
    utcnow,
)
from app.domain.schemas import (
    Chunk,
    Citation,
    DocumentInfo,
    DocumentStatus,
    EvaluationDetail,
    EvaluationResultInfo,
    EvaluationRunInfo,
    EvaluationStatus,
    IndexStatus,
    TaskInfo,
    TaskStatus,
)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def create_document(
    session: Session,
    *,
    file_name: str,
    file_size: int,
    parser_mode: str,
    document_id: str | None = None,
) -> Document:
    document = Document(
        document_id=document_id or new_id("doc"),
        file_name=file_name,
        file_size=file_size,
        parser_mode=parser_mode,
        status=DocumentStatus.uploaded.value,
        index_status=IndexStatus.not_indexed.value,
    )
    session.add(document)
    session.flush()
    return document


def get_document(session: Session, document_id: str) -> Document | None:
    return session.get(Document, document_id)


def list_documents(session: Session) -> list[Document]:
    return list(session.scalars(select(Document).order_by(Document.created_at.desc())))


def list_indexed_documents(session: Session) -> list[Document]:
    return list(
        session.scalars(
            select(Document)
            .where(Document.index_status == IndexStatus.indexed.value)
            .order_by(Document.created_at.desc())
        )
    )


def create_task(
    session: Session,
    *,
    document: Document,
    task_type: str,
    parser_mode: str | None = None,
    message: str | None = None,
    task_id: str | None = None,
) -> Task:
    task = Task(
        task_id=task_id or new_id("task"),
        document_id=document.document_id,
        task_type=task_type,
        status=TaskStatus.pending.value,
        stage="queued",
        progress=0,
        message=message or "任务已排队",
        parser_mode=parser_mode,
    )
    session.add(task)
    document.latest_task_id = task.task_id
    session.flush()
    return task


def get_task(session: Session, task_id: str) -> Task | None:
    return session.get(Task, task_id)


def latest_task(session: Session, document: Document) -> Task | None:
    if document.latest_task_id:
        task = session.get(Task, document.latest_task_id)
        if task is not None:
            return task
    return session.scalars(
        select(Task)
        .where(Task.document_id == document.document_id)
        .order_by(Task.created_at.desc())
        .limit(1)
    ).first()


def has_active_task(session: Session, document_id: str) -> bool:
    active = session.scalars(
        select(Task.task_id)
        .where(Task.document_id == document_id)
        .where(Task.status.in_([TaskStatus.pending.value, TaskStatus.running.value]))
        .limit(1)
    ).first()
    return active is not None


def start_task(session: Session, task: Task, *, stage: str, message: str | None = None) -> None:
    task.status = TaskStatus.running.value
    task.stage = stage
    task.progress = 1
    task.started_at = utcnow()
    task.message = message or "任务开始执行"
    task.error_message = None
    session.flush()


def advance_task(
    session: Session,
    task: Task,
    *,
    stage: str,
    progress: int,
    message: str | None = None,
) -> None:
    task.stage = stage
    task.progress = max(0, min(100, progress))
    task.message = message
    session.flush()


def finish_task(session: Session, task: Task, message: str = "任务完成") -> None:
    task.status = TaskStatus.succeeded.value
    task.stage = "completed"
    task.progress = 100
    task.message = message
    task.error_message = None
    task.finished_at = utcnow()
    session.flush()


def fail_task(session: Session, task: Task, error_message: str) -> None:
    task.status = TaskStatus.failed.value
    task.stage = "failed"
    task.message = "任务失败"
    task.error_message = error_message[:4000]
    task.finished_at = utcnow()
    session.flush()


def replace_chunks(session: Session, document_id: str, chunks: Sequence[Chunk]) -> None:
    session.execute(delete(ChunkRecord).where(ChunkRecord.document_id == document_id))
    session.add_all(
        [
            ChunkRecord(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                content=chunk.content,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_path=chunk.section_path,
                parent_id=chunk.parent_id,
                content_type=chunk.content_type,
                order_index=chunk.order_index,
                chunk_metadata=chunk.metadata,
            )
            for chunk in chunks
        ]
    )
    session.flush()


def get_chunks(session: Session, document_id: str) -> list[Chunk]:
    records = session.scalars(
        select(ChunkRecord)
        .where(ChunkRecord.document_id == document_id)
        .order_by(ChunkRecord.order_index)
    ).all()
    return [chunk_from_record(record) for record in records]


def get_chunks_by_ids(session: Session, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
    if not chunk_ids:
        return {}
    records = session.scalars(
        select(ChunkRecord).where(ChunkRecord.chunk_id.in_(list(chunk_ids)))
    ).all()
    return {record.chunk_id: chunk_from_record(record) for record in records}


def chunk_from_record(record: ChunkRecord) -> Chunk:
    return Chunk(
        chunk_id=record.chunk_id,
        document_id=record.document_id,
        content=record.content,
        page_start=record.page_start,
        page_end=record.page_end,
        section_path=list(record.section_path or []),
        parent_id=record.parent_id,
        content_type=record.content_type,
        order_index=record.order_index,
        metadata=dict(record.chunk_metadata or {}),
    )


def task_info(task: Task | None) -> TaskInfo | None:
    if task is None:
        return None
    return TaskInfo(
        task_id=task.task_id,
        document_id=task.document_id,
        task_type=task.task_type,
        status=task.status,
        stage=task.stage,
        progress=task.progress,
        message=task.message,
        error_message=task.error_message,
        parser_mode=task.parser_mode,
        created_at=_as_utc(task.created_at),
        started_at=_as_utc(task.started_at),
        finished_at=_as_utc(task.finished_at),
    )


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def document_info(
    document: Document, task: Task | None, *, current_index_signature: str | None = None
) -> DocumentInfo:
    index_status = document.index_status
    if (
        index_status == IndexStatus.indexed.value
        and current_index_signature
        and document.index_signature
        and document.index_signature != current_index_signature
    ):
        index_status = IndexStatus.stale.value
    return DocumentInfo(
        document_id=document.document_id,
        file_name=document.file_name,
        file_size=document.file_size,
        parser_mode=document.parser_mode,
        status=document.status,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        index_status=index_status,
        index_signature=document.index_signature,
        embedding_model=document.embedding_model,
        error_message=document.error_message,
        created_at=_as_utc(document.created_at),
        updated_at=_as_utc(document.updated_at),
        latest_task=task_info(task),
    )


def interrupt_unfinished_tasks(session: Session) -> int:
    active_tasks = session.scalars(
        select(Task).where(
            Task.status.in_([TaskStatus.pending.value, TaskStatus.running.value])
        )
    ).all()
    if not active_tasks:
        return 0
    now = utcnow()
    for task in active_tasks:
        task.status = TaskStatus.failed.value
        task.stage = "interrupted"
        task.message = "任务中断"
        task.error_message = "服务重启导致任务中断，请重新提交"
        task.finished_at = now
        document = session.get(Document, task.document_id)
        if document is not None:
            document.status = DocumentStatus.failed.value
            if document.index_status == IndexStatus.building.value:
                document.index_status = IndexStatus.failed.value
            document.error_message = "服务重启导致任务中断，请重新提交"
    session.commit()
    return len(active_tasks)


def create_evaluation_run(
    session: Session,
    *,
    name: str,
    dataset_name: str,
    dataset_hash: str,
    dataset_snapshot: list[dict],
    retrieval_k: int,
    config_hash: str,
    config_snapshot: dict,
    code_version: str | None,
) -> EvaluationRun:
    run = EvaluationRun(
        evaluation_id=new_id("eval"),
        name=name,
        dataset_name=dataset_name,
        dataset_hash=dataset_hash,
        dataset_snapshot=dataset_snapshot,
        status=EvaluationStatus.pending.value,
        progress=0,
        sample_count=len(dataset_snapshot),
        completed_samples=0,
        retrieval_k=retrieval_k,
        config_hash=config_hash,
        config_snapshot=config_snapshot,
        code_version=code_version,
        metrics={},
    )
    session.add(run)
    session.flush()
    return run


def get_evaluation_run(session: Session, evaluation_id: str) -> EvaluationRun | None:
    return session.get(EvaluationRun, evaluation_id)


def list_evaluation_runs(session: Session, *, limit: int = 20) -> list[EvaluationRun]:
    return list(
        session.scalars(
            select(EvaluationRun)
            .order_by(EvaluationRun.created_at.desc())
            .limit(limit)
        )
    )


def find_evaluation_run(session: Session, reference: str) -> EvaluationRun | None:
    """先按 ID 查找，再按名称取最近一次运行，便于 compare 接口用版本名。"""
    run = session.get(EvaluationRun, reference)
    if run is not None:
        return run
    return session.scalars(
        select(EvaluationRun)
        .where(EvaluationRun.name == reference)
        .order_by(EvaluationRun.created_at.desc())
        .limit(1)
    ).first()


def start_evaluation_run(session: Session, run: EvaluationRun) -> None:
    run.status = EvaluationStatus.running.value
    run.progress = 1
    run.started_at = utcnow()
    run.error_message = None
    session.flush()


def advance_evaluation_run(
    session: Session, run: EvaluationRun, *, completed_samples: int, progress: int
) -> None:
    run.completed_samples = completed_samples
    run.progress = max(0, min(100, progress))
    session.flush()


def add_evaluation_result(session: Session, result: EvaluationSampleResult) -> None:
    session.add(result)
    session.flush()


def list_evaluation_results(
    session: Session, evaluation_id: str
) -> list[EvaluationSampleResult]:
    return list(
        session.scalars(
            select(EvaluationSampleResult)
            .where(EvaluationSampleResult.evaluation_id == evaluation_id)
            .order_by(EvaluationSampleResult.order_index)
        )
    )


def finish_evaluation_run(
    session: Session, run: EvaluationRun, *, metrics: dict
) -> None:
    run.status = EvaluationStatus.succeeded.value
    run.progress = 100
    run.completed_samples = run.sample_count
    run.metrics = metrics
    run.error_message = None
    run.finished_at = utcnow()
    session.flush()


def fail_evaluation_run(session: Session, run: EvaluationRun, error_message: str) -> None:
    run.status = EvaluationStatus.failed.value
    run.error_message = error_message[:4000]
    run.finished_at = utcnow()
    session.flush()


def interrupt_unfinished_evaluations(session: Session) -> int:
    runs = session.scalars(
        select(EvaluationRun).where(
            EvaluationRun.status.in_(
                [EvaluationStatus.pending.value, EvaluationStatus.running.value]
            )
        )
    ).all()
    if not runs:
        return 0
    now = utcnow()
    for run in runs:
        run.status = EvaluationStatus.failed.value
        run.error_message = "服务重启导致评测中断，请重新提交"
        run.finished_at = now
    session.commit()
    return len(runs)


def evaluation_info(run: EvaluationRun) -> EvaluationRunInfo:
    return EvaluationRunInfo(
        evaluation_id=run.evaluation_id,
        name=run.name,
        dataset_name=run.dataset_name,
        dataset_hash=run.dataset_hash,
        status=run.status,
        progress=run.progress,
        sample_count=run.sample_count,
        completed_samples=run.completed_samples,
        retrieval_k=run.retrieval_k,
        config_hash=run.config_hash,
        config_snapshot=dict(run.config_snapshot or {}),
        code_version=run.code_version,
        metrics=dict(run.metrics or {}),
        error_message=run.error_message,
        created_at=_as_utc(run.created_at),
        started_at=_as_utc(run.started_at),
        finished_at=_as_utc(run.finished_at),
    )


def evaluation_result_info(
    result: EvaluationSampleResult,
) -> EvaluationResultInfo:
    citations = []
    for item in result.citations or []:
        try:
            citations.append(Citation.model_validate(item))
        except ValueError:
            continue
    return EvaluationResultInfo(
        sample_id=result.sample_id,
        document_id=result.document_id,
        question=result.question,
        question_type=result.question_type,
        status=result.status,
        answer_markdown=result.answer_markdown or "",
        citations=citations,
        hits=list(result.hits or []),
        retrieval_trace=dict(result.retrieval_trace or {}),
        metrics=dict(result.metrics or {}),
        judge_reason=result.judge_reason,
        judge_error=result.judge_error,
        error_message=result.error_message,
        timings_ms={
            "retrieval": result.retrieval_ms,
            "rerank": result.rerank_ms,
            "generation": result.generation_ms,
            "judge": result.judge_ms,
            "total": result.total_ms,
        },
    )


def evaluation_detail(
    run: EvaluationRun, results: list[EvaluationSampleResult]
) -> EvaluationDetail:
    info = evaluation_info(run)
    return EvaluationDetail(
        **info.model_dump(),
        results=[evaluation_result_info(result) for result in results],
    )
