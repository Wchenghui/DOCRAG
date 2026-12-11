from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, Query, UploadFile

from app.api.deps import DbDep, ServicesDep, SettingsDep
from app.core.errors import AppError
from app.db import repository
from app.domain.schemas import (
    EvaluationCompareResponse,
    EvaluationDatasetDetail,
    EvaluationDatasetInfo,
    EvaluationDatasetRequest,
    EvaluationDetail,
    EvaluationRunInfo,
    EvaluationRunRequest,
)
from app.evaluation.datasets import (
    DatasetSummary,
    dataset_hash,
    dataset_path,
    list_datasets,
    load_dataset,
    parse_dataset_text,
    save_dataset,
)
from app.evaluation.runner import EvaluationRunner, run_evaluation

router = APIRouter(prefix="/evaluations", tags=["evaluations"])

MAX_DATASET_IMPORT_BYTES = 5 * 1024 * 1024


def _dataset_summary(summary: DatasetSummary) -> EvaluationDatasetInfo:
    return EvaluationDatasetInfo(
        name=summary.name,
        sample_count=summary.sample_count,
        dataset_hash=summary.dataset_hash,
        updated_at=summary.updated_at,
    )


def _invalid_dataset(exc: ValueError) -> AppError:
    return AppError(str(exc), code="invalid_dataset", status_code=400)


@router.get("/datasets", response_model=list[EvaluationDatasetInfo])
def list_evaluation_datasets(settings: SettingsDep) -> list[EvaluationDatasetInfo]:
    return [_dataset_summary(summary) for summary in list_datasets(settings)]


@router.post("/datasets", response_model=EvaluationDatasetInfo, status_code=201)
def create_evaluation_dataset(
    body: EvaluationDatasetRequest, settings: SettingsDep
) -> EvaluationDatasetInfo:
    try:
        summary = save_dataset(
            settings, body.name, body.samples, append=body.append
        )
    except ValueError as exc:
        raise _invalid_dataset(exc) from exc
    return _dataset_summary(summary)


@router.post("/datasets/import", response_model=EvaluationDatasetInfo, status_code=201)
async def import_evaluation_dataset(
    settings: SettingsDep,
    db: DbDep,
    file: UploadFile = File(...),
    name: str = Form(...),
    append: bool = Form(True),
) -> EvaluationDatasetInfo:
    raw = await file.read(MAX_DATASET_IMPORT_BYTES + 1)
    if len(raw) > MAX_DATASET_IMPORT_BYTES:
        raise AppError(
            "评测数据集文件超过 5 MB 限制",
            code="dataset_too_large",
            status_code=413,
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AppError(
            "评测数据集必须是 UTF-8 编码的 JSONL",
            code="invalid_dataset",
            status_code=400,
        ) from exc
    try:
        samples = parse_dataset_text(text)
    except ValueError as exc:
        raise _invalid_dataset(exc) from exc

    # document_id 是上传时生成的随机 ID，换环境后必然失效；导入时就拦住，
    # 避免等到提交评测才报“部分文档不存在”。
    missing = [
        document_id
        for document_id in dict.fromkeys(sample.document_id for sample in samples)
        if repository.get_document(db, document_id) is None
    ]
    if missing:
        raise AppError(
            f"导入样本引用的文档不存在：{'、'.join(missing)}",
            code="invalid_dataset",
            status_code=400,
            details={"document_ids": missing},
        )

    try:
        summary = save_dataset(settings, name, samples, append=append)
    except ValueError as exc:
        raise _invalid_dataset(exc) from exc
    return _dataset_summary(summary)


@router.get(
    "/datasets/{name}", response_model=EvaluationDatasetDetail
)
def get_evaluation_dataset(
    name: str, settings: SettingsDep
) -> EvaluationDatasetDetail:
    try:
        path = dataset_path(settings, name)
    except ValueError as exc:
        raise _invalid_dataset(exc) from exc
    if not path.is_file():
        raise AppError(
            f"评测数据集不存在：{name}",
            code="evaluation_dataset_not_found",
            status_code=404,
        )
    try:
        samples = load_dataset(settings, name)
    except ValueError as exc:
        raise _invalid_dataset(exc) from exc
    return EvaluationDatasetDetail(
        name=name, dataset_hash=dataset_hash(samples), samples=samples
    )


@router.post("/run", response_model=EvaluationRunInfo, status_code=202)
def create_evaluation_run(
    body: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    db: DbDep,
    services: ServicesDep,
) -> EvaluationRunInfo:
    runner = EvaluationRunner(services)
    run = runner.create(db, body)
    background_tasks.add_task(run_evaluation, services, run.evaluation_id)
    return repository.evaluation_info(run)


@router.get("/compare", response_model=EvaluationCompareResponse)
def compare_evaluations(
    base: str, candidate: str, db: DbDep
) -> EvaluationCompareResponse:
    base_run = repository.find_evaluation_run(db, base)
    if base_run is None:
        raise AppError(
            f"基线评测不存在：{base}", code="evaluation_not_found", status_code=404
        )
    candidate_run = repository.find_evaluation_run(db, candidate)
    if candidate_run is None:
        raise AppError(
            f"对比评测不存在：{candidate}",
            code="evaluation_not_found",
            status_code=404,
        )

    base_metrics = base_run.metrics or {}
    candidate_metrics = candidate_run.metrics or {}
    metric_keys = [
        "recall_at_k",
        "mrr",
        "citation_precision",
        "answer_relevance",
        "faithfulness",
    ]
    metrics = {
        key: _delta(base_metrics.get(key), candidate_metrics.get(key))
        for key in metric_keys
    }
    base_latency = base_metrics.get("latency_ms") or {}
    candidate_latency = candidate_metrics.get("latency_ms") or {}
    latency_keys = [
        "p50",
        "p95",
        "retrieval_p50",
        "retrieval_p95",
        "rerank_p50",
        "rerank_p95",
        "generation_p50",
        "generation_p95",
        "judge_p50",
        "judge_p95",
    ]
    latency = {
        key: _delta(base_latency.get(key), candidate_latency.get(key))
        for key in latency_keys
    }
    return EvaluationCompareResponse(
        comparable=base_run.dataset_hash == candidate_run.dataset_hash,
        base=repository.evaluation_info(base_run),
        candidate=repository.evaluation_info(candidate_run),
        metrics=metrics,
        latency_ms=latency,
    )


@router.get("", response_model=list[EvaluationRunInfo])
def list_evaluation_runs(
    db: DbDep, limit: int = Query(default=20, ge=1, le=100)
) -> list[EvaluationRunInfo]:
    return [
        repository.evaluation_info(run)
        for run in repository.list_evaluation_runs(db, limit=limit)
    ]


@router.get("/{evaluation_id}", response_model=EvaluationDetail)
def get_evaluation(evaluation_id: str, db: DbDep) -> EvaluationDetail:
    run = repository.get_evaluation_run(db, evaluation_id)
    if run is None:
        raise AppError(
            "评测不存在", code="evaluation_not_found", status_code=404
        )
    results = repository.list_evaluation_results(db, evaluation_id)
    return repository.evaluation_detail(run, results)


def _delta(base: Any, candidate: Any) -> dict[str, Any]:
    numeric = (
        isinstance(base, (int, float))
        and not isinstance(base, bool)
        and isinstance(candidate, (int, float))
        and not isinstance(candidate, bool)
    )
    return {
        "base": base,
        "candidate": candidate,
        "delta": round(candidate - base, 6) if numeric else None,
    }
