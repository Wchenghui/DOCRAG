from __future__ import annotations

import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import APP_VERSION, normalize_features, stable_hash
from app.core.errors import AppError
from app.core.logging import get_logger
from app.db import repository
from app.db.models import EvaluationRun, EvaluationSampleResult
from app.domain.schemas import (
    ChatRequest,
    Citation,
    EvaluationRunRequest,
    EvaluationSample,
    EvaluationStatus,
    FeatureOptions,
    SearchHit,
)
from app.evaluation.datasets import dataset_hash, dataset_path, load_dataset
from app.evaluation.judge import AnswerJudge, JudgeResult
from app.evaluation.metrics import (
    citation_precision,
    mean_metric,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from app.generation.answer import AnswerService
from app.generation.citations import build_citations
from app.services import Services

logger = get_logger(__name__)

# Phase 6 起评测可开启表格/图片增强；其余扩展开关在对应阶段接入前强制关闭。
EVALUATION_SUPPORTED_FEATURES: set[str] = {
    "enable_bm25",
    "enable_small_to_big",
    "enable_rerank",
    "enable_table_enhancement",
    "enable_image_enhancement",
}
METRIC_KEYS = (
    "recall_at_k",
    "mrr",
    "citation_precision",
    "answer_relevance",
    "faithfulness",
)


class EvaluationRunner:
    def __init__(self, services: Services) -> None:
        self.services = services

    def create(self, session: Session, request: EvaluationRunRequest) -> EvaluationRun:
        settings = self.services.settings
        try:
            path = dataset_path(settings, request.dataset_name)
        except ValueError as exc:
            raise AppError(str(exc), code="invalid_dataset", status_code=400) from exc
        if not path.is_file():
            raise AppError(
                f"评测数据集不存在：{request.dataset_name}",
                code="evaluation_dataset_not_found",
                status_code=404,
            )
        try:
            samples = load_dataset(settings, request.dataset_name)
        except ValueError as exc:
            raise AppError(str(exc), code="invalid_dataset", status_code=400) from exc

        # 创建时统一校验文档索引，避免后台运行时整批样本逐条失败。
        answer_service = AnswerService(
            settings,
            session,
            self.services.embedder,
            self.services.chat,
            self.services.index_store,
            self.services.bm25_store,
            self.services.reranker,
            retrieval_k=request.retrieval_k,
            vision=self.services.vision,
            image_cache=self.services.image_cache,
        )
        document_ids = list(dict.fromkeys(sample.document_id for sample in samples))
        documents = answer_service.resolve_documents(document_ids)

        requested = normalize_features(request.options.model_dump())
        applied = {
            key: (value if key in EVALUATION_SUPPORTED_FEATURES else False)
            for key, value in requested.items()
        }
        # 评测必须使用非流式回答，才能记录完整回答与生成耗时。
        applied["enable_streaming"] = False
        if applied["enable_image_enhancement"] and self.services.vision is None:
            applied["enable_image_enhancement"] = False

        snapshot = settings.config_snapshot(
            applied, retrieval_top_k=request.retrieval_k
        )
        snapshot["features_requested"] = requested
        snapshot["features_applied"] = applied
        snapshot["retrieval_k"] = request.retrieval_k
        # 记录每份文档的解析方式和索引元数据，便于复现当时的语料状态。
        document_details = []
        for document in documents:
            record = repository.get_document(session, document.document_id)
            if record is None:
                continue
            document_details.append(
                {
                    "document_id": record.document_id,
                    "file_name": record.file_name,
                    "parser_mode": record.parser_mode,
                    "embedding_model": record.embedding_model,
                    "index_signature": record.index_signature,
                    "page_count": record.page_count,
                    "chunk_count": record.chunk_count,
                }
            )
        snapshot["documents"] = document_details
        snapshot["dataset"] = {
            "name": request.dataset_name,
            "hash": dataset_hash(samples),
        }
        judge_config = settings.app.models.judge
        snapshot["judge"] = {
            "provider": judge_config.provider,
            "model": getattr(self.services.judge, "model_name", judge_config.name),
            "temperature": judge_config.temperature,
        }
        # Judge 只参与评测，不进入普通问答哈希；评测哈希单独组合查询配置与 Judge。
        config_hash = stable_hash(
            {
                "query": settings.query_config_hash(
                    applied, retrieval_top_k=request.retrieval_k
                ),
                "judge": snapshot["judge"],
            }
        )

        run = repository.create_evaluation_run(
            session,
            name=(request.name or _default_name()).strip(),
            dataset_name=request.dataset_name,
            dataset_hash=dataset_hash(samples),
            dataset_snapshot=[
                sample.model_dump(mode="json") for sample in samples
            ],
            retrieval_k=request.retrieval_k,
            config_hash=config_hash,
            config_snapshot=snapshot,
            code_version=_code_version(settings.root_dir),
        )
        session.commit()
        return run

    def run(self, evaluation_id: str) -> None:
        with self.services.db.session_factory() as session:
            run = repository.get_evaluation_run(session, evaluation_id)
            if run is None:
                logger.error("evaluation not found id=%s", evaluation_id)
                return
            if run.status not in {
                EvaluationStatus.pending.value,
                EvaluationStatus.running.value,
            }:
                logger.warning(
                    "skip evaluation id=%s with status=%s", evaluation_id, run.status
                )
                return

            try:
                repository.start_evaluation_run(session, run)
                session.commit()
                samples = [
                    EvaluationSample.model_validate(item)
                    for item in (run.dataset_snapshot or [])
                ]
                if not samples:
                    raise AppError(
                        "评测数据集为空", code="empty_evaluation_dataset", status_code=400
                    )

                answer_service = AnswerService(
                    self.services.settings,
                    session,
                    self.services.embedder,
                    self.services.chat,
                    self.services.index_store,
                    self.services.bm25_store,
                    self.services.reranker,
                    retrieval_k=run.retrieval_k,
                    vision=self.services.vision,
                    image_cache=self.services.image_cache,
                )
                judge = AnswerJudge(self.services.judge)
                results: list[EvaluationSampleResult] = []
                for index, sample in enumerate(samples):
                    result, runtime = self._evaluate_sample(
                        session, run, sample, index, answer_service, judge
                    )
                    # 运行级快照记录首条样本的实际召回通道，供 compare 与页面展示。
                    if runtime and "retrieval_runtime" not in run.config_snapshot:
                        run.config_snapshot = {
                            **(run.config_snapshot or {}),
                            "retrieval_runtime": runtime,
                        }
                    repository.add_evaluation_result(session, result)
                    results.append(result)
                    repository.advance_evaluation_run(
                        session,
                        run,
                        completed_samples=index + 1,
                        progress=int((index + 1) / len(samples) * 100),
                    )
                    session.commit()
                    logger.info(
                        "evaluation sample done id=%s sample=%s status=%s",
                        evaluation_id,
                        sample.sample_id,
                        result.status,
                    )

                metrics = _aggregate(results, run.retrieval_k)
                repository.finish_evaluation_run(session, run, metrics=metrics)
                session.commit()
                logger.info(
                    "evaluation completed id=%s samples=%s failed=%s",
                    evaluation_id,
                    len(results),
                    metrics["failed_samples"],
                )
            except Exception as exc:  # noqa: BLE001 - 后台任务需要落库失败状态
                logger.exception("evaluation failed id=%s", evaluation_id)
                session.rollback()
                run = repository.get_evaluation_run(session, evaluation_id)
                if run is not None:
                    repository.fail_evaluation_run(
                        session, run, f"评测执行失败：{exc}"
                    )
                    session.commit()

    def _evaluate_sample(
        self,
        session: Session,
        run: EvaluationRun,
        sample: EvaluationSample,
        index: int,
        answer_service: AnswerService,
        judge: AnswerJudge,
    ) -> tuple[EvaluationSampleResult, dict | None]:
        started = time.perf_counter()
        result = EvaluationSampleResult(
            evaluation_id=run.evaluation_id,
            sample_id=sample.sample_id,
            order_index=index,
            document_id=sample.document_id,
            question=sample.question,
            question_type=sample.question_type,
            status=EvaluationStatus.running.value,
        )
        runtime: dict | None = None
        try:
            applied = dict((run.config_snapshot or {}).get("features_applied") or {})
            applied["enable_streaming"] = False
            request = ChatRequest(
                question=sample.question,
                document_ids=[sample.document_id],
                options=FeatureOptions(**applied),
            )
            prepared = answer_service.prepare(request)
            result.retrieval_ms = prepared.retrieval_ms
            result.rerank_ms = prepared.rerank_ms
            result.retrieval_trace = prepared.retrieval_trace
            runtime = prepared.config_snapshot.get("retrieval_runtime")

            generation_started = time.perf_counter()
            answer = answer_service.complete(prepared).strip()
            result.generation_ms = int(
                (time.perf_counter() - generation_started) * 1000
            )
            if not answer:
                raise AppError(
                    "模型返回了空回答", code="empty_generation", status_code=502
                )

            citations = build_citations(
                answer,
                prepared.sources,
                enable_table_enhancement=bool(
                    prepared.features.get("enable_table_enhancement")
                ),
                enable_image_enhancement=bool(
                    prepared.features.get("enable_image_enhancement")
                ),
            )
            result.answer_markdown = answer
            result.citations = [
                citation.model_dump(mode="json") for citation in citations
            ]
            result.hits = _hit_snapshot(prepared.hits)

            judge_started = time.perf_counter()
            judge_result = judge.score(
                question=sample.question,
                reference_answer=sample.answer,
                answer=answer,
                context=prepared.context_text,
            )
            result.judge_ms = int((time.perf_counter() - judge_started) * 1000)
            result.judge_reason = judge_result.reason or None
            result.judge_error = judge_result.error
            result.metrics = _sample_metrics(
                sample, prepared.hits, citations, judge_result, run.retrieval_k
            )
            result.status = EvaluationStatus.succeeded.value
        except AppError as exc:
            result.status = EvaluationStatus.failed.value
            result.error_message = exc.message
        except Exception as exc:  # noqa: BLE001 - 单条样本失败不终止整次评测
            logger.exception(
                "evaluation sample failed id=%s sample=%s",
                run.evaluation_id,
                sample.sample_id,
            )
            result.status = EvaluationStatus.failed.value
            result.error_message = f"样本执行失败：{exc}"

        result.total_ms = int((time.perf_counter() - started) * 1000)
        return result, runtime


def run_evaluation(services: Services, evaluation_id: str) -> None:
    EvaluationRunner(services).run(evaluation_id)


def _sample_metrics(
    sample: EvaluationSample,
    hits: list[SearchHit],
    citations: list[Citation],
    judge_result: JudgeResult,
    retrieval_k: int,
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    if sample.evidence:
        metrics["recall_at_k"] = recall_at_k(
            hits, sample.evidence, k=retrieval_k
        )
        metrics["mrr"] = reciprocal_rank(hits, sample.evidence)
        metrics["citation_precision"] = citation_precision(
            citations, sample.evidence
        )
    else:
        # 没有证据标注时三项检索/引用指标不参与均值，避免被 0 拉低。
        metrics["recall_at_k"] = None
        metrics["mrr"] = None
        metrics["citation_precision"] = None
    metrics["answer_relevance"] = judge_result.answer_relevance
    metrics["faithfulness"] = judge_result.faithfulness
    return metrics


def _hit_snapshot(hits: list[SearchHit]) -> list[dict]:
    return [
        {
            "chunk_id": hit.chunk.chunk_id,
            "document_id": hit.chunk.document_id,
            "page_start": hit.chunk.page_start,
            "page_end": hit.chunk.page_end,
            "section": "/".join(hit.chunk.section_path),
            "score": round(hit.score, 6),
            "retrieval": hit.retrieval,
            "retrieval_scores": {
                key: round(value, 6) for key, value in hit.retrieval_scores.items()
            },
            "retrieval_ranks": dict(hit.retrieval_ranks),
            "content": hit.chunk.content[:400],
        }
        for hit in hits
    ]


def _aggregate(
    results: list[EvaluationSampleResult], retrieval_k: int
) -> dict:
    succeeded = [
        result
        for result in results
        if result.status == EvaluationStatus.succeeded.value
    ]
    metrics: dict = {
        "sample_count": len(results),
        "succeeded_samples": len(succeeded),
        "failed_samples": len(results) - len(succeeded),
        "retrieval_k": retrieval_k,
        "metric_sample_counts": {},
    }
    for key in METRIC_KEYS:
        values = [
            (result.metrics or {}).get(key) for result in succeeded
        ]
        metrics[key] = _round(mean_metric(values))
        metrics["metric_sample_counts"][key] = sum(
            value is not None for value in values
        )
    metrics["latency_ms"] = {
        "p50": _round(percentile([r.total_ms for r in succeeded], 0.5)),
        "p95": _round(percentile([r.total_ms for r in succeeded], 0.95)),
        "retrieval_p50": _round(
            percentile([r.retrieval_ms for r in succeeded], 0.5)
        ),
        "retrieval_p95": _round(
            percentile([r.retrieval_ms for r in succeeded], 0.95)
        ),
        "rerank_p50": _round(
            percentile([r.rerank_ms for r in succeeded], 0.5)
        ),
        "rerank_p95": _round(
            percentile([r.rerank_ms for r in succeeded], 0.95)
        ),
        "generation_p50": _round(
            percentile([r.generation_ms for r in succeeded], 0.5)
        ),
        "generation_p95": _round(
            percentile([r.generation_ms for r in succeeded], 0.95)
        ),
        "judge_p50": _round(percentile([r.judge_ms for r in succeeded], 0.5)),
        "judge_p95": _round(percentile([r.judge_ms for r in succeeded], 0.95)),
    }
    metrics["by_question_type"] = _aggregate_by_question_type(succeeded)
    return metrics


def _aggregate_by_question_type(
    results: list[EvaluationSampleResult],
) -> dict[str, dict]:
    """按问题类型拆分指标，便于 macro / detail 分别评估扩展效果。"""
    grouped: dict[str, list[EvaluationSampleResult]] = {}
    for result in results:
        grouped.setdefault(result.question_type or "unknown", []).append(result)

    breakdown: dict[str, dict] = {}
    for question_type, subset in sorted(grouped.items()):
        entry: dict[str, float | int | None] = {
            "sample_count": len(subset),
        }
        for key in METRIC_KEYS:
            entry[key] = _round(
                mean_metric([(result.metrics or {}).get(key) for result in subset])
            )
        breakdown[question_type] = entry
    return breakdown


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _default_name() -> str:
    return f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"


def _code_version(root_dir: Path) -> str:
    # 评测记录需要代码版本；git 不可用时退回应用版本号。
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return APP_VERSION
    version = completed.stdout.strip()
    return version or APP_VERSION
