from __future__ import annotations

import json
import re
import time
from typing import Any

from fastapi import APIRouter, Response
from fastapi.responses import StreamingResponse

from app.api.deps import DbDep, ServicesDep, SettingsDep
from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.schemas import ChatRequest, ChatResponse, Citation
from app.generation.answer import AnswerService, PreparedAnswer
from app.generation.citations import build_citations

router = APIRouter(prefix="/chat", tags=["chat"])
logger = get_logger(__name__)


@router.post("")
def chat(
    request: ChatRequest,
    response: Response,
    db: DbDep,
    settings: SettingsDep,
    services: ServicesDep,
):
    answer_service = AnswerService(
        settings,
        db,
        services.embedder,
        services.chat,
        services.index_store,
        services.bm25_store,
        services.reranker,
        vision=services.vision,
        image_cache=services.image_cache,
    )
    prepared = answer_service.prepare(request)

    if not prepared.features.get("enable_streaming", False):
        started = time.perf_counter()
        answer = answer_service.complete(prepared)
        generation_ms = int((time.perf_counter() - started) * 1000)
        answer, citations = _finalize(answer, prepared)
        response.headers["X-Config-Hash"] = prepared.config_hash
        return ChatResponse(
            answer_markdown=answer,
            citations=citations,
            config_hash=prepared.config_hash,
            config_snapshot=prepared.config_snapshot,
            features=prepared.features,
            timings_ms={
                "retrieval": prepared.retrieval_ms,
                "rerank": prepared.rerank_ms,
                "generation": generation_ms,
                "total": prepared.retrieval_ms + generation_ms,
            },
        )

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Config-Hash": prepared.config_hash,
    }

    def event_stream():
        yield _sse(
            "meta",
            {
                "config_hash": prepared.config_hash,
                "config_snapshot": prepared.config_snapshot,
                "features": prepared.features,
                "retrieval_ms": prepared.retrieval_ms,
                "rerank_ms": prepared.rerank_ms,
            },
        )
        started = time.perf_counter()
        chunks: list[str] = []
        try:
            for delta in answer_service.stream(prepared):
                chunks.append(delta)
                yield _sse("token", {"text": delta})
        except AppError as exc:
            yield _sse("error", _error_payload(exc))
            return
        except Exception:
            logger.exception("streaming generation failed")
            yield _sse(
                "error",
                {
                    "error": {
                        "code": "generation_failed",
                        "message": "回答生成失败，请稍后重试",
                    }
                },
            )
            return

        answer = "".join(chunks).strip()
        if not answer:
            yield _sse(
                "error",
                {
                    "error": {
                        "code": "empty_generation",
                        "message": "模型返回了空回答，请重试",
                    }
                },
            )
            return
        generation_ms = int((time.perf_counter() - started) * 1000)
        answer, citations = _finalize(answer, prepared)
        yield _sse(
            "done",
            {
                "answer_markdown": answer,
                "citations": [citation.model_dump() for citation in citations],
                "config_hash": prepared.config_hash,
                "timings_ms": {
                    "retrieval": prepared.retrieval_ms,
                    "rerank": prepared.rerank_ms,
                    "generation": generation_ms,
                    "total": prepared.retrieval_ms + generation_ms,
                },
            },
        )

    return StreamingResponse(
        event_stream(), media_type="text/event-stream", headers=headers
    )


def _sse(event: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"


def _citations(answer: str, prepared: PreparedAnswer) -> list[Citation]:
    # 结构化表格/图片只在对应开关实际生效时返回，关闭时回退纯文本引用。
    return build_citations(
        answer,
        prepared.sources,
        enable_table_enhancement=bool(
            prepared.features.get("enable_table_enhancement")
        ),
        enable_image_enhancement=bool(
            prepared.features.get("enable_image_enhancement")
        ),
    )


_UNABLE_TO_ANSWER_RE = re.compile(
    r"^(?:很抱歉[，,]?)?(?:根据(?:所给|提供|检索到|参考|上述)的?(?:文档|资料)[，,]?)?"
    r"无法回答(?:该问题|这个问题)?[。．.!！]?$"
)
_MARKDOWN_NOISE_RE = re.compile(r"[\s*#`>_~]")


def _is_unable_to_answer(answer: str) -> bool:
    # 去掉空白与常见 Markdown 强调符后做全串匹配，避免误伤含“无法回答”字样的正常回答。
    return bool(
        _UNABLE_TO_ANSWER_RE.fullmatch(_MARKDOWN_NOISE_RE.sub("", answer))
    )


def _finalize(answer: str, prepared: PreparedAnswer) -> tuple[str, list[Citation]]:
    # 无法回答时只回“无法回答。”且不带引用，否则无编号引用会回退展示全部检索来源。
    if _is_unable_to_answer(answer):
        return "无法回答。", []
    return answer, _citations(answer, prepared)


def _error_payload(exc: AppError) -> dict[str, Any]:
    return {"error": {"code": exc.code, "message": exc.message}}
