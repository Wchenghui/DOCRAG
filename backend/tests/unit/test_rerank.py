from __future__ import annotations

import httpx
import pytest

from app.core.errors import AppError
from app.domain.schemas import Chunk, SearchHit
from app.models.rerank import build_reranker
from app.models.rerank.openai import OpenAIReranker
from app.retrieval.reranker import rerank_hits
from tests.support import FakeReranker


def _hit(chunk_id: str, content: str, *, score: float, source: str = "dense") -> SearchHit:
    return SearchHit(
        chunk=Chunk(
            chunk_id=chunk_id,
            document_id="doc",
            content=content,
            page_start=1,
            page_end=1,
            section_path=["第一章"],
            order_index=int(chunk_id[-1]),
        ),
        score=score,
        retrieval=source,
        retrieval_ranks={source: int(chunk_id[-1]) + 1},
        retrieval_scores={source: score},
    )


def _hits() -> list[SearchHit]:
    return [
        _hit("doc__c0", "公司简介", score=0.9),
        _hit("doc__c1", "营业收入578亿元", score=0.8),
        _hit("doc__c2", "主要风险", score=0.7),
    ]


def test_rerank_reorders_and_records_trace() -> None:
    outcome = rerank_hits(
        _hits(),
        "营业收入",
        FakeReranker(order=[1, 0, 2]),
        top_k=2,
        max_doc_chars=100,
    )

    assert outcome.used is True
    assert outcome.error is None
    assert outcome.candidates == 3
    assert [hit.chunk.chunk_id for hit in outcome.hits] == ["doc__c1", "doc__c0"]
    assert outcome.hits[0].retrieval == "rerank"
    assert outcome.hits[0].retrieval_ranks["rerank"] == 1
    assert outcome.hits[0].retrieval_scores["rerank"] == 1.0
    assert outcome.hits[0].retrieval_scores["dense"] == 0.8
    assert [entry["before_rank"] for entry in outcome.trace] == [2, 1]
    assert [entry["after_rank"] for entry in outcome.trace] == [1, 2]
    assert outcome.trace[0]["chunk_id"] == "doc__c1"


def test_rerank_failure_falls_back_to_recall_order() -> None:
    outcome = rerank_hits(
        _hits(),
        "营业收入",
        FakeReranker(fail=True),
        top_k=2,
        max_doc_chars=100,
    )

    assert outcome.used is False
    assert "模拟重排失败" in (outcome.error or "")
    assert [hit.chunk.chunk_id for hit in outcome.hits] == ["doc__c0", "doc__c1"]
    assert all(hit.retrieval == "dense" for hit in outcome.hits)
    assert outcome.trace == []


def test_rerank_fills_missing_results_from_recall_order() -> None:
    outcome = rerank_hits(
        _hits(),
        "风险",
        FakeReranker(order=[2]),
        top_k=3,
        max_doc_chars=100,
    )

    assert outcome.used is True
    assert [hit.chunk.chunk_id for hit in outcome.hits] == [
        "doc__c2",
        "doc__c0",
        "doc__c1",
    ]
    assert outcome.trace[0]["rerank_score"] == 1.0
    assert outcome.trace[1]["rerank_score"] is None
    assert outcome.trace[1]["before_rank"] == 1


def test_rerank_truncates_documents_before_calling_model() -> None:
    reranker = FakeReranker()
    rerank_hits(
        [_hit("doc__c0", "x" * 50, score=0.5)],
        "问题",
        reranker,
        top_k=1,
        max_doc_chars=10,
    )

    assert reranker.calls[0]["documents"] == ["x" * 10]


def test_rerank_without_reranker_falls_back() -> None:
    outcome = rerank_hits(
        _hits(), "问题", None, top_k=1, max_doc_chars=100
    )

    assert outcome.used is False
    assert outcome.error == "reranker_unavailable"
    assert [hit.chunk.chunk_id for hit in outcome.hits] == ["doc__c0"]


def test_rerank_empty_candidates_returns_empty() -> None:
    outcome = rerank_hits([], "问题", FakeReranker(), top_k=3, max_doc_chars=100)

    assert outcome.hits == []
    assert outcome.used is False
    assert outcome.error == "empty_candidates"


def test_build_reranker_rejects_unknown_provider(test_settings) -> None:
    test_settings.app.models.reranker.provider = "local"

    with pytest.raises(AppError) as exc_info:
        build_reranker(test_settings)
    assert exc_info.value.code == "unsupported_reranker_provider"


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "http://fake")
            raise httpx.HTTPStatusError(
                "error", request=request, response=httpx.Response(self.status_code)
            )

    def json(self) -> dict:
        return self._payload


class _FakeHttpClient:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response
        self.calls: list[dict] = []

    def post(self, url: str, *, json: dict | None = None) -> _FakeResponse:
        self.calls.append({"url": url, "json": json})
        return self.response


def _install_httpx(
    monkeypatch, payload: dict, *, status_code: int = 200
) -> _FakeHttpClient:
    fake = _FakeHttpClient(_FakeResponse(payload, status_code))
    monkeypatch.setattr("app.models.rerank.openai.httpx.Client", lambda **kwargs: fake)
    return fake


def test_openai_reranker_parses_scores(
    settings_with_keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_with_keys.app.models.reranker.provider = "agicto"
    settings_with_keys.app.models.reranker.name = "qwen3-rerank"
    fake = _install_httpx(
        monkeypatch,
        {
            "results": [
                {"index": 2, "relevance_score": 0.91},
                {"index": 0, "relevance_score": 0.35},
            ]
        },
    )
    reranker = OpenAIReranker(settings_with_keys)

    ranking = reranker.rerank("问题", ["a", "b", "c"], top_n=2)

    assert ranking == [(2, 0.91), (0, 0.35)]
    call = fake.calls[0]
    assert call["url"] == "/rerank"
    body = call["json"]
    assert body["model"] == "qwen3-rerank"
    assert body["query"] == "问题"
    assert body["documents"] == ["a", "b", "c"]
    assert body["top_n"] == 2
    assert body["return_documents"] is False


def test_openai_reranker_rejects_invalid_indices(
    settings_with_keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_with_keys.app.models.reranker.provider = "agicto"
    fake = _install_httpx(
        monkeypatch, {"results": [{"index": 9, "relevance_score": 0.9}]}
    )

    with pytest.raises(AppError) as exc_info:
        OpenAIReranker(settings_with_keys).rerank("问题", ["a"], top_n=1)
    assert exc_info.value.code == "rerank_response_invalid"


def test_openai_reranker_skips_duplicate_indices(
    settings_with_keys, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_with_keys.app.models.reranker.provider = "agicto"
    fake = _install_httpx(
        monkeypatch,
        {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.8},
                {"index": 1, "relevance_score": 0.7},
            ]
        },
    )

    ranking = OpenAIReranker(settings_with_keys).rerank("问题", ["a", "b"], top_n=2)

    assert ranking == [(0, 0.9), (1, 0.7)]


def test_openai_reranker_requires_api_key(test_settings, monkeypatch) -> None:
    monkeypatch.delenv("AGI_API_KEY", raising=False)
    test_settings.app.models.reranker.provider = "agicto"
    with pytest.raises(AppError) as exc_info:
        OpenAIReranker(test_settings).rerank("问题", ["a"], top_n=1)
    assert exc_info.value.code == "provider_not_configured"


def test_openai_reranker_empty_documents_returns_empty(settings_with_keys) -> None:
    reranker = OpenAIReranker(settings_with_keys)
    assert reranker.rerank("问题", []) == []
