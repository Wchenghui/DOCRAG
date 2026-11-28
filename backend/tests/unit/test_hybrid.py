from __future__ import annotations

from typing import Sequence

import pytest

from app.core.errors import AppError
from app.db import repository
from app.domain.schemas import Chunk
from app.indexing.bm25_store import BM25IndexStore
from app.indexing.faiss_store import FaissIndexStore
from app.retrieval.dense import DocumentRef
from app.retrieval.hybrid import HybridRetriever
from tests.support import FakeReranker, build_test_services

DOCUMENT_ID = "doc_hybrid"
VECTORS = [
    [1.0, 0.0],
    [0.0, 1.0],
    [0.9, 0.1],
    [0.8, 0.2],
]
CHUNKS = [
    Chunk(
        chunk_id=f"{DOCUMENT_ID}__c000{i}",
        document_id=DOCUMENT_ID,
        content=content,
        page_start=1,
        page_end=1,
        order_index=i,
    )
    for i, content in enumerate(
        [
            "公司简介与主营业务",
            "2024年研发投入54.5亿元，占收入比例9.4%。",
            "全年营业收入578亿元。",
            "公司面临的主要风险包括行业周期波动。",
        ]
    )
]


class FixedEmbedding:
    dimension = 2
    model_name = "fixed-embedding"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _prepare(test_settings):
    services = build_test_services(test_settings)
    services.db.init()
    with services.db.session_factory() as session:
        repository.create_document(
            session,
            file_name="测试.pdf",
            file_size=1,
            parser_mode="local",
            document_id=DOCUMENT_ID,
        )
        repository.replace_chunks(session, DOCUMENT_ID, CHUNKS)
        session.commit()
    FaissIndexStore(test_settings.indexes_dir).build(
        DOCUMENT_ID,
        [chunk.chunk_id for chunk in CHUNKS],
        VECTORS,
        index_signature=test_settings.index_signature(),
        embedding_model="fixed-embedding",
        chunker_version=test_settings.chunker.version,
    )
    BM25IndexStore(test_settings.indexes_dir).build(
        DOCUMENT_ID,
        [chunk.chunk_id for chunk in CHUNKS],
        [chunk.content for chunk in CHUNKS],
        chunker_version=test_settings.chunker.version,
    )
    return services


def _retriever(services, *, bm25_store=None, reranker=None) -> HybridRetriever:
    return HybridRetriever(
        services.settings,
        FixedEmbedding(),
        services.index_store,
        bm25_store or services.bm25_store,
        reranker if reranker is not None else services.reranker,
    )


def test_bm25_disabled_keeps_exact_dense_results(test_settings) -> None:
    services = _prepare(test_settings)
    with services.db.session_factory() as session:
        outcome = _retriever(services).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=3,
        )

    assert [hit.chunk.chunk_id for hit in outcome.hits] == [
        CHUNKS[0].chunk_id,
        CHUNKS[2].chunk_id,
        CHUNKS[3].chunk_id,
    ]
    assert all(hit.retrieval == "dense" for hit in outcome.hits)
    assert outcome.bm25_used is False
    assert set(outcome.trace) == {"dense"}


def test_bm25_enabled_fuses_channels_and_records_ranks(test_settings) -> None:
    services = _prepare(test_settings)
    with services.db.session_factory() as session:
        outcome = _retriever(services).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=3,
            enable_bm25=True,
        )

    assert outcome.bm25_used is True
    assert outcome.bm25_error is None
    assert [hit.chunk.chunk_id for hit in outcome.hits][0] == CHUNKS[1].chunk_id
    top = outcome.hits[0]
    assert top.retrieval == "hybrid"
    assert top.retrieval_ranks["dense"] == 4
    assert top.retrieval_ranks["bm25"] == 1
    assert top.retrieval_scores["bm25"] > 0
    assert set(outcome.trace) == {"dense", "bm25", "fused"}
    assert outcome.trace["bm25"][0]["chunk_id"] == CHUNKS[1].chunk_id
    assert outcome.trace["fused"][0]["chunk_id"] == CHUNKS[1].chunk_id


def test_missing_bm25_index_is_built_lazily(test_settings) -> None:
    services = _prepare(test_settings)
    services.bm25_store.delete(DOCUMENT_ID)
    assert not services.bm25_store.exists(DOCUMENT_ID)

    with services.db.session_factory() as session:
        outcome = _retriever(services).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=3,
            enable_bm25=True,
        )

    assert outcome.bm25_used is True
    assert services.bm25_store.exists(DOCUMENT_ID)


def test_changed_chunk_text_rebuilds_bm25_index(test_settings) -> None:
    services = _prepare(test_settings)
    changed = [
        chunk.model_copy(update={"content": "量子计算是新的业务方向。"})
        if index == 0
        else chunk
        for index, chunk in enumerate(CHUNKS)
    ]
    with services.db.session_factory() as session:
        repository.replace_chunks(session, DOCUMENT_ID, changed)
        session.commit()

    with services.db.session_factory() as session:
        outcome = _retriever(services).search(
            session,
            "量子计算",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=3,
            enable_bm25=True,
        )

    # 切片 ID 与旧索引一致，但正文已变；BM25 必须按数据库最新文本重建。
    assert outcome.bm25_used is True
    assert outcome.trace["bm25"]
    assert outcome.trace["bm25"][0]["chunk_id"] == CHUNKS[0].chunk_id
    assert services.bm25_store.search(DOCUMENT_ID, "量子计算", 1)[0][0] == CHUNKS[0].chunk_id


def test_bm25_failure_falls_back_to_dense(test_settings) -> None:
    services = _prepare(test_settings)

    class BrokenBM25Store(BM25IndexStore):
        def search(self, *args, **kwargs):
            raise RuntimeError("bm25 boom")

        def build(self, *args, **kwargs):
            raise RuntimeError("bm25 boom")

    with services.db.session_factory() as session:
        outcome = _retriever(
            services, bm25_store=BrokenBM25Store(test_settings.indexes_dir)
        ).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=3,
            enable_bm25=True,
        )

    assert outcome.bm25_used is False
    assert "bm25 boom" in (outcome.bm25_error or "")
    assert [hit.chunk.chunk_id for hit in outcome.hits] == [
        CHUNKS[0].chunk_id,
        CHUNKS[2].chunk_id,
        CHUNKS[3].chunk_id,
    ]
    assert all(hit.retrieval == "dense" for hit in outcome.hits)


def test_rerank_uses_wider_candidate_pool_and_reorders(test_settings) -> None:
    services = _prepare(test_settings)
    reranker = FakeReranker(order=[3, 1, 2, 0])
    with services.db.session_factory() as session:
        outcome = _retriever(services, reranker=reranker).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=2,
            enable_rerank=True,
        )

    assert outcome.rerank_used is True
    assert outcome.rerank_error is None
    assert outcome.rerank_candidates == len(CHUNKS)
    assert reranker.calls[0]["top_n"] == 2
    # 候选池按 Dense 顺序传入：c0, c2, c3, c1；order 里的下标对应该顺序。
    assert [hit.chunk.chunk_id for hit in outcome.hits] == [
        CHUNKS[1].chunk_id,
        CHUNKS[2].chunk_id,
    ]
    assert all(hit.retrieval == "rerank" for hit in outcome.hits)
    assert [entry["before_rank"] for entry in outcome.trace["rerank"]] == [4, 2]
    assert set(outcome.trace) == {"dense", "rerank"}


def test_rerank_and_bm25_record_all_channels(test_settings) -> None:
    services = _prepare(test_settings)
    with services.db.session_factory() as session:
        outcome = _retriever(
            services, reranker=FakeReranker(order=[2, 3, 1, 0])
        ).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=2,
            enable_bm25=True,
            enable_rerank=True,
        )

    assert outcome.bm25_used is True
    assert outcome.rerank_used is True
    assert set(outcome.trace) == {"dense", "bm25", "fused", "rerank"}
    assert outcome.hits[0].retrieval_ranks["rerank"] == 1
    assert "dense" in outcome.hits[0].retrieval_scores


def test_rerank_failure_returns_dense_order(test_settings) -> None:
    services = _prepare(test_settings)
    with services.db.session_factory() as session:
        outcome = _retriever(
            services, reranker=FakeReranker(fail=True)
        ).search(
            session,
            "研发投入",
            [DocumentRef(DOCUMENT_ID, "测试.pdf")],
            top_k=2,
            enable_rerank=True,
        )

    assert outcome.rerank_used is False
    assert "模拟重排失败" in (outcome.rerank_error or "")
    assert [hit.chunk.chunk_id for hit in outcome.hits] == [
        CHUNKS[0].chunk_id,
        CHUNKS[2].chunk_id,
    ]
    assert "rerank" not in outcome.trace
