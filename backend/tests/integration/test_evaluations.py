from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from app.services import Services
from tests.support import FakeChat, FakeReranker, build_test_services

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"

JUDGE_RESPONSE = json.dumps(
    {"answer_relevance": 0.8, "faithfulness": 0.9, "reason": "回答与资料一致"},
    ensure_ascii=False,
)


def _services(
    settings,
    *,
    answer: str = "中芯国际2024年营业收入为578亿元。[1]",
    structured_table: bool = True,
) -> Services:
    chat = FakeChat(answer=answer, judge_response=JUDGE_RESPONSE)
    return build_test_services(
        settings, chat=chat, structured_table=structured_table
    )


def _upload_and_wait(client: TestClient) -> dict:
    response = client.post(
        "/api/documents",
        files={"file": ("测试.pdf", PDF_BYTES, "application/pdf")},
        data={"parser_mode": "local"},
    )
    assert response.status_code == 201, response.text
    document = response.json()
    detail = client.get(f"/api/documents/{document['document_id']}")
    assert detail.status_code == 200
    return detail.json()


def _sample(
    document_id: str,
    *,
    sample_id: str = "q_001",
    page_start: int = 2,
    page_end: int = 2,
    question: str = "中芯国际2024年营业收入是多少？",
    question_type: str = "detail",
) -> dict:
    return {
        "sample_id": sample_id,
        "document_id": document_id,
        "question": question,
        "answer": "578亿元",
        "evidence": [
            {"page_start": page_start, "page_end": page_end, "text": "营业收入578亿元"}
        ],
        "question_type": question_type,
    }


def _create_dataset(
    client: TestClient,
    name: str,
    samples: list[dict],
    *,
    append: bool = True,
):
    return client.post(
        "/api/evaluations/datasets",
        json={"name": name, "samples": samples, "append": append},
    )


def _create_run(client: TestClient, dataset_name: str, name: str):
    return client.post(
        "/api/evaluations/run",
        json={"dataset_name": dataset_name, "name": name, "retrieval_k": 8},
    )


def test_dataset_create_list_get_and_import(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        created = _create_dataset(
            client, "金融问答", [_sample("doc_demo")]
        )
        assert created.status_code == 201, created.text
        summary = created.json()
        assert summary["name"] == "金融问答"
        assert summary["sample_count"] == 1
        assert len(summary["dataset_hash"]) == 64

        listing = client.get("/api/evaluations/datasets")
        assert listing.status_code == 200
        assert [item["name"] for item in listing.json()] == ["金融问答"]

        detail = client.get("/api/evaluations/datasets/金融问答")
        assert detail.status_code == 200
        assert detail.json()["samples"][0]["sample_id"] == "q_001"

        jsonl = json.dumps(
            _sample(document["document_id"], sample_id="q_002"), ensure_ascii=False
        )
        imported = client.post(
            "/api/evaluations/datasets/import",
            files={"file": ("dataset.jsonl", (jsonl + "\n").encode(), "application/jsonl")},
            data={"name": "导入集", "append": "true"},
        )
        assert imported.status_code == 201, imported.text
        assert imported.json()["sample_count"] == 1

        duplicate = _create_dataset(client, "金融问答", [_sample("doc_demo")])
        assert duplicate.status_code == 400
        assert duplicate.json()["error"]["code"] == "invalid_dataset"

        invalid = _create_dataset(client, "../escape", [_sample("doc_demo")])
        assert invalid.status_code == 400
        assert invalid.json()["error"]["code"] == "invalid_dataset"


def test_dataset_import_rejects_unknown_document_id(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        jsonl = json.dumps(
            _sample("doc_missing", sample_id="q_missing"), ensure_ascii=False
        )
        response = client.post(
            "/api/evaluations/datasets/import",
            files={"file": ("dataset.jsonl", (jsonl + "\n").encode(), "application/jsonl")},
            data={"name": "导入集", "append": "true"},
        )
        assert response.status_code == 400, response.text
        error = response.json()["error"]
        assert error["code"] == "invalid_dataset"
        assert error["details"]["document_ids"] == ["doc_missing"]

        listing = client.get("/api/evaluations/datasets")
        assert listing.status_code == 200
        assert listing.json() == []


def test_run_evaluation_computes_metrics_and_records_config(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        dataset = _create_dataset(
            client, "基线集", [_sample(document["document_id"])]
        ).json()

        response = _create_run(client, "基线集", "baseline-v1")
        assert response.status_code == 202, response.text
        created = response.json()
        assert created["name"] == "baseline-v1"
        assert created["dataset_hash"] == dataset["dataset_hash"]

        detail = client.get(f"/api/evaluations/{created['evaluation_id']}")
        assert detail.status_code == 200, detail.text
        body = detail.json()
        assert body["status"] == "succeeded"
        assert body["progress"] == 100
        assert body["sample_count"] == 1
        assert body["completed_samples"] == 1
        assert body["retrieval_k"] == 8
        assert len(body["config_hash"]) == 64
        assert body["code_version"]
        assert body["config_snapshot"]["features"]["enable_streaming"] is False
        assert body["config_snapshot"]["retrieval_k"] == 8
        assert body["config_snapshot"]["documents"][0]["parser_mode"] == "local"
        assert body["config_snapshot"]["documents"][0]["index_signature"]

        metrics = body["metrics"]
        assert metrics["recall_at_k"] == 1.0
        assert metrics["mrr"] == 1.0
        assert metrics["citation_precision"] == 1.0
        assert metrics["answer_relevance"] == 0.8
        assert metrics["faithfulness"] == 0.9
        assert metrics["metric_sample_counts"]["answer_relevance"] == 1
        assert metrics["latency_ms"]["p50"] >= 0
        assert metrics["latency_ms"]["p95"] >= 0

        result = body["results"][0]
        assert result["status"] == "succeeded"
        assert result["answer_markdown"].endswith("[1]")
        assert result["citations"][0]["page_start"] == 1
        assert result["hits"][0]["chunk_id"]
        assert result["judge_reason"] == "回答与资料一致"
        assert set(result["timings_ms"]) == {
            "retrieval",
            "rerank",
            "generation",
            "judge",
            "total",
        }

        listing = client.get("/api/evaluations")
        assert listing.status_code == 200
        assert [item["evaluation_id"] for item in listing.json()] == [
            created["evaluation_id"]
        ]


def test_evaluation_uses_separate_judge_model(test_settings) -> None:
    answer_chat = FakeChat(
        answer="中芯国际2024年营业收入为578亿元。[1]",
        judge_response=json.dumps(
            {"answer_relevance": 0.1, "faithfulness": 0.1, "reason": "错误 Judge"}
        ),
    )
    judge_chat = FakeChat(judge_response=JUDGE_RESPONSE)
    judge_chat.model_name = "fake-judge"
    services = build_test_services(
        test_settings, chat=answer_chat, judge=judge_chat
    )
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(client, "基线集", [_sample(document["document_id"])])

        response = _create_run(client, "基线集", "separate-judge")
        assert response.status_code == 202, response.text
        created = response.json()
        detail = client.get(f"/api/evaluations/{created['evaluation_id']}").json()

        assert detail["status"] == "succeeded"
        assert detail["config_snapshot"]["chat_model"]["name"] == "fake-chat"
        assert detail["config_snapshot"]["judge"] == {
            "provider": "agicto",
            "model": "fake-judge",
            "temperature": 0.0,
        }
        assert detail["metrics"]["answer_relevance"] == 0.8
        assert detail["metrics"]["faithfulness"] == 0.9
        assert detail["results"][0]["answer_markdown"].endswith("[1]")


def test_run_evaluation_with_bm25_records_channels(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(client, "基线集", [_sample(document["document_id"])])

        response = client.post(
            "/api/evaluations/run",
            json={
                "dataset_name": "基线集",
                "name": "bm25-v1",
                "retrieval_k": 8,
                "options": {"enable_bm25": True},
            },
        )
        assert response.status_code == 202, response.text
        created = response.json()
        detail = client.get(f"/api/evaluations/{created['evaluation_id']}").json()

        assert detail["status"] == "succeeded"
        snapshot = detail["config_snapshot"]
        assert snapshot["features_applied"]["enable_bm25"] is True
        assert snapshot["features_applied"]["enable_streaming"] is False
        assert snapshot["retrieval_runtime"]["bm25_used"] is True

        result = detail["results"][0]
        assert result["status"] == "succeeded"
        assert set(result["retrieval_trace"]) == {"dense", "bm25", "fused"}
        assert result["retrieval_trace"]["bm25"]
        top_hit = result["hits"][0]
        assert top_hit["retrieval"] == "hybrid"
        assert top_hit["retrieval_ranks"]
        assert "rrf" in top_hit["retrieval_scores"]


def test_run_evaluation_with_small_to_big_records_expansion(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings, structured_table=False))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(client, "基线集", [_sample(document["document_id"])])

        response = client.post(
            "/api/evaluations/run",
            json={
                "dataset_name": "基线集",
                "name": "small-to-big-v1",
                "retrieval_k": 8,
                "options": {"enable_small_to_big": True},
            },
        )
        assert response.status_code == 202, response.text
        created = response.json()
        detail = client.get(f"/api/evaluations/{created['evaluation_id']}").json()

        assert detail["status"] == "succeeded"
        snapshot = detail["config_snapshot"]
        assert snapshot["features_applied"]["enable_small_to_big"] is True
        assert snapshot["features_applied"]["enable_streaming"] is False
        assert snapshot["small_to_big"]["parent_target_chars"] == 1500
        runtime = snapshot["retrieval_runtime"]["small_to_big"]
        assert runtime["used"] is True
        assert runtime["expanded"] == 1

        result = detail["results"][0]
        assert result["status"] == "succeeded"
        assert result["retrieval_trace"]["small_to_big"]["expanded"]
        # 检索指标仍基于子片段命中，上下文扩展不改变 Recall/MRR 的口径。
        assert result["retrieval_trace"]["dense"]
        citation = result["citations"][0]
        assert citation["expanded"] is True
        assert len(citation["chunk_ids"]) == 2


def test_run_evaluation_with_rerank_records_trace_and_latency(test_settings) -> None:
    chat = FakeChat(judge_response=JUDGE_RESPONSE)
    reranker = FakeReranker()
    services = build_test_services(test_settings, chat=chat, reranker=reranker)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(client, "基线集", [_sample(document["document_id"])])

        response = client.post(
            "/api/evaluations/run",
            json={
                "dataset_name": "基线集",
                "name": "rerank-v1",
                "retrieval_k": 8,
                "options": {"enable_rerank": True},
            },
        )
        assert response.status_code == 202, response.text
        created = response.json()
        detail = client.get(f"/api/evaluations/{created['evaluation_id']}").json()

        assert detail["status"] == "succeeded"
        snapshot = detail["config_snapshot"]
        assert snapshot["features_applied"]["enable_rerank"] is True
        assert snapshot["retrieval_top_k"] == 8
        assert snapshot["reranker_model"]["name"] == reranker.model_name
        runtime = snapshot["retrieval_runtime"]["rerank"]
        assert runtime["used"] is True
        assert runtime["candidates"] >= 1
        assert reranker.calls

        result = detail["results"][0]
        assert result["status"] == "succeeded"
        assert result["retrieval_trace"]["rerank"]
        assert result["timings_ms"]["rerank"] >= 0
        assert detail["metrics"]["latency_ms"]["rerank_p50"] >= 0
        assert detail["metrics"]["latency_ms"]["rerank_p95"] >= 0


def test_aggregate_metrics_break_down_by_question_type(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(
            client,
            "分型集",
            [
                _sample(document["document_id"], sample_id="q_detail"),
                _sample(
                    document["document_id"],
                    sample_id="q_broad",
                    page_start=3,
                    page_end=3,
                    question="请概括公司的主要经营情况。",
                    question_type="broad",
                ),
            ],
        )

        created = _create_run(client, "分型集", "type-v1").json()
        detail = client.get(f"/api/evaluations/{created['evaluation_id']}").json()

        assert detail["status"] == "succeeded"
        by_type = detail["metrics"]["by_question_type"]
        assert set(by_type) == {"detail", "broad"}
        assert by_type["detail"]["sample_count"] == 1
        assert by_type["broad"]["sample_count"] == 1
        assert by_type["detail"]["recall_at_k"] == 1.0
        assert by_type["broad"]["answer_relevance"] == 0.8


def test_compare_evaluations_reports_metric_deltas(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        _create_dataset(client, "基线集", [_sample(document["document_id"])])
        baseline = _create_run(client, "基线集", "baseline-v1").json()
        candidate = _create_run(client, "基线集", "candidate-v1").json()

        response = client.get(
            "/api/evaluations/compare",
            params={"base": "baseline-v1", "candidate": candidate["evaluation_id"]},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["comparable"] is True
        assert body["base"]["evaluation_id"] == baseline["evaluation_id"]
        assert body["candidate"]["evaluation_id"] == candidate["evaluation_id"]
        assert body["metrics"]["recall_at_k"]["base"] == 1.0
        assert body["metrics"]["recall_at_k"]["candidate"] == 1.0
        assert body["metrics"]["recall_at_k"]["delta"] == 0.0
        assert "p50" in body["latency_ms"] and "p95" in body["latency_ms"]

        missing = client.get(
            "/api/evaluations/compare",
            params={"base": "baseline-v1", "candidate": "missing-run"},
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "evaluation_not_found"


def test_run_rejects_missing_dataset_or_documents(test_settings) -> None:
    app = create_app(test_settings, _services(test_settings))
    with TestClient(app) as client:
        missing_dataset = _create_run(client, "不存在", "baseline-v1")
        assert missing_dataset.status_code == 404
        assert (
            missing_dataset.json()["error"]["code"]
            == "evaluation_dataset_not_found"
        )

        _create_dataset(client, "坏文档集", [_sample("doc_missing")])
        invalid_document = _create_run(client, "坏文档集", "baseline-v1")
        assert invalid_document.status_code == 404
        assert invalid_document.json()["error"]["code"] == "document_not_found"
