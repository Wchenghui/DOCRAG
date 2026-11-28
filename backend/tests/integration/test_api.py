from __future__ import annotations

import json
from datetime import datetime

from fastapi.testclient import TestClient

from app.db import repository
from app.main import create_app
from app.services import Services
from tests.support import FakeChat, FakeReranker, FakeVision, build_test_services

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def _services(
    settings,
    *,
    fail_parser: bool = False,
    chat: FakeChat | None = None,
    reranker: FakeReranker | None = None,
    vision: FakeVision | None = None,
    structured_table: bool = True,
    with_image: bool = False,
) -> Services:
    return build_test_services(
        settings,
        fail_parser=fail_parser,
        chat=chat,
        reranker=reranker,
        vision=vision,
        structured_table=structured_table,
        with_image=with_image,
    )


def _upload(client: TestClient, filename: str = "测试.pdf"):
    return client.post(
        "/api/documents",
        files={"file": (filename, PDF_BYTES, "application/pdf")},
        data={"parser_mode": "local"},
    )


def _upload_and_wait(client: TestClient) -> dict:
    response = _upload(client)
    assert response.status_code == 201, response.text
    document = response.json()
    detail = client.get(f"/api/documents/{document['document_id']}")
    assert detail.status_code == 200
    return detail.json()


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if line]
        event = next(
            (line[len("event: ") :] for line in lines if line.startswith("event: ")),
            None,
        )
        data = next(
            (line[len("data: ") :] for line in lines if line.startswith("data: ")),
            None,
        )
        if event and data:
            events.append((event, json.loads(data)))
    return events


def test_health_and_config(test_settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["database"] == "ok"

        config = client.get("/api/config")
        assert config.status_code == 200
        body = config.json()
        assert body["models"]["embedding"]["name"] == "text-embedding-v4"
        assert body["features"]["enable_streaming"] is True
        assert "api_key" not in str(body).lower()


def test_upload_pdf_runs_ingestion(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        response = _upload(client)
        assert response.status_code == 201, response.text
        document = response.json()
        assert document["file_name"] == "测试.pdf"
        assert document["parser_mode"] == "local"
        assert document["status"] == "parsing"
        assert document["latest_task"]["status"] == "pending"

        document_id = document["document_id"]
        saved = test_settings.uploads_dir / document_id / "original.pdf"
        assert saved.read_bytes() == PDF_BYTES

        detail = client.get(f"/api/documents/{document_id}").json()
        assert detail["status"] == "ready"
        assert detail["index_status"] == "indexed"
        assert detail["page_count"] == 3
        assert detail["chunk_count"] >= 1
        assert detail["embedding_model"] == "fake-embedding"
        assert len(detail["index_signature"]) == 64
        assert datetime.fromisoformat(detail["updated_at"]).tzinfo is not None
        assert detail["latest_task"]["status"] == "succeeded"
        assert detail["latest_task"]["progress"] == 100

        task = client.get(f"/api/tasks/{detail['latest_task']['task_id']}").json()
        assert task["status"] == "succeeded"
        assert task["stage"] == "completed"

        with services.db.session_factory() as session:
            chunks = repository.get_chunks(session, document_id)
        assert len(chunks) == detail["chunk_count"]

        listing = client.get("/api/documents").json()
        assert [item["document_id"] for item in listing] == [document_id]


def test_upload_builds_bm25_index(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]

        assert services.bm25_store.exists(document_id)
        results = services.bm25_store.search(document_id, "营业收入", top_k=3)
        assert results
        assert results[0][1] > 0


def test_chat_returns_citations_from_metadata(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "中芯国际2024年营业收入是多少？",
                "document_ids": [document["document_id"]],
                "options": {"enable_streaming": False, "enable_bm25": True},
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["answer_markdown"].endswith("[1]")
        assert len(body["citations"]) == 1
        citation = body["citations"][0]
        assert citation["document_id"] == document["document_id"]
        assert citation["file_name"] == "测试.pdf"
        assert citation["page_start"] >= 1
        assert citation["section"] == "第一章 公司简介"
        assert citation["quote"]
        assert citation["chunk_ids"]

        assert body["features"]["enable_streaming"] is False
        assert body["features"]["enable_bm25"] is True
        assert body["config_snapshot"]["features_requested"]["enable_bm25"] is True
        assert body["config_snapshot"]["features_applied"]["enable_bm25"] is True
        assert body["config_snapshot"]["retrieval_runtime"]["bm25_used"] is True
        assert body["config_snapshot"]["retrieval_runtime"]["channels"]["bm25"] >= 1
        assert (
            body["config_snapshot"]["documents"][0]["document_id"]
            == document["document_id"]
        )
        assert body["config_snapshot"]["context_sources"] >= 1
        assert len(body["config_hash"]) == 64
        assert response.headers["X-Config-Hash"] == body["config_hash"]
        assert set(body["timings_ms"]) == {
            "retrieval",
            "rerank",
            "generation",
            "total",
        }


def test_chat_unanswerable_reply_drops_citations(test_settings) -> None:
    chat = FakeChat(answer="根据所给文档无法回答。")
    services = _services(test_settings, chat=chat)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "截至2025年12月，我国IPv6活跃用户数有多少？",
                "document_ids": [document["document_id"]],
                "options": {"enable_streaming": False},
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["answer_markdown"] == "无法回答。"
        assert body["citations"] == []


def test_chat_streaming_unanswerable_reply_normalizes_done_event(
    test_settings,
) -> None:
    chat = FakeChat(answer="很抱歉，根据所给文档无法回答。")
    services = _services(test_settings, chat=chat)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "截至2025年12月，我国IPv6活跃用户数有多少？",
                "options": {"enable_streaming": True},
            },
        )
        assert response.status_code == 200, response.text
        events = _parse_sse(response.text)
        done = events[-1][1]
        assert done["answer_markdown"] == "无法回答。"
        assert done["citations"] == []


def test_chat_table_enhancement_returns_structured_citation(test_settings) -> None:
    chat = FakeChat(answer="中芯国际2024年营业收入为578亿元。[1][2]")
    services = _services(test_settings, chat=chat)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        payload = {
            "question": "中芯国际2024年营业收入是多少？",
            "document_ids": [document["document_id"]],
        }

        off = client.post(
            "/api/chat",
            json={**payload, "options": {"enable_streaming": False}},
        )
        assert off.status_code == 200, off.text
        off_body = off.json()
        off_table = next(
            citation
            for citation in off_body["citations"]
            if citation["content_type"] == "table"
        )
        assert off_table["table"] is None
        assert off_table["quote"].startswith("表1 主要财务数据")

        on = client.post(
            "/api/chat",
            json={
                **payload,
                "options": {
                    "enable_streaming": False,
                    "enable_table_enhancement": True,
                },
            },
        )
        assert on.status_code == 200, on.text
        body = on.json()
        assert body["features"]["enable_table_enhancement"] is True
        runtime = body["config_snapshot"]["retrieval_runtime"]["table_enhancement"]
        assert runtime == {"used": True, "tables": 1}

        table = next(
            citation
            for citation in body["citations"]
            if citation["content_type"] == "table"
        )["table"]
        assert table["header_labels"] == ["项目", "金额"]
        assert table["caption"] == ["表1 主要财务数据"]
        assert table["rows"] == [["营业收入", "578亿元"]]
        assert table["markdown"].startswith("| 项目 | 金额 |")
        assert "营业收入" in table["markdown"]


def test_chat_image_enhancement_uses_vision_and_caches(test_settings) -> None:
    chat = FakeChat(answer="收入构成见示意图。[1][2][3]")
    vision = FakeVision(description="饼图显示主营业务收入占比 80%。")
    services = _services(test_settings, chat=chat, vision=vision, with_image=True)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]
        asset = (
            test_settings.data_dir
            / "parsed"
            / document_id
            / "assets"
            / "images"
            / "page_2_image_1.jpg"
        )
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(b"fake-image")

        payload = {
            "question": "收入构成是怎样的？",
            "document_ids": [document_id],
            "options": {
                "enable_streaming": False,
                "enable_image_enhancement": True,
            },
        }
        first = client.post("/api/chat", json=payload)
        assert first.status_code == 200, first.text
        first_body = first.json()
        runtime = first_body["config_snapshot"]["retrieval_runtime"][
            "image_enhancement"
        ]
        assert runtime["used"] is True
        assert runtime["images"] == 1
        assert runtime["candidates"] == 1
        assert runtime["cache_hits"] == 0
        assert runtime["errors"] == []
        assert len(vision.calls) == 1
        assert vision.calls[0][0] == asset.resolve()

        image = next(
            citation
            for citation in first_body["citations"]
            if citation["content_type"] == "image"
        )["image"]
        assert image["path"] == "assets/images/page_2_image_1.jpg"
        assert image["description"] == "饼图显示主营业务收入占比 80%。"
        assert image["description_source"] == "vision"

        second = client.post("/api/chat", json=payload)
        assert second.status_code == 200, second.text
        second_runtime = second.json()["config_snapshot"]["retrieval_runtime"][
            "image_enhancement"
        ]
        assert second_runtime["cache_hits"] == 1
        assert len(vision.calls) == 1


def test_chat_image_enhancement_falls_back_without_vision(test_settings) -> None:
    chat = FakeChat(answer="收入构成见示意图。[1][2][3]")
    services = _services(test_settings, chat=chat, with_image=True)
    services.vision = None
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "收入构成是怎样的？",
                "document_ids": [document["document_id"]],
                "options": {
                    "enable_streaming": False,
                    "enable_image_enhancement": True,
                },
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["config_snapshot"]["features_requested"][
            "enable_image_enhancement"
        ] is True
        assert body["config_snapshot"]["features_applied"][
            "enable_image_enhancement"
        ] is False
        runtime = body["config_snapshot"]["retrieval_runtime"]["image_enhancement"]
        assert runtime["used"] is False
        assert "未配置视觉模型" in runtime["errors"]

        image = next(
            citation
            for citation in body["citations"]
            if citation["content_type"] == "image"
        )
        assert image["image"] is None
        assert "图1 收入构成示意图" in image["quote"]


def test_chat_small_to_big_swaps_child_hits_for_parent_context(test_settings) -> None:
    services = _services(test_settings, structured_table=False)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        payload = {
            "question": "中芯国际2024年营业收入是多少？",
            "document_ids": [document["document_id"]],
        }

        off = client.post(
            "/api/chat",
            json={**payload, "options": {"enable_streaming": False}},
        )
        assert off.status_code == 200, off.text
        off_body = off.json()
        assert off_body["features"]["enable_small_to_big"] is False
        assert off_body["config_snapshot"]["context_sources"] == 2
        off_citation = off_body["citations"][0]
        assert off_citation["expanded"] is False
        assert len(off_citation["chunk_ids"]) == 1
        assert "small_to_big" not in off_body["config_snapshot"]["retrieval_runtime"]

        on = client.post(
            "/api/chat",
            json={
                **payload,
                "options": {
                    "enable_streaming": False,
                    "enable_small_to_big": True,
                },
            },
        )
        assert on.status_code == 200, on.text
        body = on.json()
        assert body["features"]["enable_small_to_big"] is True
        assert body["config_snapshot"]["features_requested"]["enable_small_to_big"] is True
        assert body["config_snapshot"]["features_applied"]["enable_small_to_big"] is True
        runtime = body["config_snapshot"]["retrieval_runtime"]["small_to_big"]
        assert runtime["used"] is True
        assert runtime["expanded"] == 1
        assert body["config_snapshot"]["context_sources"] == 1

        citation = body["citations"][0]
        assert citation["expanded"] is True
        assert len(citation["chunk_ids"]) == 2
        assert citation["page_start"] == 1
        assert citation["page_end"] == 3
        assert "第一章 公司简介" in citation["section"]


def test_chat_rerank_reorders_context_and_records_trace(test_settings) -> None:
    reranker = FakeReranker(order=[1, 0])
    services = _services(test_settings, reranker=reranker)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "中芯国际2024年营业收入是多少？",
                "document_ids": [document["document_id"]],
                "options": {
                    "enable_streaming": False,
                    "enable_rerank": True,
                    "retrieval_top_k": 1,
                },
            },
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["features"]["enable_rerank"] is True
        snapshot = body["config_snapshot"]
        assert snapshot["features_requested"]["enable_rerank"] is True
        assert snapshot["features_applied"]["enable_rerank"] is True
        assert snapshot["retrieval_top_k"] == 1
        assert snapshot["context_sources"] == 1
        runtime = snapshot["retrieval_runtime"]["rerank"]
        assert runtime["used"] is True
        assert runtime["model"] == "fake-reranker"
        assert runtime["candidates"] >= 2
        assert runtime["latency_ms"] >= 0
        assert body["timings_ms"]["rerank"] >= 0
        assert reranker.calls[0]["top_n"] == 1
        assert len(reranker.calls[0]["documents"]) >= 2


def test_chat_rerank_failure_falls_back_to_recall(test_settings) -> None:
    services = _services(test_settings, reranker=FakeReranker(fail=True))
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "中芯国际2024年营业收入是多少？",
                "document_ids": [document["document_id"]],
                "options": {"enable_streaming": False, "enable_rerank": True},
            },
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["features"]["enable_rerank"] is False
        snapshot = body["config_snapshot"]
        assert snapshot["features_requested"]["enable_rerank"] is True
        assert snapshot["features_applied"]["enable_rerank"] is False
        runtime = snapshot["retrieval_runtime"]["rerank"]
        assert runtime["used"] is False
        assert "模拟重排失败" in runtime["error"]
        assert body["citations"]


def test_chat_retrieval_top_k_limits_context(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={
                "question": "中芯国际2024年营业收入是多少？",
                "document_ids": [document["document_id"]],
                "options": {"enable_streaming": False, "retrieval_top_k": 1},
            },
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["config_snapshot"]["retrieval_top_k"] == 1
        assert body["config_snapshot"]["context_sources"] == 1


def test_chat_streaming_emits_sse_events(test_settings) -> None:
    services = _services(test_settings, chat=FakeChat(answer="营业收入为578亿元。[1]"))
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        _upload_and_wait(client)
        response = client.post(
            "/api/chat",
            json={"question": "营业收入是多少？", "options": {"enable_streaming": True}},
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(response.text)
        assert [event for event, _ in events][0] == "meta"
        assert events[-1][0] == "done"

        tokens = "".join(
            payload["text"] for event, payload in events if event == "token"
        )
        done = events[-1][1]
        assert tokens == "营业收入为578亿元。[1]"
        assert done["answer_markdown"] == tokens
        assert len(done["citations"]) == 1
        assert done["citations"][0]["file_name"] == "测试.pdf"
        assert len(done["config_hash"]) == 64

        meta = events[0][1]
        assert meta["config_hash"] == done["config_hash"]
        assert meta["features"]["enable_streaming"] is True


def test_chat_scopes_retrieval_to_selected_documents(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        first = _upload_and_wait(client)
        second_response = _upload(client, filename="第二份.pdf")
        assert second_response.status_code == 201, second_response.text
        second_id = second_response.json()["document_id"]
        second = client.get(f"/api/documents/{second_id}").json()
        assert second["status"] == "ready"

        response = client.post(
            "/api/chat",
            json={
                "question": "营业收入是多少？",
                "document_ids": [second_id],
                "options": {"enable_streaming": False},
            },
        )
        assert response.status_code == 200, response.text
        citations = response.json()["citations"]
        assert citations
        assert {citation["document_id"] for citation in citations} == {second_id}
        assert {citation["file_name"] for citation in citations} == {"第二份.pdf"}
        assert first["document_id"] != second_id


def test_chat_rejects_unindexed_documents(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        response = client.post(
            "/api/chat",
            json={"question": "文档讲了什么？", "options": {"enable_streaming": False}},
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "no_indexed_documents"


def test_chat_rejects_stale_index(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]

        test_settings.app.models.embedding.dimension = 4
        detail = client.get(f"/api/documents/{document_id}").json()
        assert detail["index_status"] == "stale"

        response = client.post(
            "/api/chat",
            json={
                "question": "营业收入是多少？",
                "document_ids": [document_id],
                "options": {"enable_streaming": False},
            },
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "document_index_invalid"


def test_reindex_reuses_parsed_document(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]
        original_chunks = document["chunk_count"]

        response = client.post(
            f"/api/documents/{document_id}/reindex", json={"reparse": False}
        )
        assert response.status_code == 200, response.text
        assert response.json()["latest_task"]["task_type"] == "reindex"

        detail = client.get(f"/api/documents/{document_id}").json()
        assert detail["status"] == "ready"
        assert detail["index_status"] == "indexed"
        assert detail["chunk_count"] == original_chunks
        assert detail["latest_task"]["status"] == "succeeded"
        assert detail["latest_task"]["task_type"] == "reindex"

        with services.db.session_factory() as session:
            assert len(repository.get_chunks(session, document_id)) == original_chunks


def test_reindex_returns_409_when_task_created_concurrently(
    test_settings, monkeypatch
) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]
        with services.db.session_factory() as session:
            record = repository.get_document(session, document_id)
            assert record is not None
            repository.create_task(session, document=record, task_type="reindex")
            session.commit()

        # 模拟竞态：预检查之后、提交之前，另一个请求已写入活动任务。
        monkeypatch.setattr(
            "app.api.documents.repository.has_active_task", lambda *_: False
        )
        response = client.post(
            f"/api/documents/{document_id}/reindex", json={"reparse": False}
        )

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "task_in_progress"


def test_reindex_parser_mode_requires_reparse(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        response = client.post(
            f"/api/documents/{document['document_id']}/reindex",
            json={"parser_mode": "online"},
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "parser_mode_requires_reparse"


def test_failed_parser_marks_document_failed(test_settings) -> None:
    services = _services(test_settings, fail_parser=True)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        response = _upload(client)
        assert response.status_code == 201
        document_id = response.json()["document_id"]

        detail = client.get(f"/api/documents/{document_id}").json()
        assert detail["status"] == "failed"
        assert detail["index_status"] == "failed"
        assert "模拟解析失败" in detail["error_message"]
        assert detail["latest_task"]["status"] == "failed"
        assert "模拟解析失败" in detail["latest_task"]["error_message"]

        chat = client.post(
            "/api/chat",
            json={"question": "文档讲了什么？", "options": {"enable_streaming": False}},
        )
        assert chat.status_code == 409
        assert chat.json()["error"]["code"] == "no_indexed_documents"


def test_reject_non_pdf_upload(test_settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        response = client.post(
            "/api/documents",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"parser_mode": "local"},
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "unsupported_file_type"

        disguised = client.post(
            "/api/documents",
            files={"file": ("notes.pdf", b"hello world", "application/pdf")},
            data={"parser_mode": "local"},
        )
        assert disguised.status_code == 400
        assert disguised.json()["error"]["code"] == "invalid_pdf"


def test_document_asset_is_served_with_type(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]
        asset = (
            test_settings.data_dir
            / "parsed"
            / document_id
            / "assets"
            / "images"
            / "page_2_image_1.jpg"
        )
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(b"\xff\xd8fake-jpeg")

        response = client.get(
            f"/api/documents/{document_id}/assets/assets/images/page_2_image_1.jpg"
        )
        assert response.status_code == 200, response.text
        assert response.content == b"\xff\xd8fake-jpeg"
        assert response.headers["content-type"] == "image/jpeg"


def test_document_asset_rejects_missing_and_traversal(test_settings) -> None:
    services = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        document = _upload_and_wait(client)
        document_id = document["document_id"]
        secret = test_settings.data_dir / "secret.txt"
        secret.write_text("top-secret", encoding="utf-8")

        missing = client.get(
            f"/api/documents/{document_id}/assets/assets/images/missing.jpg"
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "asset_not_found"

        traversal = client.get(
            f"/api/documents/{document_id}/assets/%2e%2e/%2e%2e/secret.txt"
        )
        assert traversal.status_code == 404
        assert traversal.json()["error"]["code"] == "asset_not_found"
        assert "top-secret" not in traversal.text

        unknown = client.get("/api/documents/doc_missing/assets/assets/images/a.jpg")
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "document_not_found"


def test_task_not_found(test_settings) -> None:
    app = create_app(test_settings)
    with TestClient(app) as client:
        response = client.get("/api/tasks/task_missing")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "task_not_found"
