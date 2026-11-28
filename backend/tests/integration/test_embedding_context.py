from __future__ import annotations

from pathlib import Path
from typing import Sequence

from fastapi.testclient import TestClient

from app.db import repository
from app.main import create_app
from app.services import Services
from tests.support import FakeEmbedding, build_test_services

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


class RecordingEmbedding(FakeEmbedding):
    def __init__(self) -> None:
        super().__init__()
        self.document_inputs: list[str] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.document_inputs.extend(texts)
        return super().embed_documents(texts)


def _services(settings) -> tuple[Services, RecordingEmbedding]:
    services = build_test_services(settings)
    embedder = RecordingEmbedding()
    services.embedder = embedder
    return services, embedder


def test_table_chunks_embed_with_document_and_section_context(test_settings) -> None:
    services, embedder = _services(test_settings)
    app = create_app(test_settings, services)
    with TestClient(app) as client:
        response = client.post(
            "/api/documents",
            files={"file": ("测试.pdf", PDF_BYTES, "application/pdf")},
            data={"parser_mode": "local"},
        )
        assert response.status_code == 201, response.text
        document_id = response.json()["document_id"]
        detail = client.get(f"/api/documents/{document_id}").json()
        assert detail["status"] == "ready"

    assert embedder.document_inputs
    with services.db.session_factory() as session:
        chunks = repository.get_chunks(session, document_id)
    table_chunk = next(chunk for chunk in chunks if chunk.content_type == "table")
    table_inputs = [
        text for text in embedder.document_inputs if table_chunk.content in text
    ]
    assert len(table_inputs) == 1
    expected_title = Path("测试.pdf").stem
    assert table_inputs[0] == (
        f"{expected_title}\n第一章 公司简介\n{table_chunk.content}"
    )

    # 正文切片的嵌入输入保持不变，只有表格切片带上下文前缀。
    text_chunk = next(chunk for chunk in chunks if "同比增长27.7%" in chunk.content)
    assert text_chunk.content in embedder.document_inputs
    assert f"{expected_title}\n第一章 公司简介\n{text_chunk.content}" not in (
        embedder.document_inputs
    )
