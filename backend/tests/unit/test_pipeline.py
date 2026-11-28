from __future__ import annotations

import asyncio
import threading
import time

from app.db import repository
from app.ingestion import pipeline
from tests.support import build_test_services


def _prepare_ingestion(settings):
    settings.ensure_dirs()
    services = build_test_services(settings)
    services.db.init()
    with services.db.session_factory() as session:
        document = repository.create_document(
            session, file_name="年报.pdf", file_size=1, parser_mode="local"
        )
        task = repository.create_task(
            session, document=document, task_type="parse", parser_mode="local"
        )
        session.commit()
        document_id = document.document_id
        task_id = task.task_id
    upload_dir = settings.uploads_dir / document_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / "original.pdf").write_bytes(b"%PDF-1.4\n%%EOF")
    return services, document_id, task_id


def test_chunking_runs_off_event_loop(tmp_path, test_settings, monkeypatch) -> None:
    services, document_id, task_id = _prepare_ingestion(test_settings)
    real_chunk_document = pipeline.chunk_document
    observed: dict[str, int] = {}

    def slow_chunk(parsed, config):
        observed["thread"] = threading.get_ident()
        time.sleep(0.2)
        return real_chunk_document(parsed, config)

    monkeypatch.setattr(pipeline, "chunk_document", slow_chunk)

    async def scenario() -> int:
        ticks = 0

        async def ticker() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker_task = asyncio.create_task(ticker())
        try:
            await pipeline.run_ingestion(
                services, document_id, task_id, reparse=True, parser_mode="local"
            )
        finally:
            ticker_task.cancel()
            try:
                await ticker_task
            except asyncio.CancelledError:
                pass
        return ticks

    ticks = asyncio.run(scenario())

    # 切片是 CPU 密集操作，必须在工作线程执行，事件循环才能继续响应其他请求。
    assert observed["thread"] != threading.get_ident()
    assert ticks >= 5

    with services.db.session_factory() as session:
        document = repository.get_document(session, document_id)
        assert document is not None
        assert document.status == "ready"
