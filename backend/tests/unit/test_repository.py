from __future__ import annotations

import pytest
from sqlalchemy.exc import IntegrityError

from app.db import repository
from app.db.session import Database
from app.domain.schemas import Chunk


def _database(tmp_path) -> Database:
    database = Database(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    database.init()
    return database


def test_document_and_task_lifecycle(tmp_path) -> None:
    database = _database(tmp_path)
    with database.session_factory() as session:
        document = repository.create_document(
            session,
            file_name="示例.pdf",
            file_size=1024,
            parser_mode="local",
        )
        task = repository.create_task(
            session, document=document, task_type="parse", parser_mode="local"
        )
        session.commit()

        repository.start_task(session, task, stage="parsing")
        repository.advance_task(session, task, stage="indexing", progress=80)
        repository.finish_task(session, task)
        session.commit()

        loaded = repository.get_document(session, document.document_id)
        assert loaded is not None
        info = repository.document_info(loaded, repository.latest_task(session, loaded))
        assert info.latest_task is not None
        assert info.latest_task.status == "succeeded"
        assert info.latest_task.progress == 100


def test_chunks_are_replaced_per_document(tmp_path) -> None:
    database = _database(tmp_path)
    with database.session_factory() as session:
        document = repository.create_document(
            session, file_name="a.pdf", file_size=1, parser_mode="local"
        )
        chunks = [
            Chunk(
                chunk_id=f"{document.document_id}__c{i:04d}",
                document_id=document.document_id,
                content=f"内容 {i}",
                page_start=i + 1,
                page_end=i + 1,
                section_path=["第一章"],
                order_index=i,
            )
            for i in range(3)
        ]
        repository.replace_chunks(session, document.document_id, chunks)
        session.commit()
        assert len(repository.get_chunks(session, document.document_id)) == 3

        repository.replace_chunks(session, document.document_id, chunks[:1])
        session.commit()
        remaining = repository.get_chunks(session, document.document_id)
        assert len(remaining) == 1
        assert remaining[0].content == "内容 0"


def test_second_active_task_for_same_document_is_rejected(tmp_path) -> None:
    database = _database(tmp_path)
    with database.session_factory() as first, database.session_factory() as second:
        document = repository.create_document(
            first, file_name="race.pdf", file_size=1, parser_mode="local"
        )
        first.commit()

        repository.create_task(first, document=document, task_type="parse")
        first.commit()

        # 两个请求都可能在对方提交前通过 has_active_task 检查，最终必须由数据库拦住。
        other = repository.get_document(second, document.document_id)
        assert other is not None
        with pytest.raises(IntegrityError):
            repository.create_task(second, document=other, task_type="reindex")
            second.commit()


def test_interrupt_unfinished_tasks(tmp_path) -> None:
    database = _database(tmp_path)
    with database.session_factory() as session:
        document = repository.create_document(
            session, file_name="a.pdf", file_size=1, parser_mode="local"
        )
        document.status = "parsing"
        task = repository.create_task(session, document=document, task_type="parse")
        repository.start_task(session, task, stage="parsing")
        session.commit()

        interrupted = repository.interrupt_unfinished_tasks(session)
        assert interrupted == 1

        session.refresh(task)
        assert task.status == "failed"
        assert task.stage == "interrupted"
