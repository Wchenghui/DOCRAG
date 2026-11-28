from __future__ import annotations

from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base


class Database:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        connect_args = (
            {"check_same_thread": False}
            if database_url.startswith("sqlite")
            else {}
        )
        if database_url.startswith("sqlite"):
            _ensure_sqlite_parent(database_url)
        self.engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            pool_pre_ping=True,
        )
        if database_url.startswith("sqlite"):
            event.listen(self.engine, "connect", _configure_sqlite)
        self.session_factory = sessionmaker(
            bind=self.engine, expire_on_commit=False, autoflush=False
        )

    def init(self) -> None:
        Base.metadata.create_all(self.engine)
        if self.database_url.startswith("sqlite"):
            _apply_sqlite_migrations(self.engine)

    def ping(self) -> bool:
        with self.engine.connect() as connection:
            connection.execute(select(1))
        return True

    def session(self) -> Iterator[Session]:
        session = self.session_factory()
        try:
            yield session
        finally:
            session.close()


# create_all 只建新表，不会给已存在的表补列；新增字段统一在此登记。
_SQLITE_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    "evaluation_sample_results": {
        "retrieval_trace": "JSON DEFAULT '{}'",
        "rerank_ms": "INTEGER DEFAULT 0",
    },
    "chunks": {
        "metadata": "JSON DEFAULT '{}'",
    },
}


def _apply_sqlite_migrations(engine: Engine) -> None:
    with engine.begin() as connection:
        for table, columns in _SQLITE_ADDED_COLUMNS.items():
            existing = {
                row[1]
                for row in connection.exec_driver_sql(
                    f"PRAGMA table_info({table})"
                ).fetchall()
            }
            for name, definition in columns.items():
                if name not in existing:
                    connection.exec_driver_sql(
                        f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                    )
        # 旧库可能因并发竞态残留多个活动任务，先收敛为一个再建唯一索引。
        connection.exec_driver_sql(
            """
            UPDATE tasks
            SET status = 'failed',
                stage = 'interrupted',
                message = '任务中断',
                error_message = '重复的活动任务已自动终止'
            WHERE status IN ('pending', 'running')
              AND rowid NOT IN (
                  SELECT MAX(rowid) FROM tasks
                  WHERE status IN ('pending', 'running')
                  GROUP BY document_id
              )
            """
        )
        connection.exec_driver_sql(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_tasks_active_document
            ON tasks(document_id)
            WHERE status IN ('pending', 'running')
            """
        )


def _ensure_sqlite_parent(database_url: str) -> None:
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    path = Path(database_url[len(prefix) :])
    if path.name and str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)


def _configure_sqlite(dbapi_connection, connection_record) -> None:  # type: ignore[no-untyped-def]
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()
