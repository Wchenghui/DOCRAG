from __future__ import annotations

import sqlite3
from pathlib import Path

from app.db.session import Database


def test_init_adds_retrieval_trace_column_to_existing_sqlite(tmp_path: Path) -> None:
    database_path = tmp_path / "onerag.db"
    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE evaluation_sample_results (
            evaluation_id TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            PRIMARY KEY (evaluation_id, sample_id)
        )
        """
    )
    connection.commit()
    connection.close()

    database = Database(f"sqlite:///{database_path.as_posix()}")
    database.init()

    connection = sqlite3.connect(database_path)
    columns = {
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(evaluation_sample_results)"
        ).fetchall()
    }
    connection.close()
    assert "retrieval_trace" in columns
    assert "rerank_ms" in columns
