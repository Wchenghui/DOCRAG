from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import AppError
from app.indexing.faiss_store import FaissIndexStore


def test_build_and_search(tmp_path: Path) -> None:
    store = FaissIndexStore(tmp_path / "indexes")
    manifest = store.build(
        "doc_1",
        ["c1", "c2", "c3"],
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        index_signature="sig",
        embedding_model="fake",
        chunker_version="v1",
    )
    assert manifest["count"] == 3
    assert store.manifest("doc_1") is not None

    results = store.search("doc_1", [1.0, 0.1], top_k=2)
    assert results[0][0] == "c1"
    assert len(results) == 2
    assert results[0][1] > results[1][1]


def test_search_missing_index_raises(tmp_path: Path) -> None:
    store = FaissIndexStore(tmp_path / "indexes")
    with pytest.raises(AppError) as error:
        store.search("doc_missing", [1.0, 0.0], top_k=3)
    assert error.value.code == "index_missing"


def test_build_rejects_dimension_mismatch(tmp_path: Path) -> None:
    store = FaissIndexStore(tmp_path / "indexes")
    with pytest.raises(AppError) as error:
        store.build(
            "doc_1",
            ["c1", "c2"],
            [[1.0, 0.0], [1.0]],
            index_signature="sig",
            embedding_model="fake",
            chunker_version="v1",
        )
    assert error.value.code == "index_input_mismatch"
