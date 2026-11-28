from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from app.core.errors import AppError
from app.core.logging import get_logger

logger = get_logger(__name__)

MANIFEST_VERSION = 1


class FaissIndexStore:
    def __init__(self, indexes_dir: Path) -> None:
        self.indexes_dir = indexes_dir

    def document_dir(self, document_id: str) -> Path:
        if not document_id or Path(document_id).name != document_id:
            raise AppError("文档 ID 不合法", code="invalid_document_id", status_code=400)
        return self.indexes_dir / document_id

    def build(
        self,
        document_id: str,
        chunk_ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        *,
        index_signature: str,
        embedding_model: str,
        chunker_version: str,
    ) -> dict[str, Any]:
        if not chunk_ids or not vectors:
            raise AppError(
                "没有可索引的切片", code="no_indexable_chunks", status_code=400
            )
        if len(chunk_ids) != len(vectors):
            raise AppError(
                "切片数量与向量数量不一致",
                code="index_input_mismatch",
                status_code=500,
            )
        dimensions = {len(vector) for vector in vectors}
        if len(dimensions) != 1 or 0 in dimensions:
            raise AppError(
                "向量维度不一致", code="index_input_mismatch", status_code=500
            )
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunk_ids):
            raise AppError(
                "向量矩阵形状不合法", code="index_input_mismatch", status_code=500
            )
        dimension = int(matrix.shape[1])
        matrix = _normalize_rows(matrix)

        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)

        directory = self.document_dir(document_id)
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / "index.faiss"
        manifest_path = directory / "manifest.json"
        tmp_index = directory / "index.faiss.tmp"
        tmp_manifest = directory / "manifest.json.tmp"

        faiss.write_index(index, str(tmp_index))
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "document_id": document_id,
            "chunk_ids": list(chunk_ids),
            "count": len(chunk_ids),
            "dimension": dimension,
            "index_signature": index_signature,
            "embedding_model": embedding_model,
            "chunker_version": chunker_version,
            "faiss_index_type": "IndexFlatIP",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with tmp_manifest.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)

        os.replace(tmp_index, index_path)
        os.replace(tmp_manifest, manifest_path)
        logger.info(
            "faiss index built document=%s vectors=%s dimension=%s",
            document_id,
            len(chunk_ids),
            dimension,
        )
        return manifest

    def manifest(self, document_id: str) -> dict[str, Any] | None:
        path = self.document_dir(document_id) / "manifest.json"
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, ValueError) as exc:
            logger.warning("failed to read faiss manifest %s: %s", path, exc)
            return None
        if data.get("manifest_version") != MANIFEST_VERSION:
            logger.warning("unsupported faiss manifest version: %s", path)
            return None
        return data

    def search(
        self, document_id: str, query_vector: Sequence[float], top_k: int
    ) -> list[tuple[str, float]]:
        manifest = self.manifest(document_id)
        if manifest is None:
            raise AppError(
                "文档索引不存在，请先重新索引",
                code="index_missing",
                status_code=409,
                details={"document_id": document_id},
            )
        index_path = self.document_dir(document_id) / "index.faiss"
        if not index_path.is_file():
            raise AppError(
                "文档索引文件缺失，请重新索引",
                code="index_missing",
                status_code=409,
                details={"document_id": document_id},
            )
        index = faiss.read_index(str(index_path))
        chunk_ids = manifest.get("chunk_ids") or []
        if index.ntotal != len(chunk_ids):
            raise AppError(
                "索引与切片映射不一致，请重新索引",
                code="index_inconsistent",
                status_code=409,
                details={"document_id": document_id},
            )
        if index.d != len(query_vector):
            raise AppError(
                "查询向量维度与索引不一致，请重新索引",
                code="index_dimension_mismatch",
                status_code=409,
                details={"document_id": document_id},
            )

        array = np.asarray([query_vector], dtype=np.float32)
        array = _normalize_rows(array)
        k = max(1, min(top_k, len(chunk_ids)))
        scores, positions = index.search(array, k)
        results: list[tuple[str, float]] = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0 or position >= len(chunk_ids):
                continue
            results.append((str(chunk_ids[position]), float(score)))
        return results

    def delete(self, document_id: str) -> None:
        directory = self.document_dir(document_id)
        if not directory.exists():
            return
        for name in ("index.faiss", "manifest.json"):
            path = directory / name
            if path.exists():
                path.unlink()
        try:
            directory.rmdir()
        except OSError:
            pass


def vectors_dimension(vectors: Sequence[Sequence[float]]) -> int:
    if not vectors:
        return 0
    return len(vectors[0])


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)
