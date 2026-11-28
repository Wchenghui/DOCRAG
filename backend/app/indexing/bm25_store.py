from __future__ import annotations

import json
import os
import pickle
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import jieba
import numpy as np
from rank_bm25 import BM25L

from app.core.config import (
    BM25_ALGORITHM,
    BM25_TOKENIZER_VERSION,
    stable_hash,
)
from app.core.errors import AppError
from app.core.logging import get_logger

logger = get_logger(__name__)

BM25_MANIFEST_VERSION = 2
BM25_INDEX_FILE = "bm25.pkl"
BM25_MANIFEST_FILE = "bm25_manifest.json"

jieba.setLogLevel(20)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[a-z0-9][a-z0-9.%+\-_/]*")
_STOPWORDS = {
    "以及",
    "并且",
    "或者",
    "由于",
    "对于",
    "关于",
    "根据",
    "按照",
    "通过",
    "进行",
    "可以",
    "需要",
    "我们",
    "他们",
    "它们",
    "其中",
    "但是",
    "然而",
    "因此",
    "此外",
}


def tokenize(text: str) -> list[str]:
    """用 jieba 搜索模式分词，保留中文词和数字/单位，过滤虚词与标点。"""
    tokens: list[str] = []
    for raw in jieba.lcut_for_search(text or ""):
        token = raw.strip().lower()
        if not token:
            continue
        if _ALNUM_RE.fullmatch(token):
            tokens.append(token)
        elif _CJK_RE.fullmatch(token) and len(token) >= 2 and token not in _STOPWORDS:
            tokens.append(token)
    return tokens


class BM25IndexStore:
    def __init__(self, indexes_dir: Path) -> None:
        self.indexes_dir = indexes_dir
        # 评测会对同一文档连续检索，缓存避免每次查询都读取 pickle 并重建统计。
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def document_dir(self, document_id: str) -> Path:
        if not document_id or Path(document_id).name != document_id:
            raise AppError("文档 ID 不合法", code="invalid_document_id", status_code=400)
        return self.indexes_dir / document_id

    def build(
        self,
        document_id: str,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        *,
        chunker_version: str,
    ) -> dict[str, Any]:
        if not chunk_ids or not texts:
            raise AppError(
                "没有可建立 BM25 索引的切片",
                code="no_indexable_chunks",
                status_code=400,
            )
        if len(chunk_ids) != len(texts):
            raise AppError(
                "切片 ID 与文本数量不一致",
                code="bm25_input_mismatch",
                status_code=500,
            )
        tokenized = [tokenize(text) for text in texts]
        # BM25L 的 IDF 恒为正，且未命中词项的文档得分为 0；
        # 相比 BM25Okapi 不会因高频词出现负分，相比 BM25Plus 不会给未命中项兜底正分。
        bm25 = BM25L(tokenized)

        directory = self.document_dir(document_id)
        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / BM25_INDEX_FILE
        manifest_path = directory / BM25_MANIFEST_FILE
        tmp_index = directory / f"{BM25_INDEX_FILE}.tmp"
        tmp_manifest = directory / f"{BM25_MANIFEST_FILE}.tmp"

        payload = {
            "version": BM25_MANIFEST_VERSION,
            "tokenizer": BM25_TOKENIZER_VERSION,
            "algorithm": BM25_ALGORITHM,
            "chunk_ids": list(chunk_ids),
            "tokenized": tokenized,
            "bm25": bm25,
        }
        manifest = {
            "manifest_version": BM25_MANIFEST_VERSION,
            "document_id": document_id,
            "chunk_count": len(chunk_ids),
            "chunk_ids_fingerprint": stable_hash(list(chunk_ids)),
            # 切片 ID 可能不变而正文变化，必须单独指纹化正文集合。
            "corpus_fingerprint": _corpus_fingerprint(chunk_ids, texts),
            "tokenizer": BM25_TOKENIZER_VERSION,
            "algorithm": BM25_ALGORITHM,
            "chunker_version": chunker_version,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        with tmp_index.open("wb") as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        with tmp_manifest.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, ensure_ascii=False, indent=2)
        os.replace(tmp_index, index_path)
        os.replace(tmp_manifest, manifest_path)

        with self._lock:
            self._cache[str(index_path)] = (index_path.stat().st_mtime, payload)
        logger.info(
            "bm25 index built document=%s chunks=%s tokenizer=%s",
            document_id,
            len(chunk_ids),
            BM25_TOKENIZER_VERSION,
        )
        return manifest

    def manifest(self, document_id: str) -> dict[str, Any] | None:
        path = self.document_dir(document_id) / BM25_MANIFEST_FILE
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except (OSError, ValueError) as exc:
            logger.warning("failed to read bm25 manifest %s: %s", path, exc)
            return None
        return data

    def exists(self, document_id: str) -> bool:
        manifest = self.manifest(document_id)
        return (
            manifest is not None
            and manifest.get("manifest_version") == BM25_MANIFEST_VERSION
            and manifest.get("tokenizer") == BM25_TOKENIZER_VERSION
            and manifest.get("algorithm") == BM25_ALGORITHM
            and (self.document_dir(document_id) / BM25_INDEX_FILE).is_file()
        )

    def search(
        self, document_id: str, query: str, top_k: int
    ) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        payload = self._load(document_id)
        scores = np.asarray(payload["bm25"].get_scores(tokens), dtype=np.float32)
        chunk_ids: list[str] = payload["chunk_ids"]
        limit = max(1, min(top_k, len(chunk_ids)))
        order = np.argsort(-scores, kind="stable")
        results: list[tuple[str, float]] = []
        for position in order:
            score = float(scores[position])
            # 分数按降序排列，出现非正分即可停止；0 分表示没有有效词项命中。
            if score <= 0:
                break
            results.append((str(chunk_ids[position]), score))
            if len(results) >= limit:
                break
        return results

    def delete(self, document_id: str) -> None:
        directory = self.document_dir(document_id)
        for name in (BM25_INDEX_FILE, BM25_MANIFEST_FILE):
            path = directory / name
            if path.exists():
                path.unlink()
        with self._lock:
            self._cache.pop(str(directory / BM25_INDEX_FILE), None)

    def _load(self, document_id: str) -> dict[str, Any]:
        manifest = self.manifest(document_id)
        if manifest is None:
            raise AppError(
                "BM25 索引不存在，请重新索引",
                code="bm25_index_missing",
                status_code=409,
                details={"document_id": document_id},
            )
        if (
            manifest.get("manifest_version") != BM25_MANIFEST_VERSION
            or manifest.get("tokenizer") != BM25_TOKENIZER_VERSION
            or manifest.get("algorithm") != BM25_ALGORITHM
        ):
            raise AppError(
                "BM25 索引版本与当前分词规则不一致，请重新索引",
                code="bm25_index_stale",
                status_code=409,
                details={"document_id": document_id},
            )
        index_path = self.document_dir(document_id) / BM25_INDEX_FILE
        if not index_path.is_file():
            raise AppError(
                "BM25 索引文件缺失，请重新索引",
                code="bm25_index_missing",
                status_code=409,
                details={"document_id": document_id},
            )
        mtime = index_path.stat().st_mtime
        with self._lock:
            cached = self._cache.get(str(index_path))
        if cached is not None and cached[0] == mtime:
            return cached[1]
        try:
            with index_path.open("rb") as file:
                payload = pickle.load(file)
        except (OSError, pickle.UnpicklingError, EOFError, AttributeError) as exc:
            logger.warning("failed to load bm25 index %s: %s", index_path, exc)
            raise AppError(
                "BM25 索引损坏，请重新索引",
                code="bm25_index_invalid",
                status_code=409,
                details={"document_id": document_id},
            ) from exc
        if not isinstance(payload, dict) or "bm25" not in payload:
            raise AppError(
                "BM25 索引内容不完整，请重新索引",
                code="bm25_index_invalid",
                status_code=409,
                details={"document_id": document_id},
            )
        with self._lock:
            self._cache[str(index_path)] = (mtime, payload)
        return payload

    def rebind_chunk_ids(
        self, document_id: str, chunk_ids: Sequence[str]
    ) -> bool:
        """校验磁盘索引的切片映射是否与数据库一致，供懒加载时判断是否重建。"""
        manifest = self.manifest(document_id)
        if manifest is None:
            return False
        return (
            manifest.get("chunk_count") == len(chunk_ids)
            and manifest.get("chunk_ids_fingerprint")
            == stable_hash(list(chunk_ids))
        )

    def matches(
        self,
        document_id: str,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        *,
        chunker_version: str,
    ) -> bool:
        """判断磁盘索引是否与当前切片正文、顺序和切片器版本完全一致。"""
        manifest = self.manifest(document_id)
        if manifest is None:
            return False
        if (
            manifest.get("manifest_version") != BM25_MANIFEST_VERSION
            or manifest.get("tokenizer") != BM25_TOKENIZER_VERSION
            or manifest.get("algorithm") != BM25_ALGORITHM
            or manifest.get("chunker_version") != chunker_version
        ):
            return False
        if len(chunk_ids) != len(texts):
            return False
        return manifest.get("corpus_fingerprint") == _corpus_fingerprint(
            chunk_ids, texts
        )


def _corpus_fingerprint(chunk_ids: Sequence[str], texts: Sequence[str]) -> str:
    # 同时绑定 ID 与正文：重排顺序或任一文本变化都会得到不同指纹。
    return stable_hash(
        [f"{chunk_id}\x1f{text}" for chunk_id, text in zip(chunk_ids, texts)]
    )
