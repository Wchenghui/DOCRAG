from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import AppError
from app.indexing.bm25_store import (
    BM25_TOKENIZER_VERSION,
    BM25IndexStore,
    tokenize,
)


def test_tokenize_keeps_chinese_terms_and_numbers() -> None:
    tokens = tokenize("中芯国际2024年营业收入578亿元，同比增长27.7%。")

    assert "2024" in tokens
    assert "578" in tokens
    assert "27.7%" in tokens
    assert "营业收入" in tokens or {"营业", "收入"} <= set(tokens)
    assert "，" not in tokens
    assert "。" not in tokens
    # 单个汉字多为“年/的/为”等虚词，进入 BM25 只会增加噪声。
    assert "年" not in tokens


def test_build_search_and_reload(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")
    manifest = store.build(
        "doc_1",
        ["c1", "c2", "c3"],
        [
            "中芯国际2024年实现营业收入578亿元。",
            "2024年研发投入54.5亿元，占收入比例9.4%。",
            "公司面临的主要风险包括行业周期波动。",
        ],
        chunker_version="v3",
    )

    assert manifest["tokenizer"] == BM25_TOKENIZER_VERSION
    assert manifest["chunk_count"] == 3
    assert store.manifest("doc_1") is not None

    results = store.search("doc_1", "营业收入是多少？", top_k=2)
    assert results
    assert results[0][0] == "c1"
    assert results[0][1] > 0

    # 新实例只能从磁盘读取，验证持久化不依赖进程内缓存。
    reloaded = BM25IndexStore(tmp_path / "indexes")
    assert reloaded.search("doc_1", "研发投入", top_k=1)[0][0] == "c2"


def test_search_missing_index_raises(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")

    with pytest.raises(AppError) as error:
        store.search("doc_missing", "营业收入", top_k=3)

    assert error.value.code == "bm25_index_missing"


def test_build_rejects_mismatched_inputs(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")

    with pytest.raises(AppError) as error:
        store.build(
            "doc_1",
            ["c1", "c2"],
            ["only one text"],
            chunker_version="v3",
        )

    assert error.value.code == "bm25_input_mismatch"


def test_empty_query_returns_no_hits(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")
    store.build("doc_1", ["c1"], ["营业收入578亿元"], chunker_version="v3")

    assert store.search("doc_1", "，。！？", top_k=3) == []


def test_matches_detects_text_or_chunker_changes(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")
    store.build("doc_1", ["c1", "c2"], ["旧文本", "另一段"], chunker_version="v3")

    assert store.matches("doc_1", ["c1", "c2"], ["旧文本", "另一段"], chunker_version="v3")
    # 切片 ID 不变但正文被重新解析改写时，旧索引必须判为失效。
    assert not store.matches(
        "doc_1", ["c1", "c2"], ["新文本", "另一段"], chunker_version="v3"
    )
    assert not store.matches(
        "doc_1", ["c2", "c1"], ["另一段", "旧文本"], chunker_version="v3"
    )
    assert not store.matches("doc_1", ["c1", "c2"], ["旧文本", "另一段"], chunker_version="v4")


def test_stale_tokenizer_version_raises(tmp_path: Path) -> None:
    store = BM25IndexStore(tmp_path / "indexes")
    store.build("doc_1", ["c1"], ["营业收入578亿元"], chunker_version="v3")
    manifest_path = tmp_path / "indexes" / "doc_1" / "bm25_manifest.json"
    original = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(
        original.replace(BM25_TOKENIZER_VERSION, "old-tokenizer"),
        encoding="utf-8",
    )

    with pytest.raises(AppError) as error:
        store.search("doc_1", "营业收入", top_k=3)

    assert error.value.code == "bm25_index_stale"
