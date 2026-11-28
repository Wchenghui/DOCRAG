from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.errors import AppError
from app.models.openai_embedding import OpenAIEmbedding


def _embedding_item(index: int, vector: list[float]) -> SimpleNamespace:
    return SimpleNamespace(index=index, embedding=vector)


class _FakeEmbeddings:
    def __init__(self, vectors_by_text: dict[str, list[float]]) -> None:
        self.vectors_by_text = vectors_by_text
        self.calls: list[dict] = []

    def create(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        items = [
            _embedding_item(i, self.vectors_by_text[text])
            for i, text in enumerate(kwargs["input"])
        ]
        return SimpleNamespace(data=items)


class _FakeClient:
    def __init__(self, embeddings: _FakeEmbeddings) -> None:
        self.embeddings = embeddings


def test_embed_documents_batches_and_sorts_by_index(
    settings_with_keys, monkeypatch
) -> None:
    # 默认值在 Task 7 才切换为 v4，这里显式设置以便提前断言。
    settings_with_keys.app.models.embedding.name = "text-embedding-v4"
    settings_with_keys.app.models.embedding.dimension = 4
    fake = _FakeEmbeddings({"a": [1.0, 2.0, 3.0, 4.0]})
    monkeypatch.setattr(
        "app.models.openai_embedding.resolve_client",
        lambda settings, provider: _FakeClient(fake),
    )
    embedder = OpenAIEmbedding(settings_with_keys)

    vectors = embedder.embed_documents(["a"])

    assert vectors == [[1.0, 2.0, 3.0, 4.0]]
    call = fake.calls[0]
    assert call["model"] == "text-embedding-v4"
    assert call["input"] == ["a"]
    assert "dimensions" not in call
    assert "text_type" not in call


def test_embed_query_returns_single_vector(settings_with_keys, monkeypatch) -> None:
    settings_with_keys.app.models.embedding.dimension = 4
    fake = _FakeEmbeddings({"q": [0.5, 0.5, 0.5, 0.5]})
    monkeypatch.setattr(
        "app.models.openai_embedding.resolve_client",
        lambda settings, provider: _FakeClient(fake),
    )
    embedder = OpenAIEmbedding(settings_with_keys)
    assert embedder.embed_query("q") == [0.5, 0.5, 0.5, 0.5]


def test_embed_empty_query_raises(settings_with_keys, monkeypatch) -> None:
    monkeypatch.setattr(
        "app.models.openai_embedding.resolve_client",
        lambda settings, provider: _FakeClient(_FakeEmbeddings({})),
    )
    embedder = OpenAIEmbedding(settings_with_keys)
    with pytest.raises(AppError) as exc_info:
        embedder.embed_query("   ")
    assert exc_info.value.code == "empty_query"


def test_dimension_mismatch_raises(settings_with_keys, monkeypatch) -> None:
    fake = _FakeEmbeddings({"a": [1.0, 2.0]})
    monkeypatch.setattr(
        "app.models.openai_embedding.resolve_client",
        lambda settings, provider: _FakeClient(fake),
    )
    embedder = OpenAIEmbedding(settings_with_keys)
    with pytest.raises(AppError) as exc_info:
        embedder.embed_documents(["a"])
    assert exc_info.value.code == "embedding_dimension_mismatch"


def test_missing_key_raises_provider_not_configured(test_settings, monkeypatch) -> None:
    def _raise(settings, provider):
        raise AppError(
            "未配置 AGI_API_KEY", code="provider_not_configured", status_code=503
        )

    monkeypatch.setattr("app.models.openai_embedding.resolve_client", _raise)
    embedder = OpenAIEmbedding(test_settings)
    with pytest.raises(AppError) as exc_info:
        embedder.embed_documents(["a"])
    assert exc_info.value.code == "provider_not_configured"
