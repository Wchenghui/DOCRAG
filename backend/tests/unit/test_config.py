from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from app.core.config import (
    EXAMPLE_CONFIG_PATH,
    EnhancementSettings,
    RerankSettings,
    SmallToBigSettings,
    load_settings,
)

ENV_KEYS = [
    "ONERAG_CONFIG",
    "MINERU_MODE",
    "MINERU_FALLBACK_ENABLED",
    "ONERAG_EMBEDDING_MODEL",
    "ONERAG_EMBEDDING_DIM",
    "ONERAG_CHAT_MODEL",
    "ONERAG_JUDGE_MODEL",
    "ONERAG_RERANK_MODEL",
    "ONERAG_VISION_MODEL",
    "AGI_API_KEY",
    "ONERAG_DATA_DIR",
    "ONERAG_DATABASE_URL",
    "MINERU_MAX_PAGES",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _write_config(path: Path, mode: str = "local") -> None:
    path.write_text(
        f"""
providers:
  agicto:
    base_url: https://api.agicto.cn/v1
    api_key_env: AGI_API_KEY
parser:
  provider: mineru
  mode: {mode}
  fallback_enabled: false
models:
  embedding:
    provider: agicto
    name: text-embedding-v4
    dimension: 1024
  chat:
    provider: agicto
    name: qwen3.8-flash
    temperature: 0.1
  judge:
    provider: agicto
    name: cs-deepseek-v4-pro-0813
    temperature: 0.0
  reranker:
    provider: agicto
    name: qwen3-rerank
""",
        encoding="utf-8",
    )


def test_load_example_config() -> None:
    settings = load_settings(EXAMPLE_CONFIG_PATH)
    assert settings.app.parser.mode == "local"
    assert settings.app.models.embedding.dimension == 1024
    assert settings.app.models.judge.name == "cs-deepseek-v4-pro-0813"
    assert settings.app.models.judge.temperature == 0.0
    assert settings.chunker.target_chars > settings.chunker.overlap_chars
    assert settings.mineru_max_pages == 200
    assert settings.mineru_max_file_mb == 200


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="配置文件不存在"):
        load_settings(tmp_path / "missing.yaml")


def test_default_local_command_uses_mineru_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "config.yaml"
    _write_config(config_path)
    monkeypatch.setattr("app.core.config._load_dotenv", lambda: None)
    monkeypatch.delenv("MINERU_LOCAL_COMMAND", raising=False)

    settings = load_settings(config_path)

    assert settings.mineru_local_command == (
        "mineru-kit parse {input} --output {output} --format zip"
    )


def test_env_overrides_use_onerag_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "config.yaml"
    _write_config(config_path, mode="local")
    monkeypatch.setenv("MINERU_MODE", "online")
    monkeypatch.setenv("ONERAG_EMBEDDING_DIM", "768")
    monkeypatch.setenv("ONERAG_CHAT_MODEL", "qwen-max")
    monkeypatch.setenv("ONERAG_JUDGE_MODEL", "custom-judge")
    monkeypatch.setenv("ONERAG_RERANK_MODEL", "custom-rerank")
    monkeypatch.setenv("ONERAG_VISION_MODEL", "custom-vision")

    settings = load_settings(config_path)

    assert settings.app.parser.mode == "online"
    assert settings.app.models.embedding.dimension == 768
    assert settings.app.models.chat.name == "qwen-max"
    assert settings.app.models.judge.name == "custom-judge"
    assert settings.app.models.reranker.name == "custom-rerank"
    assert settings.app.models.vision.name == "custom-vision"


def test_invalid_env_dimension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    _write_config(config_path)
    monkeypatch.setenv("ONERAG_EMBEDDING_DIM", "not-a-number")
    with pytest.raises(ValueError, match="ONERAG_EMBEDDING_DIM"):
        load_settings(config_path)


def test_providers_parsed_and_key_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
providers:
  agicto:
    base_url: https://api.agicto.cn/v1
    api_key_env: AGI_API_KEY
models:
  embedding:
    provider: agicto
    name: text-embedding-v4
    dimension: 1024
""",
        encoding="utf-8",
    )
    settings = load_settings(config_path)
    assert settings.app.providers["agicto"].base_url == "https://api.agicto.cn/v1"
    assert settings.api_key_for("agicto") == ""
    assert settings.api_key_for("unknown") == ""
    monkeypatch.setenv("AGI_API_KEY", "sk-test")
    assert settings.api_key_for("agicto") == "sk-test"


def test_load_example_config_providers() -> None:
    settings = load_settings(EXAMPLE_CONFIG_PATH)
    assert settings.app.providers["agicto"].base_url == "https://api.agicto.cn/v1"
    assert settings.app.models.chat.provider == "agicto"


def test_public_config_redacts_secrets(settings_with_keys) -> None:
    payload = json.dumps(settings_with_keys.public_config(), ensure_ascii=False)
    assert "sk-test-secret" not in payload
    assert "mineru-test-secret" not in payload
    assert settings_with_keys.public_config()["capabilities"]["models_configured"]


def test_unknown_model_provider_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
providers:
  agicto:
    base_url: https://api.agicto.cn/v1
    api_key_env: AGI_API_KEY
models:
  embedding:
    provider: nope
    name: text-embedding-v4
    dimension: 1024
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="未注册"):
        load_settings(config_path)


def test_missing_key_marks_models_not_configured(test_settings) -> None:
    public = test_settings.public_config()
    assert public["capabilities"]["models_configured"] is False


def test_query_hash_stable_and_sensitive(test_settings, settings_with_keys) -> None:
    first = test_settings.query_config_hash({"enable_streaming": True, "enable_bm25": False})
    second = test_settings.query_config_hash({"enable_bm25": False, "enable_streaming": True})
    assert first == second

    changed = settings_with_keys.query_config_hash(
        {"enable_streaming": True, "enable_bm25": False}
    )
    assert changed == first

    with_bm25 = test_settings.query_config_hash(
        {"enable_streaming": True, "enable_bm25": True}
    )
    assert with_bm25 != first


def test_config_snapshot_includes_bm25_settings(test_settings) -> None:
    snapshot = test_settings.config_snapshot({"enable_bm25": True})

    assert snapshot["features"]["enable_bm25"] is True
    assert snapshot["bm25"]["rrf_k"] == 60
    assert snapshot["bm25"]["candidate_multiplier"] == 4
    assert snapshot["bm25"]["tokenizer"] == "jieba-search-v1"
    assert test_settings.public_config()["bm25"]["rrf_k"] == 60


def test_index_signature_changes_with_embedding_model(test_settings) -> None:
    before = test_settings.index_signature()
    assert before == test_settings.index_signature()

    test_settings.app.models.embedding = test_settings.app.models.embedding.model_copy(
        update={"name": "other-model"}
    )
    assert test_settings.index_signature() != before


def test_index_signature_changes_with_embedding_text_version(
    test_settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = test_settings.index_signature()
    monkeypatch.setattr("app.core.config.EMBEDDING_TEXT_VERSION", "test-version")
    assert test_settings.index_signature() != before


def test_small_to_big_settings_in_hash_and_snapshot(test_settings) -> None:
    features = {"enable_streaming": True, "enable_small_to_big": True}
    snapshot = test_settings.config_snapshot(features)[
        "small_to_big"
    ]
    assert snapshot["parent_target_chars"] == 1500
    assert snapshot["section_depth"] == 1
    assert test_settings.public_config()["small_to_big"]["parent_target_chars"] == 1500

    changed = dataclasses.replace(
        test_settings,
        small_to_big=SmallToBigSettings(parent_target_chars=900),
    )
    assert changed.query_config_hash(features) != test_settings.query_config_hash(
        features
    )


def test_small_to_big_settings_do_not_invalidate_index(test_settings) -> None:
    # 父片段在查询时由已存子片段派生，不参与向量索引，调整分组预算无需重建索引。
    changed = dataclasses.replace(
        test_settings,
        small_to_big=SmallToBigSettings(parent_target_chars=900),
    )
    assert changed.index_signature() == test_settings.index_signature()


def test_rerank_settings_in_hash_and_snapshot(test_settings) -> None:
    features = {"enable_streaming": True, "enable_rerank": True}
    snapshot = test_settings.config_snapshot(features, retrieval_top_k=4)
    assert snapshot["reranker_model"]["name"] == "qwen3-rerank"
    assert snapshot["rerank"]["candidate_multiplier"] == 4
    assert snapshot["rerank"]["max_doc_chars"] == 2000
    assert snapshot["retrieval_top_k"] == 4
    public = test_settings.public_config()
    assert public["models"]["reranker"]["name"] == "qwen3-rerank"
    assert public["rerank"]["candidate_multiplier"] == 4

    changed = dataclasses.replace(
        test_settings,
        rerank=RerankSettings(candidate_multiplier=2),
    )
    assert changed.query_config_hash(features) != test_settings.query_config_hash(
        features
    )
    # 重排只影响查询链路，调整候选倍数不需要重建索引。
    assert changed.index_signature() == test_settings.index_signature()


def test_vision_and_enhancement_settings_in_hash_and_snapshot(test_settings) -> None:
    features = {
        "enable_streaming": True,
        "enable_table_enhancement": True,
        "enable_image_enhancement": True,
    }
    snapshot = test_settings.config_snapshot(features)
    assert snapshot["vision_model"]["name"] == "qwen3-vl-plus"
    assert snapshot["enhancement"]["max_images_per_request"] == 4
    assert snapshot["enhancement"]["image_description_chars"] == 600
    public = test_settings.public_config()
    assert public["models"]["vision"]["name"] == "qwen3-vl-plus"
    assert public["enhancement"]["image_prompt_version"] == "v1"

    changed = dataclasses.replace(
        test_settings,
        enhancement=EnhancementSettings(max_images_per_request=2),
    )
    assert changed.query_config_hash(features) != test_settings.query_config_hash(
        features
    )
    # 增强只在查询期生效，调整预算或模型不需要重建文档索引。
    assert changed.index_signature() == test_settings.index_signature()


def test_judge_settings_do_not_affect_chat_query_or_index(test_settings) -> None:
    features = {"enable_streaming": True, "enable_bm25": True}
    query_hash = test_settings.query_config_hash(features)
    index_signature = test_settings.index_signature()

    test_settings.app.models.judge = test_settings.app.models.judge.model_copy(
        update={"name": "another-judge", "temperature": 0.5}
    )

    assert test_settings.query_config_hash(features) == query_hash
    assert test_settings.index_signature() == index_signature


def test_retrieval_top_k_only_changes_query_hash(test_settings) -> None:
    features = {"enable_streaming": True}
    before = test_settings.index_signature()
    default_hash = test_settings.query_config_hash(features)
    assert default_hash == test_settings.query_config_hash(
        features, retrieval_top_k=8
    )
    assert test_settings.query_config_hash(
        features, retrieval_top_k=4
    ) != default_hash
    assert test_settings.index_signature() == before
