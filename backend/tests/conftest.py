from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import AppConfig, Settings


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        root_dir=tmp_path,
        config_path=tmp_path / "config.yaml",
        data_dir=data_dir,
        database_url=f"sqlite:///{(data_dir / 'onerag.db').as_posix()}",
        app=AppConfig(),
        mineru_online_api_key="",
    )


@pytest.fixture
def settings_with_keys(
    test_settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> Settings:
    monkeypatch.setenv("AGI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("MINERU_ONLINE_API_KEY", "mineru-test-secret")
    return test_settings
