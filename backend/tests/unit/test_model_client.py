from __future__ import annotations

import httpx
import openai
import pytest

from app.core.errors import AppError
from app.models._client import resolve_client, to_app_error


def test_resolve_client_unknown_provider(test_settings) -> None:
    with pytest.raises(AppError) as exc_info:
        resolve_client(test_settings, "nope")
    assert exc_info.value.code == "unsupported_provider"
    assert exc_info.value.status_code == 500


def test_resolve_client_missing_key(test_settings, monkeypatch) -> None:
    monkeypatch.delenv("AGI_API_KEY", raising=False)
    with pytest.raises(AppError) as exc_info:
        resolve_client(test_settings, "agicto")
    assert exc_info.value.code == "provider_not_configured"
    assert exc_info.value.status_code == 503


def test_resolve_client_builds_openai_client(test_settings, monkeypatch) -> None:
    monkeypatch.setenv("AGI_API_KEY", "sk-test")
    client = resolve_client(test_settings, "agicto")
    assert isinstance(client, openai.OpenAI)
    assert str(client.base_url) == "https://api.agicto.cn/v1/"
    assert client.api_key == "sk-test"


def test_to_app_error_wraps_api_status_error() -> None:
    exc = openai.APIStatusError(
        "bad gateway",
        response=httpx.Response(
            502,
            request=httpx.Request(
                "POST", "https://api.agicto.cn/v1/chat/completions"
            ),
        ),
        body=None,
    )
    error = to_app_error(exc, code="generation_failed", prefix="生成失败")
    assert error.code == "generation_failed"
    assert error.status_code == 502
    assert "502" in error.message


def test_to_app_error_wraps_generic_exception() -> None:
    error = to_app_error(
        RuntimeError("boom"), code="generation_failed", prefix="生成失败"
    )
    assert error.code == "generation_failed"
    assert error.status_code == 502
    assert "boom" in error.message


def test_to_app_error_passes_app_error_through() -> None:
    original = AppError(
        "未配置 AGI_API_KEY", code="provider_not_configured", status_code=503
    )
    assert (
        to_app_error(original, code="embedding_failed", prefix="Embedding 调用失败")
        is original
    )
