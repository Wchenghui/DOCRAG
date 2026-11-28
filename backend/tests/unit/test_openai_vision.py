from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.errors import AppError
from app.models.openai_vision import OpenAIVision


def _completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class _FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[dict] = []

    def create(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        return _completion(self.content)


def _install(settings, monkeypatch, content: str = "图中展示了关键数据。"):
    fake = _FakeCompletions(content)
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_vision.resolve_client", lambda settings, provider: client
    )
    return fake


def test_describe_image_sends_base64_data_url(
    settings_with_keys, monkeypatch, tmp_path
) -> None:
    settings_with_keys.app.models.vision.name = "qwen3-vl-plus"
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"\xff\xd8\xfffakejpeg")
    fake = _install(settings_with_keys, monkeypatch)

    description = OpenAIVision(settings_with_keys).describe_image(
        image, prompt="描述这张图"
    )

    assert description == "图中展示了关键数据。"
    call = fake.calls[0]
    assert call["model"] == "qwen3-vl-plus"
    assert call["stream"] is False
    user_content = call["messages"][0]["content"]
    assert user_content[0] == {"type": "text", "text": "描述这张图"}
    assert user_content[1]["type"] == "image_url"
    url = user_content[1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert len(url) > len("data:image/jpeg;base64,")


def test_describe_image_empty_response_raises(
    settings_with_keys, monkeypatch, tmp_path
) -> None:
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x")
    _install(settings_with_keys, monkeypatch, content="")
    with pytest.raises(AppError) as exc_info:
        OpenAIVision(settings_with_keys).describe_image(image, prompt="描述")
    assert exc_info.value.code == "empty_vision_description"


def test_describe_image_missing_key_raises(
    test_settings, monkeypatch, tmp_path
) -> None:
    # 环境里存在真实 AGI_API_KEY 时，不清理会真的发起外部调用。
    monkeypatch.delenv("AGI_API_KEY", raising=False)
    test_settings.app.models.vision.provider = "agicto"
    image = tmp_path / "photo.jpg"
    image.write_bytes(b"x")
    with pytest.raises(AppError) as exc_info:
        OpenAIVision(test_settings).describe_image(image, prompt="描述")
    assert exc_info.value.code == "provider_not_configured"
