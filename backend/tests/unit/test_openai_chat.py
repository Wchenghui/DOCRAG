from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest

from app.core.errors import AppError
from app.db.session import Database
from app.models.openai_chat import RAW_REASONING_LOG_CHARS, OpenAIChat
from app.services import build_services


def _delta(content: str = "", reasoning: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        content=content, model_extra={"reasoning_content": reasoning}
    )


def _chunk(content: str = "", reasoning: str = "") -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(delta=_delta(content, reasoning))])


def _completion(content: str, reasoning: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    model_extra={"reasoning_content": reasoning},
                )
            )
        ]
    )


class _FakeCompletions:
    def __init__(self, *, stream_chunks=None, completion=None) -> None:
        self.stream_chunks = stream_chunks or []
        self.completion = completion
        self.calls: list[dict] = []

    def create(self, **kwargs) -> object:
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter(self.stream_chunks)
        if isinstance(self.completion, Exception):
            raise self.completion
        return self.completion


def _raw_block(caplog) -> str:
    return next(
        record.message
        for record in caplog.records
        if record.message.startswith("===== 模型原始输出 =====")
    )


@pytest.fixture
def fake_chat():
    return _FakeCompletions(completion=_completion("回答内容[1]", reasoning="思考过程"))


@pytest.fixture
def chat(settings_with_keys, monkeypatch, fake_chat):
    # 默认模型名在 Task 7 才切换，这里显式设置以便断言。
    settings_with_keys.app.models.chat.name = "qwen3.8-flash"
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake_chat))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )
    return OpenAIChat(settings_with_keys)


def test_complete_returns_content_and_logs_raw_output(
    chat, fake_chat, caplog
) -> None:
    with caplog.at_level("INFO"):
        assert chat.complete([{"role": "user", "content": "q"}]) == "回答内容[1]"

    call = fake_chat.calls[0]
    assert call["model"] == "qwen3.8-flash"
    assert call["stream"] is False
    assert call["temperature"] == 0.1
    block = _raw_block(caplog)
    assert "回答正文 content：\n回答内容[1]" in block
    assert "思考过程 reasoning_content：\n思考过程" in block


def test_explicit_judge_config_uses_its_model_and_temperature(
    settings_with_keys, monkeypatch
) -> None:
    settings_with_keys.app.models.chat.name = "answer-model"
    settings_with_keys.app.models.judge.name = "cs-deepseek-v4-pro-0813"
    settings_with_keys.app.models.judge.temperature = 0.0
    fake = _FakeCompletions(completion=_completion("评审结果"))
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )

    judge = OpenAIChat(settings_with_keys, settings_with_keys.app.models.judge)
    assert judge.complete([{"role": "user", "content": "评分"}]) == "评审结果"
    assert fake.calls[0]["model"] == "cs-deepseek-v4-pro-0813"
    assert fake.calls[0]["temperature"] == 0.0


def test_build_services_constructs_independent_chat_and_judge(test_settings) -> None:
    test_settings.app.models.chat.name = "answer-model"
    test_settings.app.models.judge.name = "judge-model"
    services = build_services(test_settings, Database(test_settings.database_url))

    assert services.chat.model_name == "answer-model"
    assert services.judge.model_name == "judge-model"
    assert services.chat is not services.judge


def test_complete_empty_content_raises(settings_with_keys, monkeypatch) -> None:
    fake = _FakeCompletions(completion=_completion(""))
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )
    with pytest.raises(AppError) as exc_info:
        OpenAIChat(settings_with_keys).complete([{"role": "user", "content": "q"}])
    assert exc_info.value.code == "empty_generation"


def test_stream_yields_delta_contents_and_logs_once(
    settings_with_keys, monkeypatch, caplog
) -> None:
    fake = _FakeCompletions(
        stream_chunks=[
            _chunk("第一段", reasoning="思考1"),
            _chunk("第二段", reasoning="思考2"),
            _chunk(""),
        ]
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )

    with caplog.at_level("INFO"):
        parts = list(
            OpenAIChat(settings_with_keys).stream([{"role": "user", "content": "q"}])
        )

    assert parts == ["第一段", "第二段"]
    block = _raw_block(caplog)
    assert "回答正文 content：\n第一段第二段" in block
    assert "思考过程 reasoning_content：\n思考1思考2" in block


def test_stream_raises_generation_failed_on_api_error(
    settings_with_keys, monkeypatch
) -> None:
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
    fake = _FakeCompletions(completion=exc)
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )
    with pytest.raises(AppError) as exc_info:
        OpenAIChat(settings_with_keys).complete([{"role": "user", "content": "q"}])
    assert exc_info.value.code == "generation_failed"
    assert exc_info.value.status_code == 502
    assert "502" in exc_info.value.message


def test_raw_output_block_truncates_long_reasoning(
    settings_with_keys, monkeypatch, caplog
) -> None:
    fake = _FakeCompletions(completion=_completion("答", reasoning="思" * 5000))
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    monkeypatch.setattr(
        "app.models.openai_chat.resolve_client", lambda settings, provider: client
    )
    with caplog.at_level("INFO"):
        OpenAIChat(settings_with_keys).complete([{"role": "user", "content": "q"}])

    block = _raw_block(caplog)
    reasoning_line = block.split("思考过程 reasoning_content：\n", 1)[1].split("\n", 1)[0]
    assert reasoning_line.endswith("…(已截断)")
    assert len(reasoning_line) <= RAW_REASONING_LOG_CHARS + len("…(已截断)")
