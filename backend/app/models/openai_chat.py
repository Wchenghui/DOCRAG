from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import openai

from app.core.config import ChatConfig, JudgeConfig, Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.models._client import resolve_client, to_app_error

logger = get_logger(__name__)

# 思考过程可能非常长，日志里截断保留前段即可。
RAW_REASONING_LOG_CHARS = 4000


class OpenAIChat:
    provider = "openai_compatible"

    def __init__(
        self,
        settings: Settings,
        config: ChatConfig | JudgeConfig | None = None,
    ) -> None:
        config = config or settings.app.models.chat
        self._settings = settings
        self.provider_name = config.provider
        self.model_name = config.name
        self.temperature = config.temperature
        # 客户端惰性构造：未配置密钥时应用仍能启动，调用时才报 503。
        self._client: openai.OpenAI | None = None

    def _get_client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = resolve_client(self._settings, self.provider_name)
        return self._client

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        contents: list[str] = []
        reasonings: list[str] = []
        try:
            response_stream = self._get_client().chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=True,
                temperature=self.temperature,
            )
        except Exception as exc:
            raise to_app_error(exc, code="generation_failed", prefix="生成失败") from exc
        for chunk in response_stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            content = delta.content or ""
            if content:
                contents.append(content)
                reasonings.append(_delta_reasoning(delta))
                yield content
        _log_raw_output(self.model_name, "".join(contents), "".join(reasonings))

    def complete(self, messages: list[dict[str, str]]) -> str:
        try:
            response = self._get_client().chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=False,
                temperature=self.temperature,
            )
        except Exception as exc:
            raise to_app_error(exc, code="generation_failed", prefix="生成失败") from exc
        message = response.choices[0].message
        content = message.content or ""
        if not content:
            raise AppError("模型返回空回答", code="empty_generation", status_code=502)
        _log_raw_output(self.model_name, content, _delta_reasoning(message))
        return content


def _delta_reasoning(message: Any) -> str:
    # qwen 思考模型的 reasoning_content 不是 OpenAI 标准字段，SDK 放进 model_extra。
    extra = getattr(message, "model_extra", None) or {}
    reasoning = extra.get("reasoning_content") or ""
    return str(reasoning or "")


def _log_raw_output(model_name: str, content: str, reasoning: str) -> None:
    # 记录模型原始返回（含思考过程），页面展示只用了其中 content 部分。
    if len(reasoning) > RAW_REASONING_LOG_CHARS:
        reasoning = reasoning[:RAW_REASONING_LOG_CHARS] + "…(已截断)"
    lines = [
        "===== 模型原始输出 =====",
        f"模型：{model_name}",
        "",
        "回答正文 content：",
        content,
        "",
        "思考过程 reasoning_content：",
        reasoning,
        "===== 模型原始输出结束 =====",
    ]
    logger.info("\n".join(lines))
