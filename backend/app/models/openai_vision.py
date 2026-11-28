from __future__ import annotations

import base64
from pathlib import Path

import openai

from app.core.config import Settings
from app.core.errors import AppError
from app.models._client import resolve_client, to_app_error

_MIME_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class OpenAIVision:
    provider = "openai_compatible"

    def __init__(self, settings: Settings) -> None:
        config = settings.app.models.vision
        self._settings = settings
        self.provider_name = config.provider
        self.model_name = config.name
        # 客户端惰性构造：未配置密钥时应用仍能启动，调用时才报 503。
        self._client: openai.OpenAI | None = None

    def _get_client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = resolve_client(self._settings, self.provider_name)
        return self._client

    def describe_image(self, image_path: Path, *, prompt: str) -> str:
        mime = _MIME_BY_SUFFIX.get(image_path.suffix.lower(), "image/jpeg")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        # OpenAI 兼容多模态用 base64 data URL；DashScope 原生的 file:// URI 不被接受。
        data_url = f"data:{mime};base64,{encoded}"
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
        try:
            response = self._get_client().chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=False,
            )
        except Exception as exc:
            raise to_app_error(exc, code="vision_failed", prefix="图片理解失败") from exc
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise AppError(
                "视觉模型返回空描述",
                code="empty_vision_description",
                status_code=502,
            )
        return text
