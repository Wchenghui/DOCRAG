from __future__ import annotations

from app.core.config import Settings
from app.core.errors import AppError
from app.domain.interfaces import DocumentParser
from app.ingestion.mineru.local import MinerULocalParser
from app.ingestion.mineru.online import MinerUOnlineParser


class ParserFactory:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def get(self, mode: str, *, document_id: str, file_name: str) -> DocumentParser:
        provider = self.settings.app.parser.provider.lower()
        if provider != "mineru":
            raise AppError(
                f"暂不支持的解析器提供方：{provider}",
                code="unsupported_parser_provider",
                status_code=500,
            )
        if mode == "online":
            return MinerUOnlineParser(
                self.settings, document_id=document_id, file_name=file_name
            )
        if mode == "local":
            return MinerULocalParser(
                self.settings, document_id=document_id, file_name=file_name
            )
        raise AppError(
            f"不支持的解析模式：{mode}",
            code="invalid_parser_mode",
            status_code=400,
        )

    def availability(self) -> dict[str, bool]:
        return {
            "local": self.settings.local_mineru_available(),
            "online": bool(self.settings.mineru_online_api_key),
        }
