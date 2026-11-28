from __future__ import annotations

import asyncio
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.schemas import ParsedDocument
from app.ingestion.mineru.artifacts import extract_output_archives, find_artifacts
from app.ingestion.mineru.build import build_parsed_document
from app.ingestion.pdf_utils import pdf_page_count

logger = get_logger(__name__)


class MinerULocalParser:
    mode = "local"

    def __init__(
        self,
        settings: Settings,
        *,
        document_id: str,
        file_name: str,
    ) -> None:
        self.settings = settings
        self.document_id = document_id
        self.file_name = file_name
        self.output_dir = settings.parsed_dir / document_id

    async def parse(self, file_path: Path) -> ParsedDocument:
        return await asyncio.to_thread(self._parse_sync, Path(file_path))

    async def health_check(self) -> bool:
        return self.settings.local_mineru_available()

    def _parse_sync(self, file_path: Path) -> ParsedDocument:
        if not self.settings.local_mineru_available():
            raise AppError(
                "未检测到本地 MinerU 命令，请先安装 MinerU 4.x（mineru-kit）或配置 MINERU_LOCAL_COMMAND",
                code="mineru_local_not_available",
                status_code=503,
            )
        if not file_path.is_file():
            raise AppError("上传的 PDF 文件不存在", code="file_missing", status_code=404)

        page_count = pdf_page_count(file_path)
        work_dir = self.settings.mineru_work_dir / self.document_id / "local"
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        args = self._build_command(file_path, work_dir)
        started = time.monotonic()
        logger.info(
            "starting local mineru document=%s pages=%s command=%s",
            self.document_id,
            page_count,
            args[0],
        )
        try:
            completed = subprocess.run(
                args,
                cwd=work_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.settings.mineru_local_timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AppError(
                f"无法启动本地 MinerU 命令：{args[0]}",
                code="mineru_local_not_available",
                status_code=503,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AppError(
                "本地 MinerU 解析超时",
                code="mineru_timeout",
                status_code=504,
            ) from exc

        if completed.returncode != 0:
            stderr_tail = (completed.stderr or "").strip()[-1500:]
            raise AppError(
                f"本地 MinerU 执行失败（exit={completed.returncode}）：{stderr_tail}",
                code="mineru_local_failed",
                status_code=500,
            )

        artifact_root = extract_output_archives(work_dir)
        artifacts = find_artifacts(artifact_root)
        markdown_target = self._copy_markdown(artifacts.markdown)
        parsed = build_parsed_document(
            artifacts,
            output_dir=self.output_dir,
            data_dir=self.settings.data_dir,
            document_id=self.document_id,
            file_name=self.file_name,
            parser_mode=self.mode,
            page_count=page_count,
            markdown_path=markdown_target,
        )
        logger.info(
            "local mineru parse completed document=%s pages=%s blocks=%s elapsed=%.1fs",
            self.document_id,
            parsed.page_count,
            len(parsed.blocks),
            time.monotonic() - started,
        )
        return parsed

    def _build_command(self, file_path: Path, work_dir: Path) -> list[str]:
        command = self.settings.mineru_local_command.strip()
        if not command:
            raise AppError(
                "MINERU_LOCAL_COMMAND 为空",
                code="mineru_local_not_configured",
                status_code=503,
            )
        try:
            tokens = shlex.split(command, posix=False)
        except ValueError as exc:
            raise AppError(
                f"MINERU_LOCAL_COMMAND 格式不正确：{exc}",
                code="mineru_local_not_configured",
                status_code=500,
            ) from exc
        replacements = {
            "{input}": str(file_path.resolve()),
            "{output}": str(work_dir.resolve()),
            "{document_id}": self.document_id,
        }
        args = []
        for token in tokens:
            for placeholder, value in replacements.items():
                token = token.replace(placeholder, value)
            if (
                len(token) >= 2
                and token[0] == token[-1]
                and token[0] in {"'", '"'}
            ):
                token = token[1:-1]
            args.append(token)
        # 本地模式必须严格离线：即使命令模板配置了远程参数也直接拒绝，
        # 防止隐私文档被静默上传到 mineru.net。
        remote_flags = {"--remote", "--remote-url", "--api-key"}
        for token in args:
            if token.split("=", 1)[0] in remote_flags:
                raise AppError(
                    "本地 MinerU 模式禁止使用远程解析参数（--remote/--remote-url/--api-key）",
                    code="mineru_local_remote_forbidden",
                    status_code=400,
                )
        return args

    def _copy_markdown(self, markdown: Path | None) -> Path | None:
        if markdown is None or not markdown.is_file():
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / "document.md"
        shutil.copyfile(markdown, target)
        return target
