from __future__ import annotations

import asyncio
import shutil
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import requests

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.domain.schemas import ParsedDocument
from app.ingestion.mineru.artifacts import find_artifacts, safe_extract_zip
from app.ingestion.mineru.build import build_parsed_document
from app.ingestion.pdf_utils import pdf_page_count

logger = get_logger(__name__)

POLL_LOG_INTERVAL_SECONDS = 30


class MinerUOnlineParser:
    mode = "online"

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
        return bool(self.settings.mineru_online_api_key)

    def _parse_sync(self, file_path: Path) -> ParsedDocument:
        if not self.settings.mineru_online_api_key:
            raise AppError(
                "未配置 MINERU_ONLINE_API_KEY，无法使用在线 MinerU",
                code="mineru_online_not_configured",
                status_code=503,
            )
        if not file_path.is_file():
            raise AppError("上传的 PDF 文件不存在", code="file_missing", status_code=404)

        page_count = pdf_page_count(file_path)
        if page_count > self.settings.mineru_max_pages:
            raise AppError(
                f"PDF 共 {page_count} 页，超过在线解析上限 {self.settings.mineru_max_pages} 页，请拆分后上传或改用本地 MinerU",
                code="mineru_page_limit",
                status_code=413,
            )

        work_dir = (
            self.settings.mineru_work_dir
            / self.document_id
            / f"online_{uuid.uuid4().hex[:8]}"
        )
        work_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        try:
            batch_id, upload_url = self._create_upload_task()
            logger.info(
                "mineru online batch created document=%s batch=%s pages=%s",
                self.document_id,
                batch_id,
                page_count,
            )
            self._upload_file(upload_url, file_path)
            result = self._poll_batch(batch_id)
            zip_path = work_dir / "result.zip"
            self._download_result(result["full_zip_url"], zip_path)
            extract_dir = work_dir / "extract"
            safe_extract_zip(zip_path, extract_dir)
            artifacts = find_artifacts(extract_dir)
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
            parsed.metadata.update(
                {
                    "mineru_batch_id": batch_id,
                    "mineru_state": result.get("state"),
                }
            )
            logger.info(
                "mineru online parse completed document=%s pages=%s blocks=%s elapsed=%.1fs",
                self.document_id,
                parsed.page_count,
                len(parsed.blocks),
                time.monotonic() - started,
            )
            return parsed
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def _create_upload_task(self) -> tuple[str, str]:
        payload = {
            "enable_formula": True,
            "language": "ch",
            "files": [
                {
                    "name": self.file_name,
                    "data_id": self.document_id,
                    "is_ocr": self.settings.mineru_is_ocr,
                }
            ],
        }
        body = self._api_request(
            "POST", f"{self.settings.mineru_online_base_url}/file-urls/batch", json=payload
        )
        data = body.get("data") or {}
        batch_id = data.get("batch_id")
        file_urls = data.get("file_urls") or []
        if not batch_id or not file_urls:
            raise AppError(
                "MinerU 未返回上传地址",
                code="mineru_online_failed",
                status_code=502,
                details={"response_code": body.get("code")},
            )
        return str(batch_id), str(file_urls[0])

    def _upload_file(self, upload_url: str, file_path: Path) -> None:
        try:
            with file_path.open("rb") as file:
                response = requests.put(
                    upload_url,
                    data=file,
                    timeout=(10, 300),
                )
        except requests.RequestException as exc:
            raise AppError(
                f"上传 PDF 到 MinerU 失败（{type(exc).__name__}）",
                code="mineru_upload_failed",
                status_code=502,
            ) from exc
        if response.status_code not in (200, 201):
            raise AppError(
                f"MinerU 文件上传失败，HTTP {response.status_code}",
                code="mineru_upload_failed",
                status_code=502,
            )

    def _poll_batch(self, batch_id: str) -> dict[str, Any]:
        url = f"{self.settings.mineru_online_base_url}/extract-results/batch/{batch_id}"
        deadline = time.monotonic() + self.settings.mineru_online_timeout_seconds
        last_log = 0.0
        last_state = ""
        while True:
            body = self._api_request("GET", url)
            data = body.get("data") or {}
            results = data.get("extract_result") or data.get("extract_results") or []
            result = self._select_result(results)
            state = str(result.get("state") or "").lower()
            if state == "done":
                if not result.get("full_zip_url"):
                    raise AppError(
                        "MinerU 任务完成但未返回下载地址",
                        code="mineru_online_failed",
                        status_code=502,
                    )
                return result
            if state in {"failed", "error"}:
                message = result.get("err_msg") or result.get("error") or "未知错误"
                raise AppError(
                    f"MinerU 在线解析失败：{message}",
                    code="mineru_parse_failed",
                    status_code=502,
                )
            now = time.monotonic()
            if now > deadline:
                raise AppError(
                    "MinerU 在线解析超时，请稍后重试或改用本地模式",
                    code="mineru_timeout",
                    status_code=504,
                )
            if state != last_state or now - last_log >= POLL_LOG_INTERVAL_SECONDS:
                logger.info(
                    "mineru online batch=%s state=%s elapsed=%.0fs",
                    batch_id,
                    state or "unknown",
                    now - (deadline - self.settings.mineru_online_timeout_seconds),
                )
                last_log = now
                last_state = state
            time.sleep(max(1, self.settings.mineru_online_poll_seconds))

    @staticmethod
    def _select_result(results: list[dict[str, Any]]) -> dict[str, Any]:
        for result in results:
            if isinstance(result, dict):
                return result
        raise AppError(
            "MinerU 任务暂无解析结果",
            code="mineru_online_failed",
            status_code=502,
        )

    def _download_result(self, download_url: str, target: Path) -> None:
        try:
            with requests.get(download_url, stream=True, timeout=(10, 300)) as response:
                response.raise_for_status()
                with target.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
        except requests.RequestException as exc:
            raise AppError(
                f"下载 MinerU 解析结果失败（{type(exc).__name__}）",
                code="mineru_download_failed",
                status_code=502,
            ) from exc
        if not zipfile.is_zipfile(target):
            raise AppError(
                "MinerU 返回的解析结果不是有效的 zip 文件",
                code="mineru_download_failed",
                status_code=502,
            )

    def _copy_markdown(self, markdown: Path | None) -> Path | None:
        if markdown is None or not markdown.is_file():
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / "document.md"
        shutil.copyfile(markdown, target)
        return target

    def _api_request(
        self, method: str, url: str, **kwargs: Any
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.settings.mineru_online_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            response = requests.request(
                method, url, headers=headers, timeout=(10, 120), **kwargs
            )
        except requests.RequestException as exc:
            raise AppError(
                f"请求 MinerU API 失败（{type(exc).__name__}）",
                code="mineru_online_unreachable",
                status_code=502,
            ) from exc

        try:
            body = response.json()
        except ValueError as exc:
            raise AppError(
                f"MinerU API 返回非 JSON 内容，HTTP {response.status_code}",
                code="mineru_online_failed",
                status_code=502,
            ) from exc

        if response.status_code == 401:
            raise AppError(
                "MinerU API 密钥无效或已过期",
                code="mineru_online_unauthorized",
                status_code=502,
            )
        error_code = body.get("code")
        if response.status_code >= 400 or error_code not in (0, None):
            message = body.get("msg") or body.get("message") or f"HTTP {response.status_code}"
            raise AppError(
                f"MinerU API 调用失败：{message}",
                code="mineru_online_failed",
                status_code=502,
                details={"response_code": error_code},
            )
        return body
