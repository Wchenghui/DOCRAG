from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import requests

DEFAULT_API_BASE = "http://127.0.0.1:8000/api"
CONNECT_TIMEOUT = 10
READ_TIMEOUT = 600


class ApiError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


def _response_error(response: requests.Response) -> ApiError:
    message = f"请求失败（HTTP {response.status_code}）"
    code = None
    details = None
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message") or message
            code = error.get("code")
            details = error.get("details")
    return ApiError(
        message, code=code, status_code=response.status_code, details=details
    )


class ApiClient:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (
            base_url or os.getenv("ONERAG_API_URL", DEFAULT_API_BASE)
        ).rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _request(
        self, method: str, path: str, *, timeout: float = 30, **kwargs: Any
    ) -> Any:
        try:
            response = requests.request(
                method, self._url(path), timeout=timeout, **kwargs
            )
        except requests.RequestException as exc:
            raise ApiError(f"无法连接后端服务（{self.base_url}）：{exc}") from exc
        if response.status_code >= 400:
            raise _response_error(response)
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("后端返回了无法解析的响应") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=5)

    def get_config(self) -> dict[str, Any]:
        return self._request("GET", "/config")

    def list_documents(self) -> list[dict[str, Any]]:
        return self._request("GET", "/documents")

    def get_document(self, document_id: str) -> dict[str, Any]:
        return self._request("GET", f"/documents/{document_id}")

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"/tasks/{task_id}")

    def upload_document(
        self, file_name: str, content: bytes, parser_mode: str
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/documents",
            timeout=300,
            files={"file": (file_name, content, "application/pdf")},
            data={"parser_mode": parser_mode},
        )

    def reindex_document(
        self,
        document_id: str,
        *,
        reparse: bool = False,
        parser_mode: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"reparse": reparse}
        if reparse and parser_mode:
            payload["parser_mode"] = parser_mode
        return self._request(
            "POST", f"/documents/{document_id}/reindex", json=payload, timeout=60
        )

    def document_asset_url(self, document_id: str, asset_path: str) -> str:
        # 资源路径保留层级，只对每段做 URL 编码，供 st.image 直接加载解析产物。
        quoted_path = quote(str(asset_path).lstrip("/"), safe="/")
        return self._url(
            f"/documents/{quote(document_id, safe='')}/assets/{quoted_path}"
        )

    @staticmethod
    def _chat_payload(
        question: str,
        document_ids: list[str] | None,
        options: dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "question": question,
            "document_ids": document_ids or [],
            "options": options or {},
        }

    def chat(
        self,
        question: str,
        document_ids: list[str] | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/chat",
            json=self._chat_payload(question, document_ids, options),
            timeout=READ_TIMEOUT,
        )

    def chat_stream(
        self,
        question: str,
        document_ids: list[str] | None = None,
        options: dict[str, Any] | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        payload = self._chat_payload(question, document_ids, options)
        try:
            response = requests.post(
                self._url("/chat"),
                json=payload,
                stream=True,
                headers={"Accept": "text/event-stream"},
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            )
        except requests.RequestException as exc:
            raise ApiError(f"无法连接后端服务（{self.base_url}）：{exc}") from exc
        if response.status_code >= 400:
            try:
                raise _response_error(response)
            finally:
                response.close()

        response.encoding = "utf-8"
        try:
            event_name = "message"
            data_lines: list[str] = []
            for raw_line in response.iter_lines(decode_unicode=True):
                line = raw_line or ""
                if not line:
                    if data_lines:
                        yield event_name, self._decode_event(data_lines)
                    event_name = "message"
                    data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[len("event:") :].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[len("data:") :].lstrip())
            if data_lines:
                yield event_name, self._decode_event(data_lines)
        finally:
            response.close()

    @staticmethod
    def _decode_event(data_lines: list[str]) -> dict[str, Any]:
        raw = "\n".join(data_lines)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}
        return payload if isinstance(payload, dict) else {"data": payload}

    def list_evaluation_datasets(self) -> list[dict[str, Any]]:
        return self._request("GET", "/evaluations/datasets")

    def get_evaluation_dataset(self, name: str) -> dict[str, Any]:
        return self._request(
            "GET", f"/evaluations/datasets/{quote(name, safe='')}"
        )

    def save_evaluation_dataset(
        self,
        name: str,
        samples: list[dict[str, Any]],
        *,
        append: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/evaluations/datasets",
            json={"name": name, "samples": samples, "append": append},
        )

    def import_evaluation_dataset(
        self,
        name: str,
        content: bytes,
        *,
        filename: str = "dataset.jsonl",
        append: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/evaluations/datasets/import",
            files={"file": (filename, content, "application/jsonl")},
            data={"name": name, "append": str(append).lower()},
        )

    def run_evaluation(
        self,
        dataset_name: str,
        *,
        name: str | None = None,
        retrieval_k: int = 8,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_name": dataset_name,
            "retrieval_k": retrieval_k,
        }
        if name:
            payload["name"] = name
        if options:
            payload["options"] = options
        return self._request(
            "POST", "/evaluations/run", json=payload, timeout=60
        )

    def list_evaluations(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._request("GET", "/evaluations", params={"limit": limit})

    def get_evaluation(self, evaluation_id: str) -> dict[str, Any]:
        return self._request("GET", f"/evaluations/{evaluation_id}")

    def compare_evaluations(
        self, base: str, candidate: str
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/evaluations/compare",
            params={"base": base, "candidate": candidate},
        )
