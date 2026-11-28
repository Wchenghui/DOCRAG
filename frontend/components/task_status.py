from __future__ import annotations

import time
from datetime import datetime
from typing import Any

import streamlit as st

from api_client import ApiClient

ACTIVE_TASK_STATUSES = {"pending", "running"}

DOCUMENT_STATUS_LABELS = {
    "uploaded": "已上传",
    "parsing": "解析中",
    "chunking": "切片中",
    "indexing": "建立索引",
    "ready": "就绪",
    "failed": "失败",
}

INDEX_STATUS_LABELS = {
    "not_indexed": "未索引",
    "building": "构建中",
    "indexed": "已索引",
    "failed": "索引失败",
    "stale": "索引过期",
}

TASK_STATUS_LABELS = {
    "pending": "排队中",
    "running": "执行中",
    "succeeded": "已完成",
    "failed": "失败",
}

PARSER_MODE_LABELS = {"local": "本地部署", "online": "在线 API"}

WAIT_TIMEOUT_SECONDS = 900


def document_status_label(document: dict[str, Any]) -> str:
    return DOCUMENT_STATUS_LABELS.get(
        document.get("status", ""), document.get("status", "未知")
    )


def index_status_label(document: dict[str, Any]) -> str:
    return INDEX_STATUS_LABELS.get(
        document.get("index_status", ""), document.get("index_status", "未知")
    )


def task_status_label(task: dict[str, Any] | None) -> str:
    if not task:
        return "无任务"
    return TASK_STATUS_LABELS.get(task.get("status", ""), task.get("status", "未知"))


def parser_mode_label(mode: str | None) -> str:
    return PARSER_MODE_LABELS.get(mode or "", mode or "未知")


def format_file_size(size: int | None) -> str:
    if not size:
        return "未知大小"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def format_time(value: str | None) -> str:
    if not value:
        return "—"
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value


def wait_for_task(
    client: ApiClient,
    task_id: str,
    *,
    timeout: float = WAIT_TIMEOUT_SECONDS,
    interval: float = 2.0,
) -> dict[str, Any]:
    status = st.status("正在处理文档…", expanded=True)
    progress_bar = status.progress(0)
    detail = status.empty()
    deadline = time.monotonic() + timeout
    previous: dict[str, Any] | None = None

    while True:
        task = client.get_task(task_id)
        if task != previous:
            progress_bar.progress(max(0, min(100, int(task.get("progress", 0)))))
            message = task.get("message") or ""
            detail.caption(f"{task.get('stage', '')} · {message}")
            previous = task
        if task.get("status") in {"succeeded", "failed"}:
            break
        if time.monotonic() >= deadline:
            status.update(
                label="等待超时，任务仍在后台继续，可稍后刷新状态",
                state="error",
            )
            return {**task, "status": "timeout"}

        time.sleep(interval)

    if task.get("status") == "succeeded":
        status.update(label=task.get("message") or "处理完成", state="complete")
    else:
        status.update(
            label=task.get("error_message") or task.get("message") or "处理失败",
            state="error",
        )
    return task


def render_task_progress(task: dict[str, Any]) -> None:
    st.progress(max(0, min(100, int(task.get("progress", 0)))))
    stage = task.get("stage") or ""
    message = task.get("message") or ""
    st.caption(f"任务状态：{task_status_label(task)} · {stage} · {message}")
