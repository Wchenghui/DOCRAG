from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import ApiClient, ApiError
from components.task_status import (
    ACTIVE_TASK_STATUSES,
    document_status_label,
    format_file_size,
    format_time,
    index_status_label,
    parser_mode_label,
    render_task_progress,
    wait_for_task,
)

client = ApiClient()

NOTICE_LEVELS = {"success", "error", "warning", "info"}


def _set_notice(level: str, message: str) -> None:
    st.session_state["documents_notice"] = (level, message)


def _show_notice() -> None:
    notice = st.session_state.pop("documents_notice", None)
    if not notice:
        return
    level, message = notice
    getattr(st, level if level in NOTICE_LEVELS else "info")(message)


def _render_upload(client: ApiClient) -> None:
    mode = st.session_state.get("parser_mode", "local")
    nonce = st.session_state.setdefault("upload_nonce", 0)

    with st.container(border=True):
        st.subheader("上传 PDF")
        left, right = st.columns([0.65, 0.35])
        uploaded = left.file_uploader(
            "选择中文 PDF", type=["pdf"], key=f"pdf_upload_{nonce}"
        )
        right.caption(f"解析方式：{parser_mode_label(mode)}")
        right.caption("解析方式可在左侧栏切换。")
        if uploaded is not None:
            st.caption(
                f"{uploaded.name} · {format_file_size(uploaded.size)} · "
                "大文件解析可能需要数分钟"
            )
        submitted = st.button(
            "上传并开始解析",
            type="primary",
            disabled=uploaded is None,
            use_container_width=True,
        )
        if not submitted:
            return

        assert uploaded is not None
        try:
            document = client.upload_document(
                uploaded.name, uploaded.getvalue(), mode
            )
            task_id = (document.get("latest_task") or {}).get("task_id")
            st.session_state["upload_nonce"] = nonce + 1
            task = wait_for_task(client, task_id) if task_id else None
            if task and task.get("status") == "succeeded":
                detail = client.get_document(document["document_id"])
                _set_notice(
                    "success",
                    f"文档处理完成：{detail['file_name']}，"
                    f"共 {detail['chunk_count']} 个切片。",
                )
            elif task and task.get("status") == "failed":
                _set_notice(
                    "error",
                    f"文档处理失败：{task.get('error_message') or task.get('message')}",
                )
            else:
                _set_notice(
                    "warning",
                    "文档已上传，后台任务仍未结束，请稍后刷新文档状态。",
                )
        except ApiError as exc:
            st.error(f"上传失败：{exc.message}")
            st.caption("请确认后端服务与 MinerU 配置可用。")
            return
        st.rerun()


def _render_document(client: ApiClient, document: dict[str, Any]) -> None:
    document_id = document["document_id"]
    task = document.get("latest_task") or {}

    with st.container(border=True):
        title_col, status_col = st.columns([0.72, 0.28])
        title_col.markdown(f"**{document['file_name']}**")
        title_col.caption(
            f"{document_id} · {parser_mode_label(document.get('parser_mode'))} · "
            f"{format_file_size(document.get('file_size'))}"
        )
        status_col.markdown(f"**{document_status_label(document)}**")
        status_col.caption(f"索引：{index_status_label(document)}")

        metrics = st.columns([1, 1, 2])
        metrics[0].metric("页数", document.get("page_count") or "—")
        metrics[1].metric("切片", document.get("chunk_count") or "—")
        metrics[2].metric("Embedding", document.get("embedding_model") or "—")
        st.caption(f"更新时间：{format_time(document.get('updated_at'))}")

        task_status = task.get("status")
        if task_status in ACTIVE_TASK_STATUSES:
            render_task_progress(task)
            if st.button(
                "等待任务完成",
                key=f"wait_task_{document_id}",
                use_container_width=True,
            ):
                result = wait_for_task(client, task["task_id"])
                if result.get("status") == "succeeded":
                    _set_notice("success", f"{document['file_name']} 处理完成。")
                elif result.get("status") == "failed":
                    _set_notice(
                        "error",
                        f"{document['file_name']} 处理失败："
                        f"{result.get('error_message') or result.get('message')}",
                    )
                else:
                    _set_notice("warning", "等待超时，任务仍在后台继续。")
                st.rerun()
        elif task_status == "failed":
            message = document.get("error_message") or task.get("error_message")
            st.error(f"任务失败：{message or '未知错误'}")

        if document.get("index_status") == "stale":
            st.warning("索引配置已变化（Embedding 或切片参数），请重新索引后再提问。")
        elif document.get("index_status") == "indexed" and document.get(
            "index_signature"
        ):
            st.caption(f"索引签名：{document['index_signature'][:16]}")

        with st.expander("重新索引"):
            reparse = st.checkbox(
                "重新解析 PDF",
                value=False,
                key=f"reparse_{document_id}",
                help="不重新解析时复用 data/parsed 中已保存的解析结果",
            )
            selected_mode = document.get("parser_mode", "local")
            if reparse:
                selected_mode = st.selectbox(
                    "解析方式",
                    ["local", "online"],
                    index=0 if selected_mode == "local" else 1,
                    format_func=parser_mode_label,
                    key=f"reparse_mode_{document_id}",
                )
            if st.button(
                "开始重建索引",
                key=f"reindex_{document_id}",
                use_container_width=True,
            ):
                try:
                    result = client.reindex_document(
                        document_id,
                        reparse=reparse,
                        parser_mode=selected_mode if reparse else None,
                    )
                    task_id = (result.get("latest_task") or {}).get("task_id")
                    if task_id:
                        wait_for_task(client, task_id)
                except ApiError as exc:
                    st.error(f"重新索引失败：{exc.message}")
                else:
                    _set_notice("info", f"{document['file_name']} 索引任务已结束。")
                    st.rerun()


st.title("文档管理")
st.caption("上传中文 PDF，选择 MinerU 解析方式，并跟踪解析、切片与索引进度。")
_show_notice()

_render_upload(client)

header = st.columns([0.72, 0.28])
header[0].subheader("文档列表")
if header[1].button("刷新状态", use_container_width=True):
    st.rerun()

try:
    documents = client.list_documents()
except ApiError as exc:
    st.error(f"读取文档列表失败：{exc.message}")
    documents = []

if not documents:
    st.info("暂无文档。请先上传 PDF，系统会自动完成解析、切片和索引。")
else:
    st.caption(f"共 {len(documents)} 份文档；处理中的任务由后端后台执行。")
    for document in documents:
        _render_document(client, document)
