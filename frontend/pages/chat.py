from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import ApiClient, ApiError
from components.citations import render_citations
from components.task_status import index_status_label

client = ApiClient()

FEATURE_KEYS = (
    "enable_bm25",
    "enable_small_to_big",
    "enable_rerank",
    "enable_table_enhancement",
    "enable_image_enhancement",
    "enable_query_classification",
    "enable_streaming",
)


def _format_error(exc: ApiError) -> str:
    text = exc.message
    if exc.code:
        text += f"（{exc.code}）"
    details = exc.details
    if isinstance(details, dict):
        problems = details.get("documents")
        if isinstance(problems, list):
            lines = [
                f"- {item.get('document_id', '未知文档')}：{item.get('reason', '')}"
                for item in problems
                if isinstance(item, dict)
            ]
            if lines:
                text += "\n\n" + "\n".join(lines)
    return text


def _chat_options() -> dict[str, Any]:
    features = st.session_state.get("features") or {}
    options: dict[str, Any] = {
        key: bool(features.get(key, key == "enable_streaming"))
        for key in FEATURE_KEYS
    }
    # 只有最终 Top-K 由页面控制；开启重排时后端按它的倍数扩大候选池。
    options["retrieval_top_k"] = int(
        st.session_state.get("chat_retrieval_top_k", 8)
    )
    return options


def _render_meta(item: dict[str, Any]) -> None:
    parts: list[str] = []
    config_hash = item.get("config_hash")
    if config_hash:
        parts.append(f"config {config_hash[:12]}")
    timings = item.get("timings_ms") or {}
    if timings:
        parts.append(f"检索 {timings.get('retrieval', 0)} ms")
        if "rerank" in timings:
            parts.append(f"其中重排 {timings.get('rerank', 0)} ms")
        parts.append(f"生成 {timings.get('generation', 0)} ms")
        parts.append(f"总计 {timings.get('total', 0)} ms")
    if parts:
        st.caption(" · ".join(parts))
    snapshot = item.get("config_snapshot") or {}
    runtime = snapshot.get("retrieval_runtime") or {}
    rerank = runtime.get("rerank") or {}
    if rerank:
        detail = (
            f"重排：候选 {rerank.get('candidates', 0)} → "
            f"返回 {rerank.get('returned', 0)} 条 · "
            f"{'已生效' if rerank.get('used') else '未生效'}"
        )
        if rerank.get("error"):
            detail += f"（回退原因：{rerank['error']}）"
        st.caption(detail)
    table_enhancement = runtime.get("table_enhancement") or {}
    if table_enhancement:
        st.caption(
            f"表格增强：命中 {table_enhancement.get('tables', 0)} 张 · "
            f"{'已生效' if table_enhancement.get('used') else '未命中表格'}"
        )
    image_enhancement = runtime.get("image_enhancement") or {}
    if image_enhancement:
        detail = (
            f"图片增强：已描述 {image_enhancement.get('images', 0)}/"
            f"{image_enhancement.get('candidates', 0)} 张 · "
            f"缓存命中 {image_enhancement.get('cache_hits', 0)} 次 · "
            f"{image_enhancement.get('latency_ms', 0)} ms"
        )
        if image_enhancement.get("model"):
            detail += f" · {image_enhancement['model']}"
        st.caption(detail)
        for error in image_enhancement.get("errors") or []:
            st.caption(f"图片增强回退：{error}")
    if snapshot:
        with st.expander("请求配置快照"):
            st.json(snapshot)


def _render_citations_if_any(citations: list[dict[str, Any]] | None) -> None:
    # 引用为空时不渲染（包括“本次回答没有可展示的引用。”提示），
    # 避免“无法回答”时在答案之外再输出多余信息。
    if citations:
        render_citations(citations, client=client)


def _render_history_item(item: dict[str, Any]) -> None:
    with st.chat_message("user"):
        st.markdown(item.get("question", ""))
    with st.chat_message("assistant"):
        st.markdown(item.get("answer", ""))
        _render_citations_if_any(item.get("citations"))
        _render_meta(item)


def _answer_item(
    result: dict[str, Any], *, snapshot: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "answer": result.get("answer_markdown", ""),
        "citations": result.get("citations") or [],
        "config_hash": result.get("config_hash"),
        "config_snapshot": snapshot
        if snapshot is not None
        else result.get("config_snapshot") or {},
        "timings_ms": result.get("timings_ms") or {},
        "features": result.get("features") or {},
    }


def _complete_answer(
    question: str,
    document_ids: list[str],
    options: dict[str, Any],
) -> dict[str, Any]:
    with st.spinner("正在检索并生成回答…"):
        result = client.chat(question, document_ids, options)
    item = _answer_item(result)
    st.markdown(item["answer"])
    _render_citations_if_any(item["citations"])
    _render_meta(item)
    return item


def _stream_answer(
    question: str,
    document_ids: list[str],
    options: dict[str, Any],
) -> dict[str, Any]:
    status = st.status("正在检索相关片段…", expanded=False)
    placeholder = st.empty()
    text = ""
    meta: dict[str, Any] = {}
    done: dict[str, Any] | None = None

    try:
        for event, payload in client.chat_stream(question, document_ids, options):
            if event == "meta":
                meta = payload
                status.update(label="正在生成回答…")
            elif event == "token":
                text += payload.get("text", "")
                placeholder.markdown(text + "▌")
            elif event == "error":
                error = payload.get("error") or {}
                raise ApiError(
                    error.get("message") or "生成回答失败",
                    code=error.get("code"),
                )
            elif event == "done":
                done = payload
    except ApiError:
        status.update(label="回答失败", state="error")
        raise
    except Exception as exc:
        status.update(label="回答中断", state="error")
        raise ApiError(f"流式请求中断：{exc}") from exc

    if done is None:
        status.update(label="回答中断，请重试", state="error")
        raise ApiError("流式响应提前结束，请重试")

    status.update(label="回答完成", state="complete", expanded=False)
    answer = done.get("answer_markdown") or text.strip()
    placeholder.markdown(answer)
    citations = done.get("citations") or []
    _render_citations_if_any(citations)
    item = _answer_item(done, snapshot=meta.get("config_snapshot") or {})
    item["config_hash"] = done.get("config_hash") or meta.get("config_hash")
    _render_meta(item)
    return item


st.title("文档问答")
st.caption("基于已索引文档检索并生成回答，编号引用只来自检索元数据，可回溯到页码与章节。")

try:
    documents = client.list_documents()
    load_error: ApiError | None = None
except ApiError as exc:
    documents = []
    load_error = exc

if load_error is not None:
    st.error(f"读取文档列表失败：{load_error.message}")
elif not documents:
    st.info("暂无文档。请先在“文档管理”页上传 PDF 并完成索引。")

usable_documents = [
    document
    for document in documents
    if document.get("index_status") in {"indexed", "stale"}
]
document_labels = {
    document["document_id"]: (
        f"{document['file_name']} · {index_status_label(document)} · "
        f"{document.get('chunk_count') or 0} 切片"
    )
    for document in usable_documents
}

selected_ids = st.multiselect(
    "检索范围",
    options=list(document_labels),
    format_func=lambda document_id: document_labels.get(document_id, document_id),
    key="chat_document_ids",
    help="留空表示在所有可用文档中检索；索引过期的文档需先重新索引。",
    disabled=not usable_documents,
)
if not usable_documents and documents:
    st.warning("暂无可用索引。请等待处理中的文档完成，或对过期索引执行重新索引。")
if any(
    document.get("index_status") == "stale"
    for document in usable_documents
    if document["document_id"] in selected_ids
):
    st.warning("所选文档包含过期索引，后端会拒绝请求，请先重新索引。")

st.number_input(
    "最终 Top-K",
    min_value=1,
    max_value=50,
    value=8,
    step=1,
    key="chat_retrieval_top_k",
    help="送入上下文与引用的片段数；开启重排时后端会按 4 倍扩大候选池（上限 100）。",
)

options = _chat_options()

st.caption(
    "本次请求：流式输出"
    + ("开" if options["enable_streaming"] else "关")
    + " · BM25 混合检索"
    + ("开" if options["enable_bm25"] else "关")
    + " · small-to-big 上下文扩展"
    + ("开" if options["enable_small_to_big"] else "关")
    + " · 向量重排序"
    + ("开" if options["enable_rerank"] else "关")
    + " · 表格增强"
    + ("开" if options["enable_table_enhancement"] else "关")
    + " · 图片增强"
    + ("开" if options["enable_image_enhancement"] else "关")
    + f" · 最终 Top-K {options['retrieval_top_k']}"
    + " · 问题分类未排期（强制关闭）"
)

history: list[dict[str, Any]] = st.session_state.setdefault("chat_history", [])
header = st.columns([0.75, 0.25])
header[0].subheader("对话")
if history and header[1].button("清空对话", use_container_width=True):
    st.session_state["chat_history"] = []
    st.rerun()

if not history:
    st.caption("示例问题：这份年报的主要财务数据有哪些？公司面临哪些主要风险？")
for item in history:
    _render_history_item(item)

question = st.chat_input(
    "输入问题，例如：这份年报的核心经营数据有哪些？",
    max_chars=2000,
    disabled=not usable_documents,
)
if question:
    question = question.strip()
    if not question:
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            if options["enable_streaming"]:
                item = _stream_answer(question, selected_ids, options)
            else:
                item = _complete_answer(question, selected_ids, options)
        except ApiError as exc:
            st.error(_format_error(exc))
            st.stop()
    item["question"] = question
    history.append(item)
    st.session_state["chat_history"] = history[-20:]
    st.rerun()
