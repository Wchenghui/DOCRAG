from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parents[1]
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import ApiClient, ApiError
from components.citations import render_citations
from components.task_status import format_time, index_status_label

client = ApiClient()

STATUS_LABELS = {
    "pending": "排队中",
    "running": "评测中",
    "succeeded": "已完成",
    "failed": "失败",
}

METRIC_LABELS = {
    "recall_at_k": "Recall@K",
    "mrr": "MRR",
    "citation_precision": "Citation Precision",
    "answer_relevance": "Answer Relevance",
    "faithfulness": "Faithfulness",
}

QUESTION_TYPES = ["detail", "broad", "table", "cross_section"]
EVALUATION_WAIT_SECONDS = 1800

NOTICE_LEVELS = {"success", "error", "warning", "info"}


def _set_notice(level: str, message: str) -> None:
    st.session_state["evaluation_notice"] = (level, message)


def _show_notice() -> None:
    notice = st.session_state.pop("evaluation_notice", None)
    if not notice:
        return
    level, message = notice
    getattr(st, level if level in NOTICE_LEVELS else "info")(message)


def _format_metric(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _format_delta(value: Any) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:+.3f}"


def _format_duration(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.0f} ms"
    except (TypeError, ValueError):
        return str(value)


def _render_table(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    *,
    max_chars: int | None = None,
) -> None:
    """用 st.dataframe 展示，保留排序与滚动；长文本按 max_chars 截断。"""
    if not rows:
        return
    data: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = {}
        for key, label in columns:
            value = row.get(key)
            if isinstance(value, str):
                value = " ".join(value.split())
                if max_chars and len(value) > max_chars:
                    value = value[:max_chars] + "…"
            elif value is None:
                value = ""
            record[label] = value
        data.append(record)
    st.dataframe(data, hide_index=True)


def _indexed_documents() -> list[dict[str, Any]]:
    try:
        documents = client.list_documents()
    except ApiError as exc:
        st.error(f"读取文档列表失败：{exc.message}")
        return []
    return [
        document
        for document in documents
        if document.get("index_status") == "indexed"
    ]


def _dataset_label(dataset: dict[str, Any]) -> str:
    return (
        f"{dataset['name']} · {dataset['sample_count']} 条 · "
        f"{str(dataset.get('dataset_hash') or '')[:8]}"
    )


def _render_manual_sample(datasets: list[dict[str, Any]], documents: list[dict[str, Any]]) -> None:
    dataset_names = [dataset["name"] for dataset in datasets]
    document_labels = {
        document["document_id"]: (
            f"{document['file_name']} · {index_status_label(document)}"
        )
        for document in documents
    }

    with st.expander("手动录入样本", expanded=not datasets):
        if not documents:
            st.warning("暂无可用的已索引文档，请先在“文档管理”完成上传和索引。")
            return
        with st.form("evaluation_manual_sample"):
            left, right = st.columns(2)
            name = left.text_input(
                "数据集名称",
                value=dataset_names[0] if dataset_names else "baseline",
                help="输入已有名称会追加样本；输入新名称会创建数据集。",
            )
            append = right.checkbox("追加到已有数据集", value=True)

            document_id = st.selectbox(
                "关联文档",
                options=list(document_labels),
                format_func=lambda value: document_labels.get(value, value),
            )
            sample_col, type_col = st.columns([0.7, 0.3])
            sample_id = sample_col.text_input("样本 ID", value="q_001")
            question_type = type_col.selectbox("问题类型", QUESTION_TYPES)

            question = st.text_area("问题", height=80)
            answer = st.text_area(
                "标准答案（可选）", height=80, help="用于评审模型的参考，不强制要求。"
            )

            page_col, end_col, text_col = st.columns([0.15, 0.15, 0.7])
            page_start = page_col.number_input(
                "证据起始页", min_value=1, value=1, step=1
            )
            page_end = end_col.number_input(
                "证据结束页", min_value=1, value=1, step=1
            )
            evidence_text = text_col.text_input("证据片段（可选）")

            submitted = st.form_submit_button(
                "保存样本", type="primary", use_container_width=True
            )
        if not submitted:
            return

        name = name.strip()
        if not name:
            st.error("数据集名称不能为空。")
            return
        if not question.strip():
            st.error("问题不能为空。")
            return
        if page_end < page_start:
            st.error("证据结束页不能小于起始页。")
            return

        sample = {
            "sample_id": sample_id.strip(),
            "document_id": document_id,
            "question": question.strip(),
            "answer": answer.strip(),
            "evidence": [
                {
                    "page_start": int(page_start),
                    "page_end": int(page_end),
                    "text": evidence_text.strip(),
                }
            ],
            "question_type": question_type,
        }
        try:
            client.save_evaluation_dataset(name, [sample], append=append)
        except ApiError as exc:
            st.error(f"保存失败：{exc.message}")
            return
        _set_notice("success", f"样本 {sample['sample_id']} 已保存到数据集 {name}。")
        st.rerun()


def _render_jsonl_import(
    datasets: list[dict[str, Any]], documents: list[dict[str, Any]]
) -> None:
    document_ids = {document["document_id"] for document in documents}
    with st.expander("导入 JSONL"):
        st.caption(
            "每行一个 JSON 对象，字段：sample_id、document_id、question、"
            "answer、evidence（page_start/page_end/text）、question_type。"
        )
        uploaded = st.file_uploader(
            "选择 JSONL 文件", type=["jsonl", "json", "txt"], key="evaluation_jsonl"
        )
        name = st.text_input(
            "导入到数据集名称",
            value=datasets[0]["name"] if datasets else "baseline",
            key="evaluation_import_name",
        )
        append = st.checkbox("追加到已有数据集", value=True, key="evaluation_import_append")
        if st.button(
            "导入 JSONL",
            type="primary",
            disabled=uploaded is None or not name.strip(),
            use_container_width=True,
        ):
            assert uploaded is not None
            try:
                summary = client.import_evaluation_dataset(
                    name.strip(),
                    uploaded.getvalue(),
                    filename=uploaded.name,
                    append=append,
                )
            except ApiError as exc:
                st.error(f"导入失败：{exc.message}")
                return
            _set_notice(
                "success",
                f"数据集 {summary['name']} 现有 {summary['sample_count']} 条样本。",
            )
            st.rerun()

        if documents:
            st.caption(
                f"当前可用文档 {len(document_ids)} 份；导入样本的 document_id 必须存在且索引有效。"
            )


def _render_datasets(
    datasets: list[dict[str, Any]], documents: list[dict[str, Any]]
) -> None:
    st.subheader("评测数据集")
    if datasets:
        _render_table(
            [
                {
                    "name": dataset["name"],
                    "sample_count": dataset["sample_count"],
                    "hash": str(dataset["dataset_hash"])[:16],
                    "updated_at": format_time(dataset.get("updated_at")),
                }
                for dataset in datasets
            ],
            [
                ("name", "名称"),
                ("sample_count", "样本数"),
                ("hash", "数据集哈希"),
                ("updated_at", "更新时间"),
            ],
        )
    else:
        st.info("暂无评测数据集。可以手动录入样本，或导入 UTF-8 JSONL 文件。")

    _render_manual_sample(datasets, documents)
    _render_jsonl_import(datasets, documents)

    if not datasets:
        return
    selected = st.selectbox(
        "查看数据集样本",
        options=[dataset["name"] for dataset in datasets],
        key="evaluation_dataset_preview",
    )
    try:
        detail = client.get_evaluation_dataset(selected)
    except ApiError as exc:
        st.error(f"读取数据集失败：{exc.message}")
        return
    samples = detail.get("samples") or []
    st.caption(f"{selected} · 共 {len(samples)} 条样本")
    _render_table(
        [
            {
                "sample_id": sample["sample_id"],
                "document_id": sample["document_id"],
                "question_type": sample.get("question_type", ""),
                "question": sample["question"],
                "pages": ", ".join(
                    (
                        f"{item['page_start']}"
                        if item["page_start"] == item["page_end"]
                        else f"{item['page_start']}-{item['page_end']}"
                    )
                    for item in sample.get("evidence") or []
                ),
            }
            for sample in samples
        ],
        [
            ("sample_id", "样本 ID"),
            ("document_id", "文档"),
            ("question_type", "类型"),
            ("question", "问题"),
            ("pages", "证据页"),
        ],
        max_chars=120,
    )


def _wait_for_evaluation(evaluation_id: str) -> dict[str, Any]:
    """后台评测是异步任务，页面轮询进度直到完成或超时。"""
    status = st.status("评测已提交，等待后台执行…", expanded=True)
    progress_bar = status.progress(0)
    caption = status.empty()
    deadline = time.monotonic() + EVALUATION_WAIT_SECONDS
    detail = client.get_evaluation(evaluation_id)

    while True:
        progress = max(0, min(100, int(detail.get("progress") or 0)))
        progress_bar.progress(progress)
        caption.caption(
            f"{STATUS_LABELS.get(detail.get('status', ''), detail.get('status'))} · "
            f"已完成 {detail.get('completed_samples', 0)}/"
            f"{detail.get('sample_count', 0)} 条样本"
        )
        if detail.get("status") in {"succeeded", "failed"}:
            break
        if time.monotonic() >= deadline:
            status.update(
                label="等待超时，评测仍在后台执行，可稍后刷新页面查看",
                state="error",
            )
            return detail
        time.sleep(2)
        detail = client.get_evaluation(evaluation_id)

    if detail.get("status") == "succeeded":
        status.update(label="评测完成", state="complete")
    else:
        status.update(
            label=detail.get("error_message") or "评测失败", state="error"
        )
    return detail


def _render_run_tab(datasets: list[dict[str, Any]]) -> None:
    st.subheader("运行评测")
    if not datasets:
        st.info("请先在“数据集”页创建至少一个数据集。")
        return

    labels = {dataset["name"]: _dataset_label(dataset) for dataset in datasets}
    dataset_name = st.selectbox(
        "评测数据集",
        options=list(labels),
        format_func=lambda value: labels.get(value, value),
        key="evaluation_run_dataset",
    )
    dataset = next(item for item in datasets if item["name"] == dataset_name)
    st.caption(
        f"数据集哈希 {str(dataset['dataset_hash'])[:16]} · "
        f"{dataset['sample_count']} 条样本"
    )

    left, right = st.columns([0.65, 0.35])
    run_name = left.text_input(
        "评测版本名", value="baseline-v1", key="evaluation_run_name"
    )
    retrieval_k = right.number_input(
        "检索 Top-K", min_value=1, max_value=50, value=8, step=1,
        key="evaluation_retrieval_k",
    )
    enable_bm25 = st.toggle(
        "BM25 混合检索",
        value=False,
        key="evaluation_enable_bm25",
        help="开启后 Dense + BM25 双路召回并用 RRF 融合；关闭时仅走 Dense，便于与基线对比。",
    )
    enable_small_to_big = st.toggle(
        "small-to-big 上下文扩展",
        value=False,
        key="evaluation_enable_small_to_big",
        help="开启后把命中的相邻子片段聚合成父片段送入上下文；关闭时仅使用命中的子片段。",
    )
    enable_rerank = st.toggle(
        "向量重排序",
        value=False,
        key="evaluation_enable_rerank",
        help="开启后先按 Top-K 的 4 倍召回候选，再调用 qwen3-rerank 重排并取最终 Top-K；失败时回退原召回顺序。",
    )
    enable_table_enhancement = st.toggle(
        "表格增强",
        value=False,
        key="evaluation_enable_table_enhancement",
        help="开启后把命中表格还原为带表头层级的 Markdown 送入上下文，引用同时返回结构化表格。",
    )
    enable_image_enhancement = st.toggle(
        "图片增强",
        value=False,
        key="evaluation_enable_image_enhancement",
        help="开启后对命中图片调用视觉模型生成描述（带本地缓存）；未配置模型时保留图注与上下文。",
    )
    st.caption(
        "评测使用非流式回答：Chat 模型负责生成答案，独立 Judge 模型负责计算 "
        "Answer Relevance / Faithfulness；两类模型调用均可能产生费用。"
    )

    if st.button(
        "开始评测",
        type="primary",
        disabled=not run_name.strip(),
        use_container_width=True,
    ):
        try:
            run = client.run_evaluation(
                dataset_name,
                name=run_name.strip(),
                retrieval_k=int(retrieval_k),
                options={
                    "enable_bm25": bool(enable_bm25),
                    "enable_small_to_big": bool(enable_small_to_big),
                    "enable_rerank": bool(enable_rerank),
                    "enable_table_enhancement": bool(enable_table_enhancement),
                    "enable_image_enhancement": bool(enable_image_enhancement),
                },
            )
            st.session_state["last_evaluation_id"] = run["evaluation_id"]
        except ApiError as exc:
            st.error(f"提交评测失败：{exc.message}")
            return
        try:
            detail = _wait_for_evaluation(run["evaluation_id"])
        except ApiError as exc:
            st.error(f"读取评测状态失败：{exc.message}")
            return
        st.session_state["last_evaluation"] = detail

    detail = st.session_state.get("last_evaluation")
    if detail:
        _render_evaluation_summary(detail)

    _render_evaluation_history(detail)


def _render_evaluation_history(current: dict[str, Any] | None) -> None:
    """允许回看历史评测；明细较重，仅在用户主动加载时请求。"""
    try:
        runs = client.list_evaluations(limit=50)
    except ApiError as exc:
        st.error(f"读取历史评测失败：{exc.message}")
        return
    if not runs:
        return

    st.divider()
    st.subheader("历史评测")
    labels = {
        run["evaluation_id"]: (
            f"{run['name']} · {run['dataset_name']} · "
            f"{STATUS_LABELS.get(run.get('status', ''), run.get('status'))} · "
            f"{format_time(run.get('created_at'))}"
        )
        for run in runs
    }
    options = list(labels)
    # 优先定位到本会话刚完成的评测，方便提交后直接看到明细。
    current_id = (current or {}).get("evaluation_id")
    default_index = options.index(current_id) if current_id in options else 0
    selected = st.selectbox(
        "选择评测记录",
        options=options,
        index=default_index,
        format_func=lambda value: labels.get(value, value),
        key="evaluation_history_select",
    )
    if selected == current_id:
        st.caption("上方已展示该次评测的完整结果。")
        return
    loaded = st.session_state.get("evaluation_history_loaded")
    if loaded and loaded.get("evaluation_id") == selected:
        _render_evaluation_summary(loaded)
        return
    if not st.button("加载该次评测明细", key="evaluation_history_load"):
        st.caption("历史明细体积较大，按需加载。")
        return
    try:
        history_detail = client.get_evaluation(selected)
    except ApiError as exc:
        st.error(f"读取评测详情失败：{exc.message}")
        return
    st.session_state["evaluation_history_loaded"] = history_detail
    _render_evaluation_summary(history_detail)


def _render_evaluation_summary(detail: dict[str, Any]) -> None:
    st.divider()
    st.subheader(f"评测结果 · {detail.get('name')}")
    header = st.columns(4)
    header[0].metric(
        "状态", STATUS_LABELS.get(detail.get("status", ""), detail.get("status", ""))
    )
    header[1].metric(
        "样本",
        f"{detail.get('completed_samples', 0)}/{detail.get('sample_count', 0)}",
    )
    header[2].metric("检索 Top-K", detail.get("retrieval_k", "—"))
    header[3].metric("代码版本", detail.get("code_version") or "—")
    st.caption(
        f"配置哈希 {detail.get('config_hash', '')[:16]} · "
        f"数据集 {detail.get('dataset_name')} · "
        f"{format_time(detail.get('created_at'))}"
    )
    if detail.get("error_message"):
        st.error(detail["error_message"])

    _render_retrieval_runtime(detail)
    _render_aggregate_metrics(detail)
    _render_previous_comparison(detail)
    with st.expander("配置快照"):
        st.json(detail.get("config_snapshot") or {})
    show_samples = st.toggle(
        "显示逐样本明细",
        value=False,
        key=f"evaluation_show_samples_{detail.get('evaluation_id') or 'latest'}",
        help="逐样本结果包含 Top-K 命中和引用表格，数据量较大，默认折叠。",
    )
    if show_samples:
        _render_sample_results(detail.get("results") or [])


def _render_retrieval_runtime(detail: dict[str, Any]) -> None:
    runtime = (detail.get("config_snapshot") or {}).get("retrieval_runtime") or {}
    if not runtime:
        return
    channels = runtime.get("channels") or {}
    caption = (
        f"召回通道：Dense {channels.get('dense', 0)} 条 · "
        f"BM25 {channels.get('bm25', 0)} 条 · "
        f"融合 {channels.get('fused', 0)} 条 · "
        f"BM25 {'已生效' if runtime.get('bm25_used') else '未生效'}"
    )
    if runtime.get("bm25_error"):
        caption += f"（回退原因：{runtime['bm25_error']}）"
    small_to_big = runtime.get("small_to_big") or {}
    if small_to_big:
        caption += (
            f" · 上下文扩展：父片段 {small_to_big.get('expanded', 0)} 个，"
            f"上下文 {small_to_big.get('sources', 0)} 块"
        )
    rerank = runtime.get("rerank") or {}
    if rerank:
        caption += (
            f" · 重排：候选 {rerank.get('candidates', 0)} → "
            f"返回 {rerank.get('returned', 0)} 条，"
            f"{'已生效' if rerank.get('used') else '未生效'}"
            f"（{rerank.get('latency_ms', 0)} ms）"
        )
        if rerank.get("error"):
            caption += f"（回退原因：{rerank['error']}）"
    table_enhancement = runtime.get("table_enhancement") or {}
    if table_enhancement:
        caption += (
            f" · 表格增强：命中 {table_enhancement.get('tables', 0)} 张，"
            f"{'已生效' if table_enhancement.get('used') else '未命中表格'}"
        )
    image_enhancement = runtime.get("image_enhancement") or {}
    if image_enhancement:
        caption += (
            f" · 图片增强：已描述 {image_enhancement.get('images', 0)}/"
            f"{image_enhancement.get('candidates', 0)} 张，"
            f"缓存 {image_enhancement.get('cache_hits', 0)} 次"
            f"（{image_enhancement.get('latency_ms', 0)} ms）"
        )
        errors = image_enhancement.get("errors") or []
        if errors:
            caption += f"（回退：{errors[0]}）"
    st.caption(caption)


def _find_previous_run(detail: dict[str, Any]) -> dict[str, Any] | None:
    """按同数据集、同 Top-K 且创建时间更早的条件定位上一评测版本。"""
    try:
        runs = client.list_evaluations(limit=100)
    except ApiError:
        return None
    created_at = detail.get("created_at") or ""
    for run in runs:
        if run.get("evaluation_id") == detail.get("evaluation_id"):
            continue
        if run.get("status") != "succeeded":
            continue
        if run.get("dataset_hash") != detail.get("dataset_hash"):
            continue
        if run.get("retrieval_k") != detail.get("retrieval_k"):
            continue
        if created_at and (run.get("created_at") or "") >= created_at:
            continue
        return run
    return None


def _render_previous_comparison(detail: dict[str, Any]) -> None:
    if detail.get("status") != "succeeded":
        return
    previous = _find_previous_run(detail)
    if previous is None:
        st.caption("未找到同数据集、同 Top-K 的历史版本，暂无自动对比。")
        return
    try:
        comparison = client.compare_evaluations(
            previous["evaluation_id"], detail["evaluation_id"]
        )
    except ApiError as exc:
        st.caption(f"自动对比失败：{exc.message}")
        return
    st.markdown(
        f"**与上一版本自动对比** · {previous['name']} → {detail['name']}"
    )
    _render_comparison(comparison, show_caption=False)


def _render_aggregate_metrics(detail: dict[str, Any]) -> None:
    metrics = detail.get("metrics") or {}
    columns = st.columns(5)
    for column, (key, label) in zip(columns, METRIC_LABELS.items()):
        column.metric(label, _format_metric(metrics.get(key)))

    latency = metrics.get("latency_ms") or {}
    latency_columns = st.columns(4)
    latency_columns[0].metric("P50 延迟", _format_duration(latency.get("p50")))
    latency_columns[1].metric("P95 延迟", _format_duration(latency.get("p95")))
    latency_columns[2].metric(
        "检索 P50", _format_duration(latency.get("retrieval_p50"))
    )
    latency_columns[3].metric(
        "生成 P50", _format_duration(latency.get("generation_p50"))
    )
    latency_columns = st.columns(4)
    latency_columns[0].metric(
        "检索 P95", _format_duration(latency.get("retrieval_p95"))
    )
    latency_columns[1].metric(
        "生成 P95", _format_duration(latency.get("generation_p95"))
    )
    latency_columns[2].metric(
        "重排 P50", _format_duration(latency.get("rerank_p50"))
    )
    latency_columns[3].metric(
        "重排 P95", _format_duration(latency.get("rerank_p95"))
    )
    counts = metrics.get("metric_sample_counts") or {}
    st.caption(
        f"成功 {metrics.get('succeeded_samples', 0)} 条，"
        f"失败 {metrics.get('failed_samples', 0)} 条；"
        f"指标样本数：Recall/MRR/引用精度 "
        f"{counts.get('recall_at_k', 0)}，评审 {counts.get('answer_relevance', 0)}。"
    )

    by_type = metrics.get("by_question_type") or {}
    if by_type:
        st.markdown("**按问题类型**")
        rows = [
            {
                "type": question_type,
                "samples": entry.get("sample_count", 0),
                **{
                    key: _format_metric(entry.get(key))
                    for key in METRIC_LABELS
                },
            }
            for question_type, entry in by_type.items()
        ]
        _render_table(
            rows,
            [
                ("type", "类型"),
                ("samples", "样本"),
                ("recall_at_k", "Recall@K"),
                ("mrr", "MRR"),
                ("citation_precision", "Citation Precision"),
                ("answer_relevance", "Answer Relevance"),
                ("faithfulness", "Faithfulness"),
            ],
        )


def _render_sample_results(results: list[dict[str, Any]]) -> None:
    if not results:
        st.info("暂无样本结果。评测可能仍在执行。")
        return
    st.markdown("**样本明细**")
    for result in results:
        status = result.get("status", "")
        title = (
            f"{result.get('sample_id')} · "
            f"{STATUS_LABELS.get(status, status)} · "
            f"{str(result.get('question') or '')[:50]}"
        )
        with st.expander(title):
            st.markdown(f"**问题**：{result.get('question', '')}")
            if result.get("error_message"):
                st.error(result["error_message"])
            if result.get("answer_markdown"):
                st.markdown(result["answer_markdown"])
                render_citations(result.get("citations") or [], client=client)
            if result.get("judge_reason"):
                st.caption(f"评审理由：{result['judge_reason']}")
            if result.get("judge_error"):
                st.warning(f"评审失败：{result['judge_error']}")

            metrics = result.get("metrics") or {}
            columns = st.columns(5)
            for column, (key, label) in zip(columns, METRIC_LABELS.items()):
                column.metric(label, _format_metric(metrics.get(key)))

            hits = result.get("hits") or []
            if hits:
                st.caption("Top-K 检索结果")
                _render_table(
                    [
                        {
                            "pages": (
                                f"{hit['page_start']}"
                                if hit["page_start"] == hit["page_end"]
                                else f"{hit['page_start']}-{hit['page_end']}"
                            ),
                            "section": hit.get("section", ""),
                            "retrieval": {
                                "hybrid": "混合",
                                "rerank": "重排",
                                "bm25": "BM25",
                            }.get(hit.get("retrieval"), "Dense"),
                            "score": round(float(hit.get("score") or 0), 4),
                            "content": str(hit.get("content") or ""),
                        }
                        for hit in hits
                    ],
                    [
                        ("pages", "页码"),
                        ("section", "章节"),
                        ("retrieval", "通道"),
                        ("score", "分数"),
                        ("content", "内容"),
                    ],
                    max_chars=120,
                )
            _render_retrieval_trace(result.get("retrieval_trace") or {})
            timings = result.get("timings_ms") or {}
            st.caption(
                f"耗时：检索 {timings.get('retrieval', 0)} ms"
                f"（其中重排 {timings.get('rerank', 0)} ms） · "
                f"生成 {timings.get('generation', 0)} ms · "
                f"评审 {timings.get('judge', 0)} ms · "
                f"总计 {timings.get('total', 0)} ms"
            )


def _render_retrieval_trace(trace: dict[str, Any]) -> None:
    if not trace:
        return
    with st.expander("召回轨迹（Dense / BM25 / 融合 / 重排 / 上下文扩展）"):
        for channel, label in (
            ("dense", "Dense"),
            ("bm25", "BM25"),
            ("fused", "融合"),
        ):
            items = trace.get(channel) or []
            st.markdown(f"**{label}** · {len(items)} 条")
            if not items:
                continue
            rows = []
            for item in items:
                page_start = item.get("page_start")
                page_end = item.get("page_end")
                pages = (
                    "—"
                    if page_start is None
                    else (
                        str(page_start)
                        if page_start == page_end
                        else f"{page_start}-{page_end}"
                    )
                )
                ranks = item.get("ranks") or {}
                rows.append(
                    {
                        "rank": item.get("rank"),
                        "pages": pages,
                        "section": item.get("section", ""),
                        "score": round(float(item.get("score") or 0), 4),
                        "sources": " ".join(
                            f"{key}#{value}" for key, value in ranks.items()
                        ),
                        "content": str(item.get("content") or ""),
                    }
                )
            _render_table(
                rows,
                [
                    ("rank", "排名"),
                    ("pages", "页码"),
                    ("section", "章节"),
                    ("score", "分数"),
                    ("sources", "各路排名"),
                    ("content", "内容"),
                ],
                max_chars=80,
            )

        rerank_items = trace.get("rerank") or []
        st.markdown(f"**重排** · {len(rerank_items)} 条")
        if rerank_items:
            _render_table(
                [
                    {
                        "before": item.get("before_rank"),
                        "after": item.get("after_rank"),
                        "rerank_score": item.get("rerank_score"),
                        "previous_score": item.get("previous_score"),
                        "pages": (
                            str(item.get("page_start"))
                            if item.get("page_start") == item.get("page_end")
                            else f"{item.get('page_start')}-{item.get('page_end')}"
                        ),
                        "section": item.get("section", ""),
                        "sources": " ".join(
                            f"{key}#{value}"
                            for key, value in (item.get("sources") or {}).items()
                        ),
                        "content": str(item.get("content") or ""),
                    }
                    for item in rerank_items
                ],
                [
                    ("before", "原排名"),
                    ("after", "重排后"),
                    ("rerank_score", "重排分数"),
                    ("previous_score", "原分数"),
                    ("pages", "页码"),
                    ("section", "章节"),
                    ("sources", "各路排名"),
                    ("content", "内容"),
                ],
                max_chars=80,
            )

        expansion = trace.get("small_to_big") or {}
        expanded_items = expansion.get("expanded") or []
        st.markdown(f"**上下文扩展（父片段）** · {len(expanded_items)} 个")
        if expanded_items:
            _render_table(
                [
                    {
                        "pages": (
                            str(item.get("page_start"))
                            if item.get("page_start") == item.get("page_end")
                            else f"{item.get('page_start')}-{item.get('page_end')}"
                        ),
                        "section": item.get("section", ""),
                        "children": item.get("child_count"),
                        "chars": item.get("content_chars"),
                        "matched": " ".join(
                            f"{chunk_id.split('__')[-1]}@{rank}"
                            for chunk_id, rank in zip(
                                item.get("matched_chunk_ids") or [],
                                item.get("matched_hit_ranks") or [],
                            )
                        ),
                    }
                    for item in expanded_items
                ],
                [
                    ("pages", "页码"),
                    ("section", "章节"),
                    ("children", "子片段"),
                    ("chars", "父片段字符"),
                    ("matched", "命中子片段@排名"),
                ],
            )
        elif expansion:
            st.caption("本次没有可聚合的相邻子片段，上下文仍使用命中的子片段。")


def _render_compare_tab() -> None:
    st.subheader("版本对比")
    try:
        runs = client.list_evaluations(limit=100)
    except ApiError as exc:
        st.error(f"读取评测列表失败：{exc.message}")
        return
    if not runs:
        st.info("暂无评测记录。请先在“运行评测”页执行一次评测。")
        return

    labels = {
        run["evaluation_id"]: (
            f"{run['name']} · {run['dataset_name']} · "
            f"{format_time(run.get('created_at'))}"
        )
        for run in runs
    }
    options = list(labels)
    base_id = st.selectbox(
        "基线版本",
        options=options,
        format_func=lambda value: labels.get(value, value),
        key="evaluation_compare_base",
    )
    candidate_id = st.selectbox(
        "候选版本",
        options=options,
        index=min(1, len(options) - 1),
        format_func=lambda value: labels.get(value, value),
        key="evaluation_compare_candidate",
    )
    if base_id == candidate_id:
        st.warning("基线与候选是同一版本，对比结果没有意义。")

    if st.button("生成对比", type="primary", use_container_width=True):
        try:
            comparison = client.compare_evaluations(base_id, candidate_id)
        except ApiError as exc:
            st.error(f"对比失败：{exc.message}")
            return
        st.session_state["evaluation_comparison"] = comparison

    comparison = st.session_state.get("evaluation_comparison")
    if not comparison:
        return
    _render_comparison(comparison)


def _render_comparison(
    comparison: dict[str, Any], *, show_caption: bool = True
) -> None:
    if not comparison.get("comparable"):
        st.warning("两次评测的数据集不同，指标不可直接比较。")
    if show_caption:
        st.caption(
            f"基线 {comparison['base']['name']} → "
            f"候选 {comparison['candidate']['name']}"
        )

    metric_rows = []
    for key, label in METRIC_LABELS.items():
        item = (comparison.get("metrics") or {}).get(key) or {}
        metric_rows.append(
            {
                "指标": label,
                "基线": _format_metric(item.get("base")),
                "候选": _format_metric(item.get("candidate")),
                "变化": _format_delta(item.get("delta")),
            }
        )
    _render_table(
        metric_rows,
        [("指标", "指标"), ("基线", "基线"), ("候选", "候选"), ("变化", "变化")],
    )

    latency_rows = []
    latency_labels = {
        "p50": "总延迟 P50",
        "p95": "总延迟 P95",
        "retrieval_p50": "检索 P50",
        "retrieval_p95": "检索 P95",
        "generation_p50": "生成 P50",
        "generation_p95": "生成 P95",
        "rerank_p50": "重排 P50",
        "rerank_p95": "重排 P95",
    }
    for key, label in latency_labels.items():
        item = (comparison.get("latency_ms") or {}).get(key) or {}
        latency_rows.append(
            {
                "延迟": label,
                "基线": _format_duration(item.get("base")),
                "候选": _format_duration(item.get("candidate")),
                "变化": (
                    "—"
                    if item.get("delta") is None
                    else f"{float(item['delta']):+.0f} ms"
                ),
            }
        )
    _render_table(
        latency_rows,
        [("延迟", "延迟"), ("基线", "基线"), ("候选", "候选"), ("变化", "变化")],
    )


st.title("评测基线")
st.caption(
    "用固定数据集比较检索与引用质量；指标包含 Recall@K、MRR、"
    "Citation Precision、Answer Relevance、Faithfulness 和 P50/P95 延迟（含重排耗时）。"
)
_show_notice()

try:
    datasets = client.list_evaluation_datasets()
except ApiError as exc:
    st.error(f"读取评测数据集失败：{exc.message}")
    datasets = []

documents = _indexed_documents()

# 保持默认页签（前端本地切换，不触发 rerun，因此不会出现蒙层）；
# 重内容（历史明细、逐样本结果）改为用户主动加载，避免页签串行执行时拖慢切换。
tabs = st.tabs(["数据集", "运行评测", "版本对比"])
with tabs[0]:
    _render_datasets(datasets, documents)
with tabs[1]:
    _render_run_tab(datasets)
with tabs[2]:
    _render_compare_tab()
