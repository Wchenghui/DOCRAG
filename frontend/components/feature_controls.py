from __future__ import annotations

import streamlit as st

FEATURE_CONTROLS: tuple[tuple[str, str, str | None], ...] = (
    ("enable_streaming", "流式输出", None),
    ("enable_bm25", "BM25 混合检索", None),
    ("enable_small_to_big", "small-to-big 上下文扩展", None),
    ("enable_rerank", "向量重排序", None),
    ("enable_table_enhancement", "表格增强", None),
    ("enable_image_enhancement", "图片增强", None),
    ("enable_query_classification", "问题分类", "未排期"),
)

FEATURE_DEFAULTS = {
    key: (key == "enable_streaming") for key, _, _ in FEATURE_CONTROLS
}

FEATURE_HELP = {
    "enable_streaming": "关闭后使用一次性响应，回答与引用内容不变",
    "enable_bm25": "开启后同时走 Dense 与 BM25 召回并用 RRF 融合；关闭时仅走 Dense",
    "enable_small_to_big": "先用子片段召回，再把命中的相邻子片段聚合成父片段送入上下文；关闭时仅使用命中的子片段",
    "enable_rerank": "对召回候选调用 qwen3-rerank 重排后再取最终 Top-K；失败时回退原召回顺序",
    "enable_table_enhancement": "把命中表格还原为带表头层级的 Markdown 后送入上下文，并返回结构化引用",
    "enable_image_enhancement": "对命中图片调用通义千问视觉模型生成描述（带本地缓存）；未配置模型时保留图注与上下文",
    "enable_query_classification": "尚未排期实现；当前请求中强制关闭，检索统一使用配置参数",
}


def render_feature_controls() -> dict[str, bool]:
    values: dict[str, bool] = {}
    for key, label, phase in FEATURE_CONTROLS:
        state_key = f"feature_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = FEATURE_DEFAULTS[key]
        if phase is not None:
            st.session_state[state_key] = False
        values[key] = st.toggle(
            label,
            key=state_key,
            disabled=phase is not None,
            help=(
                FEATURE_HELP.get(key)
                or f"{phase}：当前请求中强制关闭"
            ),
        )
    st.caption(
        "灰色开关为未排期的占位功能，当前请求中强制关闭；"
        "BM25 不可用时会自动回退 Dense，small-to-big 无可用父片段时保持子片段，"
        "重排失败时回退原召回顺序；表格/图片增强关闭时引用回退为纯文本，"
        "视觉模型未配置或调用失败时保留原图注与上下文。"
    )
    return values
