from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import ApiClient, ApiError
from components.feature_controls import render_feature_controls
from components.task_status import parser_mode_label

st.set_page_config(page_title="ONERAG", layout="wide")

client = ApiClient()

with st.sidebar:
    st.title("ONERAG")
    st.caption("中文 PDF 文档问答工作台")

    config = None
    health = None
    try:
        health = client.health()
        config = client.get_config()
    except ApiError as exc:
        st.error("后端未连接")
        st.caption(exc.message)
        st.caption("请先启动 FastAPI 服务（默认 8000 端口）。")

    if config is not None and health is not None:
        st.success(f"后端已连接 · v{health.get('version', '未知')}")
        models = config.get("models") or {}
        embedding = models.get("embedding") or {}
        chat_model = models.get("chat") or {}
        reranker_model = models.get("reranker") or {}
        vision_model = models.get("vision") or {}
        judge_model = models.get("judge") or {}
        st.caption(
            f"Embedding：{embedding.get('name', '—')}"
            f"（{embedding.get('dimension', '—')} 维）"
        )
        st.caption(f"Chat：{chat_model.get('name', '—')}")
        st.caption(f"Rerank：{reranker_model.get('name', '—')}")
        st.caption(f"图片增强 Vision：{vision_model.get('name', '—')}")
        st.caption(f"评测 Judge：{judge_model.get('name', '—')}")

    st.divider()
    st.subheader("MinerU 解析方式")

    parser = (config or {}).get("parser") or {}
    capabilities = (config or {}).get("capabilities") or {}
    online_ok = bool(capabilities.get("mineru_online_configured"))
    local_ok = bool(capabilities.get("mineru_local_available"))
    if config is not None:
        st.caption(f"在线 API：{'已配置 Key' if online_ok else '未配置 Key'}")
        st.caption(f"本地部署：{'命令可用' if local_ok else '未检测到本地命令'}")

    if "parser_mode" not in st.session_state:
        st.session_state["parser_mode"] = parser.get("mode", "local")
    st.radio(
        "选择解析方式",
        ["local", "online"],
        key="parser_mode",
        format_func=parser_mode_label,
        horizontal=True,
    )
    if config is not None:
        if st.session_state["parser_mode"] == "online" and not online_ok:
            st.warning("在线解析未配置 MINERU_ONLINE_API_KEY。")
        if st.session_state["parser_mode"] == "local" and not local_ok:
            st.warning(
                "未检测到本地 MinerU 命令，请安装 MinerU 4.x 并配置 MINERU_LOCAL_COMMAND。"
            )
        if not capabilities.get("models_configured"):
            st.warning("未配置模型 API Key（AGI_API_KEY），索引与问答将无法调用模型。")

    st.divider()
    st.subheader("功能开关")
    st.session_state["features"] = render_feature_controls()

    if st.session_state.get("chat_history"):
        st.divider()
        if st.button("清空问答记录", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    st.divider()
    st.caption("Phase 5 · Dense + BM25 + small-to-big + Rerank")

navigation = st.navigation(
    [
        st.Page("pages/documents.py", title="文档管理", default=True),
        st.Page("pages/chat.py", title="文档问答"),
        st.Page("pages/evaluation.py", title="评测基线"),
    ]
)
navigation.run()
