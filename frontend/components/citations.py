from __future__ import annotations

import re
from typing import Any

import streamlit as st

CITATION_SUFFIX = re.compile(r"(\d+)$")


def render_citations(
    citations: list[dict[str, Any]] | None,
    *,
    client: Any = None,
) -> None:
    if not citations:
        st.caption("本次回答没有可展示的引用。")
        return

    st.markdown("**引用来源**")
    for fallback, citation in enumerate(citations, start=1):
        number = _citation_number(citation, fallback)
        file_name = citation.get("file_name") or "未知文档"
        page_start = citation.get("page_start")
        page_end = citation.get("page_end")
        page_text = (
            f"第 {page_start} 页"
            if page_start == page_end or not page_end
            else f"第 {page_start}-{page_end} 页"
        )
        with st.container(border=True):
            st.markdown(f"**[{number}] {file_name}** · {page_text}")
            section = citation.get("section")
            if section:
                st.caption(f"章节：{section}")
            if citation.get("expanded"):
                matched = len(citation.get("chunk_ids") or [])
                st.caption(f"上下文扩展：由 {matched} 个命中子片段聚合为父片段")

            content_type = citation.get("content_type")
            if content_type == "table" and citation.get("table"):
                _render_table(citation["table"], citation, client)
            elif content_type in {"image", "chart"} and citation.get("image"):
                _render_image(citation["image"], citation, client)
            else:
                quote = citation.get("quote")
                if quote:
                    st.caption(quote)


def _render_table(table: dict[str, Any], citation: dict[str, Any], client: Any) -> None:
    for caption in table.get("caption") or []:
        if str(caption).strip():
            st.markdown(f"**{caption}**")
    markdown = table.get("markdown")
    if markdown:
        st.markdown(markdown)
    for footnote in table.get("footnote") or []:
        if str(footnote).strip():
            st.caption(footnote)
    if table.get("image"):
        _render_asset_image(
            table["image"], citation, client, caption="表格截图（解析产物）"
        )
    quote = citation.get("quote")
    if quote:
        with st.expander("表格原文"):
            st.text(quote)


def _render_image(image: dict[str, Any], citation: dict[str, Any], client: Any) -> None:
    caption = image.get("caption")
    if caption:
        st.markdown(f"**{caption}**")
    _render_asset_image(image.get("path"), citation, client, caption=caption)
    # 视觉描述与图片上下文只服务于回答生成，引用区仅展示文档原始内容。
    if not image.get("description"):
        quote = citation.get("quote")
        if quote:
            st.caption(quote)


def _render_asset_image(
    asset_path: str | None,
    citation: dict[str, Any],
    client: Any,
    *,
    caption: str | None,
) -> None:
    if not asset_path or client is None:
        return
    document_id = citation.get("document_id")
    if not document_id:
        return
    try:
        st.image(
            client.document_asset_url(document_id, asset_path),
            caption=caption or None,
        )
    except Exception:  # noqa: BLE001 - 图片缺失时引用其余内容仍应可读
        st.caption("图片资源加载失败，已保留图注与文字描述。")


def _citation_number(citation: dict[str, Any], fallback: int) -> int:
    match = CITATION_SUFFIX.search(str(citation.get("citation_id") or ""))
    return int(match.group(1)) if match else fallback
