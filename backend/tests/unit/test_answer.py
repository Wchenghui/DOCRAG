from __future__ import annotations

import json

from app.domain.schemas import Chunk
from app.generation.answer import _log_retrieval_trace
from app.retrieval.context_builder import ContextSource


def _stage_json(message: str, header: str):
    lines = message.split("\n")
    start = lines.index(header) + 1
    block: list[str] = []
    for line in lines[start:]:
        if line.strip() == "" or line.startswith("── ") or line.startswith("====="):
            break
        block.append(line)
    return json.loads("\n".join(block))


def test_log_retrieval_trace_prints_described_sections_per_stage(caplog) -> None:
    trace = {
        "dense": [
            {"chunk_id": "c1", "rank": 1, "score": 0.9123, "content": "切片内容"}
        ],
        "fused": [
            {"chunk_id": "c1", "rank": 1, "score": 0.032, "content": "切片内容"}
        ],
        "small_to_big": {"expanded_sources": 1},
    }
    sources = [
        ContextSource(
            number=1,
            chunk=Chunk(
                chunk_id="c1",
                document_id="doc1",
                content="最终上下文块内容",
                page_start=3,
                page_end=4,
                section_path=["第一章", "第二节"],
            ),
            document_id="doc1",
            file_name="薪酬制度.pdf",
            matched_chunk_ids=("c1", "c2"),
            expanded=True,
        )
    ]

    with caplog.at_level("INFO"):
        _log_retrieval_trace(
            "问题？",
            trace,
            sources=sources,
            context_sources=1,
            context_chars=123,
            dropped_chunks=1,
            elapsed_ms=45,
        )

    assert len(caplog.records) == 1
    message = caplog.records[0].message
    assert message.startswith("===== 检索轨迹开始 =====")
    assert message.rstrip().endswith("===== 检索轨迹结束 =====")
    assert "问题：问题？" in message
    assert "检索耗时：45 ms" in message
    # 每个阶段有中文描述标题，且按空行分隔。
    dense_header = "── 第1步 Dense 向量召回 · 1 条 ──"
    fused_header = "── 第2步 RRF 融合排序 · 1 条 ──"
    stb_header = "── 第3步 small-to-big 上下文扩展 ──"
    final_header = "── 第4步 最终进入上下文的切片 · 1 个 · 共 123 字 · 预算丢弃 1 个 ──"
    for header in (dense_header, fused_header, stb_header, final_header):
        assert header in message
    # 标题行之后紧跟该阶段的 JSON 块。
    assert _stage_json(message, dense_header) == trace["dense"]
    assert _stage_json(message, fused_header) == trace["fused"]
    assert _stage_json(message, stb_header) == trace["small_to_big"]
    assert _stage_json(message, final_header) == [
        {
            "number": 1,
            "file_name": "薪酬制度.pdf",
            "page_start": 3,
            "page_end": 4,
            "section": "第一章/第二节",
            "matched_chunk_ids": ["c1", "c2"],
            "expanded": True,
            "content": "最终上下文块内容",
        }
    ]


def test_log_retrieval_trace_includes_enhancement_stages(caplog) -> None:
    trace = {"dense": [{"chunk_id": "c1", "rank": 1, "score": 0.9, "content": "x"}]}

    with caplog.at_level("INFO"):
        _log_retrieval_trace(
            "q",
            trace,
            sources=[],
            context_sources=1,
            context_chars=10,
            dropped_chunks=0,
            elapsed_ms=10,
            table_enhancement={"used": True, "tables": 2},
            image_enhancement={
                "used": True,
                "images": 1,
                "candidates": 2,
                "attempts": 1,
                "cache_hits": 1,
                "model": "qwen3-vl-plus",
                "latency_ms": 800,
                "errors": [],
            },
        )

    message = caplog.records[0].message
    table_header = "── 第2步 表格增强 · 命中 2 张 ──"
    image_header = "── 第3步 图片增强 · 描述 1/2 张 · 缓存命中 1 · 耗时 800 ms ──"
    final_header = "── 第4步 最终进入上下文的切片 · 1 个 · 共 10 字 · 预算丢弃 0 个 ──"
    assert table_header in message
    assert image_header in message
    assert final_header in message
    assert _stage_json(message, table_header) == {"used": True, "tables": 2}
    assert _stage_json(message, image_header)["cache_hits"] == 1


def test_log_retrieval_trace_omits_enhancement_stages_when_not_requested(caplog) -> None:
    with caplog.at_level("INFO"):
        _log_retrieval_trace(
            "q",
            {"dense": [{"chunk_id": "c1", "rank": 1, "score": 0.9, "content": "x"}]},
            sources=[],
            context_sources=1,
            context_chars=10,
            dropped_chunks=0,
            elapsed_ms=10,
        )

    message = caplog.records[0].message
    assert "表格增强" not in message
    assert "图片增强" not in message
