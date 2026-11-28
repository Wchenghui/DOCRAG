from __future__ import annotations

from pathlib import Path

import pytest

from app.core.errors import AppError
from app.domain.schemas import Chunk
from app.retrieval.context_builder import ContextHit
from app.retrieval.enhancements import CHART_DESCRIPTION_PROMPT, enhance_hits
from app.retrieval.image_cache import ImageDescriptionCache


class FakeVision:
    model_name = "fake-vision"

    def __init__(self, *, fail: bool = False, description: str = "图中展示了系统流程。") -> None:
        self.fail = fail
        self.description = description
        self.calls: list[tuple[Path, str]] = []

    def describe_image(self, image_path: Path, *, prompt: str) -> str:
        self.calls.append((image_path, prompt))
        if self.fail:
            raise AppError("模拟视觉失败", code="fake_vision_failed", status_code=502)
        return self.description


def _table_chunk() -> Chunk:
    return Chunk(
        chunk_id="doc_1__c0001",
        document_id="doc_1",
        content="表1 准入标准\n姓名 | 准入标准/学历\n张三 | 本科",
        page_start=2,
        page_end=2,
        section_path=["第二章"],
        content_type="table",
        order_index=1,
        metadata={
            "table": {
                "header_labels": ["姓名", "准入标准/学历"],
                "headers": [["姓名", "准入标准"], ["姓名", "学历"]],
                "rows": [["张三", "本科"]],
                "caption": ["表1 准入标准"],
                "footnote": ["说明：单位万元"],
                "markdown": "| 姓名 | 准入标准/学历 |\n| --- | --- |\n| 张三 | 本科 |",
                "image": "assets/images/page_1_table_1.jpg",
            }
        },
    )


def _image_chunk() -> Chunk:
    return Chunk(
        chunk_id="doc_1__c0002",
        document_id="doc_1",
        content="图1 系统流程\n系统流程从上传开始。",
        page_start=3,
        page_end=3,
        section_path=["第三章"],
        content_type="image",
        order_index=2,
        metadata={
            "image": {
                "path": "assets/images/page_2_image_1.jpg",
                "caption": "图1 系统流程",
                "context": "系统流程从上传开始。",
            }
        },
    )


def _chart_chunk() -> Chunk:
    return Chunk(
        chunk_id="doc_1__c0003",
        document_id="doc_1",
        content="图6 光缆线路总长度\n来源：CNNIC",
        page_start=4,
        page_end=4,
        section_path=["第三章"],
        content_type="chart",
        order_index=3,
        metadata={
            "image": {
                "path": "assets/images/page_3_chart_1.jpg",
                "caption": "图6 光缆线路总长度",
                "context": "来源：CNNIC",
            }
        },
    )


def _prepare_asset(tmp_path: Path) -> Path:
    # enhance_hits 的 assets_root 是 parsed 根目录，图片实际位于 <doc>/assets 下。
    image = tmp_path / "doc_1" / "assets" / "images" / "page_2_image_1.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fake-image")
    return image


def _prepare_chart_asset(tmp_path: Path) -> Path:
    chart = tmp_path / "doc_1" / "assets" / "images" / "page_3_chart_1.jpg"
    chart.parent.mkdir(parents=True, exist_ok=True)
    chart.write_bytes(b"fake-chart")
    return chart


def test_table_enhancement_renders_markdown_with_caption_and_footnote(tmp_path) -> None:
    table = _table_chunk()
    outcome = enhance_hits(
        [ContextHit(chunk=table, matched_chunk_ids=(table.chunk_id,))],
        enable_table=True,
        enable_image=False,
        assets_root=tmp_path,
        vision=None,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    chunk = outcome.hits[0].chunk
    assert outcome.table_count == 1
    assert chunk.content == (
        "表1 准入标准\n"
        "| 姓名 | 准入标准/学历 |\n"
        "| --- | --- |\n"
        "| 张三 | 本科 |\n"
        "说明：单位万元"
    )
    assert chunk.metadata["table"]["rendered"] is True
    # 原文切片对象不应被就地修改，命中快照仍保留原始内容。
    assert table.content.startswith("表1 准入标准\n姓名")


def test_table_enhancement_disabled_keeps_plain_content(tmp_path) -> None:
    table = _table_chunk()
    outcome = enhance_hits(
        [ContextHit(chunk=table)],
        enable_table=False,
        enable_image=False,
        assets_root=tmp_path,
        vision=None,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    assert outcome.table_count == 0
    assert outcome.hits[0].chunk.content == table.content


def test_image_enhancement_describes_and_caches(tmp_path) -> None:
    _prepare_asset(tmp_path)
    image = _image_chunk()
    vision = FakeVision()
    cache = ImageDescriptionCache(tmp_path / "cache.json")
    kwargs = {
        "enable_table": False,
        "enable_image": True,
        "assets_root": tmp_path,
        "vision": vision,
        "cache": cache,
        "prompt": "描述图片",
        "prompt_version": "v1",
        "max_images": 4,
        "max_description_chars": 200,
    }

    first = enhance_hits(
        [ContextHit(chunk=image, matched_chunk_ids=(image.chunk_id,))], **kwargs
    )
    assert first.image_count == 1
    assert first.cache_hits == 0
    assert len(vision.calls) == 1
    described = first.hits[0].chunk
    assert "图片内容：图中展示了系统流程。" in described.content
    assert described.metadata["image"]["description"] == "图中展示了系统流程。"
    assert described.metadata["image"]["description_source"] == "vision"

    second = enhance_hits(
        [ContextHit(chunk=image, matched_chunk_ids=(image.chunk_id,))], **kwargs
    )
    assert second.image_count == 1
    assert second.cache_hits == 1
    assert len(vision.calls) == 1
    assert (
        second.hits[0].chunk.metadata["image"]["description_source"] == "cache"
    )


def test_image_caption_is_used_when_enhancement_disabled(tmp_path) -> None:
    _prepare_asset(tmp_path)
    image = _image_chunk()
    vision = FakeVision()

    outcome = enhance_hits(
        [ContextHit(chunk=image)],
        enable_table=False,
        enable_image=False,
        assets_root=tmp_path,
        vision=vision,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    assert outcome.image_count == 0
    assert outcome.hits[0].chunk.content == image.content
    assert vision.calls == []


def test_image_enhancement_failure_falls_back_with_error(tmp_path) -> None:
    _prepare_asset(tmp_path)
    image = _image_chunk()

    outcome = enhance_hits(
        [ContextHit(chunk=image)],
        enable_table=False,
        enable_image=True,
        assets_root=tmp_path,
        vision=FakeVision(fail=True),
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    assert outcome.image_count == 0
    assert outcome.image_candidates == 1
    assert outcome.errors
    assert "模拟视觉失败" in outcome.errors[0]
    assert outcome.hits[0].chunk.content == image.content


def test_missing_asset_is_reported_without_calling_vision(tmp_path) -> None:
    image = _image_chunk()
    vision = FakeVision()

    outcome = enhance_hits(
        [ContextHit(chunk=image)],
        enable_table=False,
        enable_image=True,
        assets_root=tmp_path,
        vision=vision,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    assert outcome.image_count == 0
    assert outcome.errors
    assert "图片文件不存在" in outcome.errors[0]
    assert vision.calls == []


def test_failed_vision_calls_consume_image_budget(tmp_path) -> None:
    _prepare_asset(tmp_path)
    chunks = [
        _image_chunk().model_copy(
            update={"chunk_id": f"doc_1__c{i:04d}", "order_index": i}
        )
        for i in range(7)
    ]
    vision = FakeVision(fail=True)

    outcome = enhance_hits(
        [ContextHit(chunk=chunk) for chunk in chunks],
        enable_table=False,
        enable_image=True,
        assets_root=tmp_path,
        vision=vision,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=4,
        max_description_chars=200,
    )

    # 失败调用同样占用预算，避免限流/超时时把剩余图片全部打一遍。
    assert outcome.image_candidates == 7
    assert outcome.image_attempts == 4
    assert len(vision.calls) == 4
    assert outcome.image_count == 0
    assert len(outcome.errors) == 4


def test_cached_description_does_not_consume_image_budget(tmp_path) -> None:
    _prepare_asset(tmp_path)
    first = _image_chunk()
    second = first.model_copy(
        update={
            "chunk_id": "doc_1__c0003",
            "order_index": 3,
            "metadata": {
                "image": {
                    "path": "assets/images/page_2_image_1.jpg",
                    "caption": "",
                    "context": "",
                }
            },
        }
    )
    vision = FakeVision()
    cache = ImageDescriptionCache(tmp_path / "cache.json")
    cache.put(
        cache.key_for(
            tmp_path / "doc_1" / "assets" / "images" / "page_2_image_1.jpg",
            vision.model_name,
            "v1",
        ),
        "缓存中的描述",
    )

    outcome = enhance_hits(
        [ContextHit(chunk=first), ContextHit(chunk=second)],
        enable_table=False,
        enable_image=True,
        assets_root=tmp_path,
        vision=vision,
        cache=cache,
        prompt="描述图片",
        prompt_version="v1",
        max_images=1,
        max_description_chars=200,
    )

    assert outcome.cache_hits == 2
    assert outcome.image_attempts == 0
    assert outcome.image_count == 2
    assert vision.calls == []


def test_image_and_chart_use_distinct_prompts_and_cache_keys(tmp_path) -> None:
    image_asset = _prepare_asset(tmp_path)
    chart_asset = _prepare_chart_asset(tmp_path)
    image = _image_chunk()
    chart = _chart_chunk()
    vision = FakeVision()
    cache = ImageDescriptionCache(tmp_path / "cache.json")
    kwargs = {
        "enable_table": False,
        "enable_image": True,
        "assets_root": tmp_path,
        "vision": vision,
        "cache": cache,
        "prompt": "描述图片",
        "prompt_version": "v1",
        "max_images": 4,
        "max_description_chars": 200,
    }
    hits = [
        ContextHit(chunk=image, matched_chunk_ids=(image.chunk_id,)),
        ContextHit(chunk=chart, matched_chunk_ids=(chart.chunk_id,)),
    ]

    first = enhance_hits(hits, **kwargs)
    assert first.image_count == 2
    assert len(vision.calls) == 2
    # 图表用数值提取专用提示词，普通图片沿用调用方传入的通用描述提示词。
    assert vision.calls[0] == (image_asset, "描述图片")
    assert vision.calls[1] == (chart_asset, CHART_DESCRIPTION_PROMPT)
    described = first.hits[1].chunk
    assert described.metadata["image"]["description"] == "图中展示了系统流程。"

    second = enhance_hits(hits, **kwargs)
    assert second.cache_hits == 2
    assert len(vision.calls) == 2
    # 图表与图片的缓存键按提示词版本区分，避免两类描述互相污染。
    chart_key = cache.key_for(chart_asset, vision.model_name, "v1-chart")
    assert cache.get(chart_key) == "图中展示了系统流程。"
    assert cache.get(cache.key_for(chart_asset, vision.model_name, "v1")) is None
    image_key = cache.key_for(image_asset, vision.model_name, "v1")
    assert cache.get(image_key) == "图中展示了系统流程。"


def test_image_enhancement_details_list_each_candidate(tmp_path) -> None:
    _prepare_asset(tmp_path)
    _prepare_chart_asset(tmp_path)
    image = _image_chunk()
    chart = _chart_chunk()
    vision = FakeVision()
    cache = ImageDescriptionCache(tmp_path / "cache.json")
    kwargs = {
        "enable_table": False,
        "enable_image": True,
        "assets_root": tmp_path,
        "vision": vision,
        "cache": cache,
        "prompt": "描述图片",
        "prompt_version": "v1",
        "max_images": 4,
        "max_description_chars": 200,
    }
    hits = [ContextHit(chunk=image), ContextHit(chunk=chart)]

    first = enhance_hits(hits, **kwargs)
    assert [d["chunk_id"] for d in first.details] == [
        "doc_1__c0002",
        "doc_1__c0003",
    ]
    assert first.details[0]["content_type"] == "image"
    assert first.details[0]["source"] == "vision"
    assert first.details[0]["caption"] == "图1 系统流程"
    assert first.details[0]["path"] == "assets/images/page_2_image_1.jpg"
    assert first.details[1]["content_type"] == "chart"
    assert first.details[1]["source"] == "vision"

    second = enhance_hits(hits, **kwargs)
    assert [d["source"] for d in second.details] == ["cache", "cache"]


def test_image_limit_and_description_truncation(tmp_path) -> None:
    _prepare_asset(tmp_path)
    first = _image_chunk()
    second = first.model_copy(
        update={
            "chunk_id": "doc_1__c0003",
            "order_index": 3,
            "metadata": {
                "image": {
                    "path": "assets/images/page_2_image_1.jpg",
                    "caption": "",
                    "context": "",
                }
            },
        }
    )
    vision = FakeVision(description="很长的描述" * 100)

    outcome = enhance_hits(
        [ContextHit(chunk=first), ContextHit(chunk=second)],
        enable_table=False,
        enable_image=True,
        assets_root=tmp_path,
        vision=vision,
        cache=None,
        prompt="描述图片",
        prompt_version="v1",
        max_images=1,
        max_description_chars=20,
    )

    assert outcome.image_count == 1
    assert len(vision.calls) == 1
    assert len(outcome.hits[0].chunk.metadata["image"]["description"]) <= 20
    assert outcome.hits[1].chunk.content == second.content
    assert outcome.image_candidates == 2
