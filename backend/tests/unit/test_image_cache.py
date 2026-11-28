from __future__ import annotations

from pathlib import Path

from app.retrieval.image_cache import ImageDescriptionCache


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "assets" / "a.jpg"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"image")
    return path


def test_instances_merge_writes_instead_of_losing_entries(tmp_path: Path) -> None:
    image = _image(tmp_path)
    cache_path = tmp_path / "cache.json"
    first = ImageDescriptionCache(cache_path)
    second = ImageDescriptionCache(cache_path)
    key_a = first.key_for(image, "vision-v1", "prompt-a")
    key_b = first.key_for(image, "vision-v1", "prompt-b")
    # 先让两个实例各自缓存空快照，模拟重叠请求在写入前已加载过缓存。
    assert first.get(key_b) is None
    assert second.get(key_a) is None

    # 两个请求各自持有旧快照后交错写入，磁盘上的两条记录都必须保留。
    first.put(key_a, "描述 A")
    second.put(key_b, "描述 B")

    reloaded = ImageDescriptionCache(cache_path)
    assert reloaded.get(key_a) == "描述 A"
    assert reloaded.get(key_b) == "描述 B"


def test_cache_persists_description_and_invalidates_on_change(tmp_path) -> None:
    image = _image(tmp_path)
    cache = ImageDescriptionCache(tmp_path / "cache.json")
    key = cache.key_for(image, "vision-v1", "prompt-v1")

    assert cache.get(key) is None
    cache.put(key, "流程说明")

    reloaded = ImageDescriptionCache(tmp_path / "cache.json")
    assert reloaded.get(key) == "流程说明"

    # 文件内容变化后缓存键必须变化，避免继续使用旧描述。
    image.write_bytes(b"image-changed")
    assert cache.key_for(image, "vision-v1", "prompt-v1") != key
