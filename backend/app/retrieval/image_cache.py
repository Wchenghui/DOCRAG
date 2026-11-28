from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config import stable_hash
from app.core.logging import get_logger

logger = get_logger(__name__)

CACHE_VERSION = 1
MAX_ENTRIES = 2000

# 同一进程内多个缓存实例可能指向同一文件，必须共用一把锁并合并写入。
_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


class ImageDescriptionCache:
    """按图片内容与模型版本缓存视觉描述，重复问答和评测无需再次调用。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = _lock_for(path)
        self._entries: dict[str, dict[str, Any]] | None = None

    def key_for(self, image_path: Path, model: str, prompt_version: str) -> str:
        stat = image_path.stat()
        return stable_hash(
            {
                "path": str(image_path.resolve()),
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
                "model": model,
                "prompt_version": prompt_version,
            }
        )

    def get(self, key: str) -> str | None:
        with self._lock:
            entry = self._load().get(key)
        if not isinstance(entry, dict):
            return None
        description = entry.get("description")
        return str(description) if description else None

    def put(self, key: str, description: str) -> None:
        with self._lock:
            # 以磁盘最新内容为基线合并，避免另一实例已写入的条目被旧快照覆盖。
            entries = self._read_from_disk()
            entries[key] = {
                "description": description,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            # 缓存只用于加速，超出上限时丢弃最早写入的条目。
            while len(entries) > MAX_ENTRIES:
                entries.pop(next(iter(entries)))
            self._entries = entries
            self._save(entries)

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._entries is not None:
            return self._entries
        self._entries = self._read_from_disk()
        return self._entries

    def _read_from_disk(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (OSError, ValueError) as exc:
            logger.warning("failed to read image description cache %s: %s", self.path, exc)
            return {}
        if not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION:
            return {}
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return {}
        return {
            str(key): value for key, value in entries.items() if isinstance(value, dict)
        }

    def _save(self, entries: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": CACHE_VERSION, "entries": entries}
        # 唯一临时文件避免并发写同一路径时互相覆盖，os.replace 保证切换原子性。
        handle, tmp_name = tempfile.mkstemp(
            dir=self.path.parent, prefix=f"{self.path.name}.", suffix=".tmp"
        )
        os.close(handle)
        try:
            with open(tmp_name, "w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False)
            os.replace(tmp_name, self.path)
        except OSError as exc:
            logger.warning("failed to write image description cache %s: %s", self.path, exc)
        finally:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
