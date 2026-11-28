from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import Settings, stable_hash
from app.core.logging import get_logger
from app.domain.schemas import EvaluationSample

logger = get_logger(__name__)

# 允许中文名，但拒绝路径分隔符、空白和隐藏文件前缀，避免目录穿越。
DATASET_NAME_PATTERN = re.compile(r"^[\w.-]{1,64}$", re.UNICODE)


@dataclass(frozen=True)
class DatasetSummary:
    name: str
    sample_count: int
    dataset_hash: str
    updated_at: datetime


def dataset_path(settings: Settings, name: str) -> Path:
    if not DATASET_NAME_PATTERN.fullmatch(name) or name.startswith("."):
        raise ValueError("数据集名称只能包含中文、字母、数字、下划线、点和短横线")
    return settings.evaluations_dir / "datasets" / f"{name}.jsonl"


def dataset_hash(samples: list[EvaluationSample]) -> str:
    # 按 sample_id 排序，保证样本录入顺序不同也不会产生不同版本哈希。
    canonical = sorted(
        (sample.model_dump(mode="json") for sample in samples),
        key=lambda item: item["sample_id"],
    )
    return stable_hash(canonical)


def parse_dataset_text(text: str) -> list[EvaluationSample]:
    """解析 JSONL 文本；错误信息带行号，空行会被忽略。"""
    samples: list[EvaluationSample] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            sample = EvaluationSample.model_validate(json.loads(raw))
        except Exception as exc:  # noqa: BLE001 - 统一转成带行号的用户错误
            raise ValueError(f"数据集第 {line_no} 行格式错误：{exc}") from exc
        if sample.sample_id in seen:
            raise ValueError(f"数据集第 {line_no} 行 sample_id 重复：{sample.sample_id}")
        seen.add(sample.sample_id)
        samples.append(sample)
    if not samples:
        raise ValueError("数据集至少需要一条样本")
    return samples


def load_dataset(settings: Settings, name: str) -> list[EvaluationSample]:
    path = dataset_path(settings, name)
    if not path.is_file():
        raise ValueError(f"数据集不存在：{name}")
    return parse_dataset_text(path.read_text(encoding="utf-8"))


def save_dataset(
    settings: Settings,
    name: str,
    samples: list[EvaluationSample],
    *,
    append: bool = True,
) -> DatasetSummary:
    if not samples:
        raise ValueError("数据集至少需要一条样本")
    incoming_ids = [sample.sample_id for sample in samples]
    duplicates = {sample_id for sample_id in incoming_ids if incoming_ids.count(sample_id) > 1}
    if duplicates:
        raise ValueError(f"样本 sample_id 重复：{', '.join(sorted(duplicates))}")

    path = dataset_path(settings, name)
    merged = list(samples)
    if append and path.is_file():
        existing = load_dataset(settings, name)
        existing_ids = {sample.sample_id for sample in existing}
        conflicts = sorted(existing_ids & set(incoming_ids))
        if conflicts:
            raise ValueError(f"样本 sample_id 重复：{', '.join(conflicts)} 已存在")
        merged = existing + list(samples)

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(
        json.dumps(sample.model_dump(mode="json"), ensure_ascii=False)
        for sample in merged
    )
    temp_path = path.with_suffix(".jsonl.tmp")
    temp_path.write_text(payload + ("\n" if payload else ""), encoding="utf-8")
    temp_path.replace(path)

    updated_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return DatasetSummary(
        name=name,
        sample_count=len(merged),
        dataset_hash=dataset_hash(merged),
        updated_at=updated_at,
    )


def list_datasets(settings: Settings) -> list[DatasetSummary]:
    directory = settings.evaluations_dir / "datasets"
    if not directory.is_dir():
        return []
    summaries: list[DatasetSummary] = []
    for path in sorted(directory.glob("*.jsonl")):
        try:
            samples = load_dataset(settings, path.stem)
        except ValueError as exc:
            logger.warning("skip invalid evaluation dataset %s: %s", path.name, exc)
            continue
        summaries.append(
            DatasetSummary(
                name=path.stem,
                sample_count=len(samples),
                dataset_hash=dataset_hash(samples),
                updated_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
            )
        )
    return summaries
