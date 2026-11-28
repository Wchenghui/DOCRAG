from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ParseArtifacts:
    root: Path
    content_list: Path | None
    structured_content: Path | None
    middle_json: Path | None
    markdown: Path | None


def find_artifacts(root: Path) -> ParseArtifacts:
    content_list = _find_by_names(
        root,
        suffix_candidates=("_content_list.json", "content_list.json"),
    )
    # MinerU 4.x 的 structured_content.json 是 {pages: [...]} 新结构，
    # 与旧版 content_list 分开识别，避免用旧字段读取时误判为空。
    structured_content = _find_by_names(
        root,
        suffix_candidates=("structured_content.json",),
    )
    middle_json = _find_by_names(
        root,
        suffix_candidates=("_middle.json", "middle.json", "middle_json.json"),
    )
    markdown = _find_markdown(root, content_list or structured_content)
    logger.info(
        "mineru artifacts root=%s content_list=%s structured=%s middle=%s markdown=%s",
        root,
        content_list.name if content_list else None,
        structured_content.name if structured_content else None,
        middle_json.name if middle_json else None,
        markdown.name if markdown else None,
    )
    return ParseArtifacts(
        root=root,
        content_list=content_list,
        structured_content=structured_content,
        middle_json=middle_json,
        markdown=markdown,
    )


def extract_output_archives(root: Path) -> Path:
    """把 mineru-kit --format zip 的产物解压到独立目录。

    不覆盖原 zip，便于排错；多次运行前清空 extract 目录，避免旧产物混入。
    """
    archives = sorted(path for path in root.rglob("*.zip") if path.is_file())
    if not archives:
        return root
    target = root / "extract"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        logger.info("extracting mineru archive=%s target=%s", archive, target)
        safe_extract_zip(archive, target)
    return target


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            destination = (target_dir / info.filename).resolve()
            if not destination.is_relative_to(root):
                logger.warning("skipping unsafe zip entry: %s", info.filename)
                continue
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)


def _find_by_names(root: Path, *, suffix_candidates: tuple[str, ...]) -> Path | None:
    candidates = [
        path
        for path in root.rglob("*.json")
        if any(path.name.endswith(suffix) for suffix in suffix_candidates)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda path: (len(path.parts), path.name))
    return candidates[0]


def _find_markdown(root: Path, anchor: Path | None) -> Path | None:
    candidates = [path for path in root.rglob("*.md") if path.is_file()]
    if not candidates:
        return None
    preferred_parent = anchor.parent if anchor is not None else None

    def score(path: Path) -> tuple[int, int]:
        same_parent = 0 if preferred_parent and path.parent == preferred_parent else 1
        auto_dir = 0 if "auto" in path.parts else 1
        return (same_parent + auto_dir, len(path.parts))

    candidates.sort(key=score)
    return candidates[0]
