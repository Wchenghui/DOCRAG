from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import DbDep
from app.core.errors import AppError
from app.db import repository
from app.domain.schemas import TaskInfo

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.get("/{task_id}", response_model=TaskInfo)
def get_task(task_id: str, db: DbDep) -> TaskInfo:
    task = repository.get_task(db, task_id)
    if task is None:
        raise AppError("任务不存在", code="task_not_found", status_code=404)
    info = repository.task_info(task)
    if info is None:
        raise AppError("任务不存在", code="task_not_found", status_code=404)
    return info
