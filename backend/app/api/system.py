from __future__ import annotations

from fastapi import APIRouter, Request

from app.core.config import APP_VERSION, Settings
from app.domain.schemas import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    database = request.app.state.db
    try:
        database.ping()
        database_status = "ok"
    except Exception:
        database_status = "error"
    return HealthResponse(
        status="ok" if database_status == "ok" else "degraded",
        version=APP_VERSION,
        database=database_status,
    )


@router.get("/config")
def config(request: Request) -> dict:
    settings: Settings = request.app.state.settings
    return settings.public_config()
