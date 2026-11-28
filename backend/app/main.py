from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api import api_router
from app.core.config import APP_NAME, APP_VERSION, Settings, load_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.db import repository
from app.db.session import Database
from app.services import Services, build_services

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    services: Services | None = None,
) -> FastAPI:
    configure_logging()
    app_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app_settings.ensure_dirs()
        database: Database = app.state.db
        database.init()
        with database.session_factory() as session:
            interrupted = repository.interrupt_unfinished_tasks(session)
        if interrupted:
            logger.warning("marked %s unfinished task(s) as interrupted", interrupted)
        with database.session_factory() as session:
            interrupted_evaluations = repository.interrupt_unfinished_evaluations(
                session
            )
        if interrupted_evaluations:
            logger.warning(
                "marked %s unfinished evaluation(s) as interrupted",
                interrupted_evaluations,
            )
        logger.info(
            "%s %s started | config=%s | data=%s",
            APP_NAME,
            APP_VERSION,
            app_settings.config_path,
            app_settings.data_dir,
        )
        yield
        database.engine.dispose()

    app = FastAPI(
        title=f"{APP_NAME} API",
        version=APP_VERSION,
        lifespan=lifespan,
    )
    database = services.db if services is not None else Database(app_settings.database_url)
    app.state.settings = app_settings
    app.state.db = database
    app.state.services = services or build_services(app_settings, database)

    register_exception_handlers(app)
    app.include_router(api_router, prefix="/api")

    @app.middleware("http")
    async def request_logging(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s (%sms) request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    @app.get("/")
    def root() -> dict[str, str]:
        return {"name": APP_NAME, "version": APP_VERSION, "status": "running"}

    return app


app = create_app()
