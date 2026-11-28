from fastapi import APIRouter

from app.api import chat, documents, evaluations, system, tasks

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(documents.router)
api_router.include_router(tasks.router)
api_router.include_router(chat.router)
api_router.include_router(evaluations.router)

__all__ = ["api_router"]
