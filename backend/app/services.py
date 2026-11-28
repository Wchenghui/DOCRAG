from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.db.session import Database
from app.domain.interfaces import ChatProvider, EmbeddingProvider, Reranker, VisionProvider
from app.indexing.bm25_store import BM25IndexStore
from app.indexing.faiss_store import FaissIndexStore
from app.ingestion.parser_factory import ParserFactory
from app.models.openai_chat import OpenAIChat
from app.models.openai_embedding import OpenAIEmbedding
from app.models.openai_vision import OpenAIVision
from app.models.rerank import build_reranker
from app.retrieval.image_cache import ImageDescriptionCache


@dataclass
class Services:
    settings: Settings
    db: Database
    parser_factory: ParserFactory
    embedder: EmbeddingProvider
    chat: ChatProvider
    judge: ChatProvider
    index_store: FaissIndexStore
    bm25_store: BM25IndexStore
    reranker: Reranker
    vision: VisionProvider | None = None
    # 进程内共享缓存实例，避免并发请求各自持有旧快照互相覆盖。
    image_cache: ImageDescriptionCache | None = None


def build_services(settings: Settings, db: Database) -> Services:
    return Services(
        settings=settings,
        db=db,
        parser_factory=ParserFactory(settings),
        embedder=OpenAIEmbedding(settings),
        chat=OpenAIChat(settings),
        judge=OpenAIChat(settings, settings.app.models.judge),
        index_store=FaissIndexStore(settings.indexes_dir),
        bm25_store=BM25IndexStore(settings.indexes_dir),
        reranker=build_reranker(settings),
        # 未配置密钥时不暴露视觉能力，图片增强会自动回退到说明文字。
        vision=(
            OpenAIVision(settings)
            if settings.api_key_for(settings.app.models.vision.provider)
            else None
        ),
        image_cache=ImageDescriptionCache(
            settings.data_dir / "cache" / "image_descriptions.json"
        ),
    )
