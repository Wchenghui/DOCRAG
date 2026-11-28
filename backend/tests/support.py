from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from app.core.config import Settings
from app.core.errors import AppError
from app.db.session import Database
from app.domain.schemas import ParsedBlock, ParsedDocument
from app.indexing.bm25_store import BM25IndexStore
from app.indexing.faiss_store import FaissIndexStore
from app.retrieval.image_cache import ImageDescriptionCache
from app.services import Services


class FakeParser:
    def __init__(
        self,
        *,
        document_id: str,
        file_name: str,
        mode: str,
        fail: bool = False,
        structured_table: bool = True,
        with_image: bool = False,
    ):
        self.mode = mode
        self.document_id = document_id
        self.file_name = file_name
        self.fail = fail
        self.structured_table = structured_table
        self.with_image = with_image

    async def parse(self, file_path: Path) -> ParsedDocument:
        if self.fail:
            raise AppError("模拟解析失败", code="fake_parse_failed", status_code=400)
        blocks = [
            ParsedBlock(
                page_no=1,
                block_type="title",
                text="第一章 公司简介",
                section_path=["第一章 公司简介"],
                order=0,
            ),
            ParsedBlock(
                page_no=2,
                block_type="text",
                text="中芯国际2024年实现营业收入578亿元，同比增长27.7%。",
                section_path=["第一章 公司简介"],
                order=1,
            ),
            ParsedBlock(
                page_no=3,
                block_type="table",
                text=(
                    "表1 主要财务数据\n"
                    + (
                        "<table><tr><td>项目</td><td>金额</td></tr>"
                        "<tr><td>营业收入</td><td>578亿元</td></tr></table>"
                        if self.structured_table
                        else "项目 | 金额\n营业收入 | 578亿元"
                    )
                ),
                section_path=["第一章 公司简介"],
                order=2,
            ),
        ]
        if self.with_image:
            blocks.append(
                ParsedBlock(
                    page_no=3,
                    block_type="image",
                    text="图1 收入构成示意图",
                    asset_path="assets/images/page_2_image_1.jpg",
                    section_path=["第一章 公司简介"],
                    order=3,
                )
            )
        return ParsedDocument(
            document_id=self.document_id,
            file_name=self.file_name,
            page_count=3,
            parser_mode=self.mode,
            parsed_at=datetime.now(timezone.utc),
            blocks=blocks,
        )

    async def health_check(self) -> bool:
        return True


class FakeParserFactory:
    def __init__(
        self,
        *,
        fail: bool = False,
        structured_table: bool = True,
        with_image: bool = False,
    ) -> None:
        self.fail = fail
        self.structured_table = structured_table
        self.with_image = with_image

    def get(self, mode: str, *, document_id: str, file_name: str) -> FakeParser:
        return FakeParser(
            document_id=document_id,
            file_name=file_name,
            mode=mode,
            fail=self.fail,
            structured_table=self.structured_table,
            with_image=self.with_image,
        )


class FakeEmbedding:
    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension
        self.model_name = "fake-embedding"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for char in text:
            vector[ord(char) % self.dimension] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector


class FakeChat:
    model_name = "fake-chat"

    def __init__(
        self,
        answer: str = "中芯国际2024年营业收入为578亿元。[1]",
        judge_response: str | None = None,
    ) -> None:
        self.answer = answer
        self.judge_response = judge_response

    def stream(self, messages: list[dict[str, str]]) -> list[str]:
        return [self.answer[: len(self.answer) // 2], self.answer[len(self.answer) // 2 :]]

    def complete(self, messages: list[dict[str, str]]) -> str:
        # 兼容将同一个 FakeChat 同时传入 chat/judge 的测试，按提示词区分调用。
        if self.judge_response is not None and any(
            "只输出 JSON" in message.get("content", "") for message in messages
        ):
            return self.judge_response
        return self.answer


class FakeVision:
    model_name = "fake-vision"

    def __init__(
        self,
        *,
        fail: bool = False,
        description: str = "图中展示了文档的关键流程与数据。",
    ) -> None:
        self.fail = fail
        self.description = description
        self.calls: list[tuple[Path, str]] = []

    def describe_image(self, image_path: Path, *, prompt: str) -> str:
        self.calls.append((image_path, prompt))
        if self.fail:
            raise AppError("模拟视觉失败", code="fake_vision_failed", status_code=502)
        return self.description


class FakeReranker:
    model_name = "fake-reranker"

    def __init__(
        self,
        *,
        fail: bool = False,
        order: list[int] | None = None,
    ) -> None:
        self.fail = fail
        self.order = order
        self.calls: list[dict] = []

    def rerank(
        self, query: str, documents: Sequence[str], *, top_n: int | None = None
    ) -> list[tuple[int, float]]:
        self.calls.append(
            {"query": query, "documents": list(documents), "top_n": top_n}
        )
        if self.fail:
            raise AppError("模拟重排失败", code="fake_rerank_failed", status_code=502)
        if self.order is not None:
            ranked = [
                (index, 1.0 / (rank + 1))
                for rank, index in enumerate(self.order)
                if 0 <= index < len(documents)
            ]
        else:
            ranked = [
                (
                    index,
                    float(sum(1 for char in set(query) if char in document)),
                )
                for index, document in enumerate(documents)
            ]
            ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_n] if top_n else ranked


def build_test_services(
    settings: Settings,
    *,
    fail_parser: bool = False,
    chat: FakeChat | None = None,
    judge: FakeChat | None = None,
    reranker: FakeReranker | None = None,
    vision: FakeVision | None = None,
    structured_table: bool = True,
    with_image: bool = False,
) -> Services:
    embedder = FakeEmbedding()
    settings.app.models.embedding.name = embedder.model_name
    settings.app.models.embedding.dimension = embedder.dimension
    settings.app.models.chat.name = (chat or FakeChat()).model_name
    judge = judge or chat or FakeChat()
    settings.app.models.judge.name = judge.model_name
    reranker = reranker or FakeReranker()
    settings.app.models.reranker.name = reranker.model_name
    vision = vision or FakeVision()
    settings.app.models.vision.name = vision.model_name
    database = Database(settings.database_url)
    return Services(
        settings=settings,
        db=database,
        parser_factory=FakeParserFactory(
            fail=fail_parser,
            structured_table=structured_table,
            with_image=with_image,
        ),
        embedder=embedder,
        chat=chat or FakeChat(),
        judge=judge,
        index_store=FaissIndexStore(settings.indexes_dir),
        bm25_store=BM25IndexStore(settings.indexes_dir),
        reranker=reranker,
        vision=vision,
        image_cache=ImageDescriptionCache(
            settings.data_dir / "cache" / "image_descriptions.json"
        ),
    )
