from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ParserMode = Literal["local", "online"]


class DocumentStatus(str, Enum):
    uploaded = "uploaded"
    parsing = "parsing"
    chunking = "chunking"
    indexing = "indexing"
    ready = "ready"
    failed = "failed"


class IndexStatus(str, Enum):
    not_indexed = "not_indexed"
    building = "building"
    indexed = "indexed"
    failed = "failed"
    stale = "stale"


class TaskStatus(str, Enum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class EvaluationStatus(str, Enum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"


class TaskType(str, Enum):
    parse = "parse"
    reindex = "reindex"


class FeatureOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enable_bm25: bool = False
    enable_small_to_big: bool = False
    enable_rerank: bool = False
    enable_table_enhancement: bool = False
    enable_image_enhancement: bool = False
    enable_query_classification: bool = False
    enable_streaming: bool = True
    # 最终送入上下文/引用的 Top-K；重排与融合的候选池在此基础上扩展。
    retrieval_top_k: int = Field(default=8, ge=1, le=50)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] = Field(default_factory=list)
    options: FeatureOptions = Field(default_factory=FeatureOptions)


class ReindexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reparse: bool = False
    parser_mode: Literal["local", "online"] | None = None


class ParsedBlock(BaseModel):
    page_no: int = Field(ge=1)
    block_type: str
    text: str
    bbox: list[float] | None = None
    asset_path: str | None = None
    section_path: list[str] = Field(default_factory=list)
    order: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    document_id: str
    file_name: str
    page_count: int = Field(ge=0)
    parser_mode: Literal["local", "online"]
    parser_name: str = "mineru"
    parsed_at: datetime
    blocks: list[ParsedBlock] = Field(default_factory=list)
    markdown_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    content: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    section_path: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    content_type: str = "text"
    order_index: int = 0
    # 表格结构/图片路径等展示元数据；不参与向量与 BM25 打分。
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    retrieval: str = "dense"
    # 混合检索时保留各路原始分数与排名，评测和页面据此解释融合结果。
    retrieval_scores: dict[str, float] = Field(default_factory=dict)
    retrieval_ranks: dict[str, int] = Field(default_factory=dict)


class Citation(BaseModel):
    citation_id: str
    document_id: str
    file_name: str
    page_start: int
    page_end: int
    section: str
    chunk_ids: list[str]
    quote: str
    # small-to-big 开启时引用展示父片段页码，chunk_ids 保留命中的子片段。
    expanded: bool = False
    content_type: str = "text"
    # 仅在对应增强开关开启时返回；关闭时前端回退到 quote 纯文本。
    table: dict[str, Any] | None = None
    image: dict[str, Any] | None = None


class EvaluationEvidence(BaseModel):
    """评测样本中的证据页码区间；用于计算检索与引用指标。"""

    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str = ""

    @model_validator(mode="after")
    def _check_page_range(self) -> "EvaluationEvidence":
        if self.page_end < self.page_start:
            raise ValueError("page_end 不能小于 page_start")
        return self


class EvaluationSample(BaseModel):
    """一条评测样本，格式与 SPEC 中的 JSONL 约定一致。"""

    sample_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)
    answer: str = ""
    evidence: list[EvaluationEvidence] = Field(default_factory=list)
    question_type: str = "detail"


class EvaluationDatasetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    samples: list[EvaluationSample] = Field(min_length=1)
    append: bool = True


class EvaluationDatasetInfo(BaseModel):
    name: str
    sample_count: int
    dataset_hash: str
    updated_at: datetime


class EvaluationDatasetDetail(BaseModel):
    name: str
    dataset_hash: str
    samples: list[EvaluationSample]


class EvaluationRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=128)
    options: FeatureOptions = Field(default_factory=FeatureOptions)
    retrieval_k: int = Field(default=8, ge=1, le=50)


class EvaluationRunInfo(BaseModel):
    evaluation_id: str
    name: str
    dataset_name: str
    dataset_hash: str
    status: str
    progress: int
    sample_count: int
    completed_samples: int
    retrieval_k: int
    config_hash: str
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    code_version: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class EvaluationResultInfo(BaseModel):
    sample_id: str
    document_id: str
    question: str
    question_type: str
    status: str
    answer_markdown: str = ""
    citations: list[Citation] = Field(default_factory=list)
    hits: list[dict[str, Any]] = Field(default_factory=list)
    retrieval_trace: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    judge_reason: str | None = None
    judge_error: str | None = None
    error_message: str | None = None
    timings_ms: dict[str, int] = Field(default_factory=dict)


class EvaluationDetail(EvaluationRunInfo):
    results: list[EvaluationResultInfo] = Field(default_factory=list)


class EvaluationCompareResponse(BaseModel):
    comparable: bool
    base: EvaluationRunInfo
    candidate: EvaluationRunInfo
    metrics: dict[str, Any] = Field(default_factory=dict)
    latency_ms: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    answer_markdown: str
    citations: list[Citation] = Field(default_factory=list)
    config_hash: str
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    features: dict[str, bool] = Field(default_factory=dict)
    timings_ms: dict[str, int] = Field(default_factory=dict)


class TaskInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    task_id: str
    document_id: str
    task_type: str
    status: str
    stage: str
    progress: int
    message: str | None = None
    error_message: str | None = None
    parser_mode: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class DocumentInfo(BaseModel):
    document_id: str
    file_name: str
    file_size: int
    parser_mode: str
    status: str
    page_count: int
    chunk_count: int
    index_status: str
    index_signature: str | None = None
    embedding_model: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    latest_task: TaskInfo | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
