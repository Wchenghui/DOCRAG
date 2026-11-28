from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

APP_NAME = "ONERAG"
APP_VERSION = "0.2.0"
ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "config.yaml"
EXAMPLE_CONFIG_PATH = ROOT_DIR / "config" / "config.example.yaml"
# MinerU 4.x 的 -p/-o 含义已变化（-p 是页码范围），本地默认改用 mineru-kit
# 的 zip 产物，确保能拿到 structured_content.json、Markdown 和图片。
DEFAULT_MINERU_LOCAL_COMMAND = (
    "mineru-kit parse {input} --output {output} --format zip"
)
# 分词规则与 BM25 变体写入索引清单和配置快照，变更后旧索引需重建。
BM25_TOKENIZER_VERSION = "jieba-search-v1"
BM25_ALGORITHM = "BM25L"
# 表格切片的嵌入文本会拼接文档标题与章节路径；版本号参与索引签名，变更后旧索引需重建。
EMBEDDING_TEXT_VERSION = "table-context-v1"

FEATURE_DEFAULTS: dict[str, bool] = {
    "enable_bm25": False,
    "enable_small_to_big": False,
    "enable_rerank": False,
    "enable_table_enhancement": False,
    "enable_image_enhancement": False,
    # 占位开关：尚未排期实现，不在 answer.py 的 SUPPORTED_FEATURES 中，请求时强制为 False。
    "enable_query_classification": False,
    "enable_streaming": True,
}


class ParserConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "mineru"
    mode: Literal["local", "online"] = "local"
    fallback_enabled: bool = False


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_url: str
    # 密钥不写入配置文件，只声明从哪个环境变量读取。
    api_key_env: str


class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "agicto"
    name: str = "text-embedding-v4"
    dimension: int = Field(default=1024, gt=0)


class ChatConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "agicto"
    name: str = "qwen3.8-flash"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class JudgeConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "agicto"
    # 评测判分独立配置，避免更换 Judge 时影响普通问答与评测回答生成。
    name: str = "cs-deepseek-v4-pro-0813"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class RerankerConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "agicto"
    # 页面开关决定单次请求是否启用。
    name: str = "qwen3-rerank"


class VisionConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: str = "agicto"
    # 仅在图片增强开启时按需请求。
    name: str = "qwen3-vl-plus"


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chat: ChatConfig = Field(default_factory=ChatConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    parser: ParserConfig = Field(default_factory=ParserConfig)
    providers: dict[str, ProviderConfig] = Field(
        default_factory=lambda: {
            "agicto": ProviderConfig(
                base_url="https://api.agicto.cn/v1",
                api_key_env="AGI_API_KEY",
            )
        }
    )
    models: ModelsConfig = Field(default_factory=ModelsConfig)


@dataclass(frozen=True)
class ChunkerSettings:
    target_chars: int = 600
    overlap_chars: int = 80
    min_chars: int = 120
    # v4：保留表格层级表头/图片邻接上下文元数据，旧索引需重建。
    version: str = "v4"


@dataclass(frozen=True)
class RetrievalSettings:
    dense_top_k: int = 8
    max_context_chars: int = 12000
    max_question_chars: int = 2000


@dataclass(frozen=True)
class BM25Settings:
    tokenizer: str = BM25_TOKENIZER_VERSION
    algorithm: str = BM25_ALGORITHM
    # 融合前两路各召回 Top-K 的倍数，避免只看最终 K 条而漏掉互补候选。
    candidate_multiplier: int = 4
    rrf_k: int = 60
    max_candidate_k: int = 100


@dataclass(frozen=True)
class SmallToBigSettings:
    # 父片段按章节前缀聚合的字符预算；父片段仅在查询时从子片段派生。
    parent_target_chars: int = 1500
    section_depth: int = 1


@dataclass(frozen=True)
class RerankSettings:
    # 重排候选池 = 最终 Top-K × candidate_multiplier，并受上限约束。
    candidate_multiplier: int = 4
    max_candidate_k: int = 100
    # 单条候选送入重排前的截断长度，避免超长切片放大请求体与延迟。
    max_doc_chars: int = 2000


@dataclass(frozen=True)
class EnhancementSettings:
    # 单次问答最多描述几张图片，避免一次请求触发过多视觉调用。
    max_images_per_request: int = 4
    image_description_chars: int = 600
    # 提示词版本参与视觉描述缓存键，调整提示词后旧描述自动失效。
    image_prompt_version: str = "v1"


@dataclass(frozen=True)
class Settings:
    root_dir: Path
    config_path: Path
    data_dir: Path
    database_url: str
    app: AppConfig
    chunker: ChunkerSettings = field(default_factory=ChunkerSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    bm25: BM25Settings = field(default_factory=BM25Settings)
    small_to_big: SmallToBigSettings = field(default_factory=SmallToBigSettings)
    rerank: RerankSettings = field(default_factory=RerankSettings)
    enhancement: EnhancementSettings = field(default_factory=EnhancementSettings)
    mineru_online_api_key: str = field(default="", repr=False)
    mineru_online_base_url: str = "https://mineru.net/api/v4"
    mineru_local_command: str = DEFAULT_MINERU_LOCAL_COMMAND
    mineru_local_timeout_seconds: int = 1800
    mineru_online_timeout_seconds: int = 1800
    mineru_online_poll_seconds: int = 5
    mineru_max_file_mb: int = 200
    mineru_max_pages: int = 200
    mineru_is_ocr: bool = False

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def indexes_dir(self) -> Path:
        return self.data_dir / "indexes"

    @property
    def evaluations_dir(self) -> Path:
        return self.data_dir / "evaluations"

    @property
    def mineru_work_dir(self) -> Path:
        return self.data_dir / "mineru_work"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.parsed_dir,
            self.indexes_dir,
            self.evaluations_dir,
            self.mineru_work_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def api_key_for(self, provider: str) -> str:
        config = self.app.providers.get(provider)
        if config is None:
            return ""
        return os.getenv(config.api_key_env, "")

    def local_mineru_available(self) -> bool:
        command = self.mineru_local_command.strip()
        if not command:
            return False
        try:
            executable = shlex.split(command, posix=False)[0]
        except ValueError:
            return False
        # shlex 非 POSIX 模式会保留 Windows 路径外层的引号，探测前先去掉。
        if (
            len(executable) >= 2
            and executable[0] == executable[-1]
            and executable[0] in {"'", '"'}
        ):
            executable = executable[1:-1]
        candidate = Path(executable)
        if candidate.is_file():
            return True
        return shutil.which(executable) is not None

    def index_signature(self) -> str:
        embedding = self.app.models.embedding
        return stable_hash(
            {
                "embedding": {
                    "provider": embedding.provider,
                    "name": embedding.name,
                    "dimension": embedding.dimension,
                },
                "chunker": asdict(self.chunker),
                "embedding_text_version": EMBEDDING_TEXT_VERSION,
            }
        )

    def query_config_hash(
        self,
        features: Mapping[str, bool] | None = None,
        *,
        retrieval_top_k: int | None = None,
    ) -> str:
        embedding = self.app.models.embedding
        chat = self.app.models.chat
        reranker = self.app.models.reranker
        vision = self.app.models.vision
        return stable_hash(
            {
                "embedding": {
                    "provider": embedding.provider,
                    "name": embedding.name,
                    "dimension": embedding.dimension,
                },
                "chat": {
                    "provider": chat.provider,
                    "name": chat.name,
                    "temperature": chat.temperature,
                },
                "reranker": {
                    "provider": reranker.provider,
                    "name": reranker.name,
                },
                "vision": {
                    "provider": vision.provider,
                    "name": vision.name,
                },
                "retrieval": asdict(self.retrieval),
                "retrieval_top_k": (
                    retrieval_top_k or self.retrieval.dense_top_k
                ),
                "bm25": asdict(self.bm25),
                "small_to_big": asdict(self.small_to_big),
                "rerank": asdict(self.rerank),
                "enhancement": asdict(self.enhancement),
                "features": normalize_features(features),
            }
        )

    def config_snapshot(
        self,
        features: Mapping[str, bool] | None = None,
        *,
        retrieval_top_k: int | None = None,
    ) -> dict[str, Any]:
        embedding = self.app.models.embedding
        chat = self.app.models.chat
        reranker = self.app.models.reranker
        vision = self.app.models.vision
        return {
            "parser": self.app.parser.model_dump(),
            "models": self.app.models.model_dump(),
            "retrieval": asdict(self.retrieval),
            "retrieval_top_k": (
                retrieval_top_k or self.retrieval.dense_top_k
            ),
            "chunker": asdict(self.chunker),
            "bm25": asdict(self.bm25),
            "small_to_big": asdict(self.small_to_big),
            "rerank": asdict(self.rerank),
            "enhancement": asdict(self.enhancement),
            "features": normalize_features(features),
            "index_signature": self.index_signature(),
            "embedding_text_version": EMBEDDING_TEXT_VERSION,
            "embedding": {
                "model": embedding.name,
                "provider": embedding.provider,
                "dimension": embedding.dimension,
            },
            "chat_model": {"provider": chat.provider, "name": chat.name},
            "judge_model": {
                "provider": self.app.models.judge.provider,
                "name": self.app.models.judge.name,
                "temperature": self.app.models.judge.temperature,
            },
            "reranker_model": {
                "provider": reranker.provider,
                "name": reranker.name,
            },
            "vision_model": {
                "provider": vision.provider,
                "name": vision.name,
            },
        }

    def public_config(self) -> dict[str, Any]:
        return {
            "app": {"name": APP_NAME, "version": APP_VERSION},
            "parser": {
                "provider": self.app.parser.provider,
                "mode": self.app.parser.mode,
                "fallback_enabled": self.app.parser.fallback_enabled,
                "online_configured": bool(self.mineru_online_api_key),
                "local_available": self.local_mineru_available(),
            },
            "models": {
                "embedding": self.app.models.embedding.model_dump(),
                "chat": self.app.models.chat.model_dump(),
                "judge": self.app.models.judge.model_dump(),
                "reranker": self.app.models.reranker.model_dump(),
                "vision": self.app.models.vision.model_dump(),
            },
            "chunker": asdict(self.chunker),
            "retrieval": asdict(self.retrieval),
            "bm25": asdict(self.bm25),
            "small_to_big": asdict(self.small_to_big),
            "rerank": asdict(self.rerank),
            "enhancement": asdict(self.enhancement),
            "features": normalize_features(None),
            "index": {
                "embedding_model": self.app.models.embedding.name,
                "dimension": self.app.models.embedding.dimension,
                "chunker_version": self.chunker.version,
                "signature": self.index_signature(),
            },
            "capabilities": {
                "models_configured": all(
                    bool(self.api_key_for(config.provider))
                    for config in (
                        self.app.models.embedding,
                        self.app.models.chat,
                        self.app.models.reranker,
                        self.app.models.vision,
                    )
                ),
                "mineru_online_configured": bool(self.mineru_online_api_key),
                "mineru_local_available": self.local_mineru_available(),
            },
        }


def stable_hash(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalize_features(features: Mapping[str, Any] | None) -> dict[str, bool]:
    normalized = dict(FEATURE_DEFAULTS)
    if features:
        for key in normalized:
            if key in features:
                normalized[key] = bool(features[key])
    return normalized


def _load_dotenv() -> None:
    load_dotenv(ROOT_DIR / ".env", override=False)


def _resolve_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_path = os.getenv("ONERAG_CONFIG")
    if env_path:
        return Path(env_path).expanduser().resolve()
    if DEFAULT_CONFIG_PATH.exists():
        return DEFAULT_CONFIG_PATH
    return EXAMPLE_CONFIG_PATH


def _env_bool(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数") from exc


def load_settings(config_path: Path | None = None) -> Settings:
    _load_dotenv()
    resolved_config = _resolve_config_path(config_path)
    raw: dict[str, Any] = {}
    if resolved_config.exists():
        try:
            with resolved_config.open("r", encoding="utf-8") as file:
                raw = yaml.safe_load(file) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"配置文件解析失败：{resolved_config}：{exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"配置文件根节点必须是映射：{resolved_config}")
    else:
        raise ValueError(f"配置文件不存在：{resolved_config}")

    try:
        app_config = AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"配置校验失败：{resolved_config}：{exc}") from exc

    for model_config in (
        app_config.models.embedding,
        app_config.models.chat,
        app_config.models.judge,
        app_config.models.reranker,
        app_config.models.vision,
    ):
        if model_config.provider not in app_config.providers:
            raise ValueError(f"models 引用的提供方未注册：{model_config.provider}")

    parser_mode = os.getenv("MINERU_MODE")
    if parser_mode:
        if parser_mode not in {"local", "online"}:
            raise ValueError("MINERU_MODE 只能是 local 或 online")
        app_config.parser.mode = parser_mode

    fallback = _env_bool("MINERU_FALLBACK_ENABLED")
    if fallback is not None:
        app_config.parser.fallback_enabled = fallback

    if os.getenv("ONERAG_EMBEDDING_MODEL"):
        app_config.models.embedding.name = os.environ["ONERAG_EMBEDDING_MODEL"].strip()
    dimension = _env_int("ONERAG_EMBEDDING_DIM")
    if dimension is not None:
        if dimension <= 0:
            raise ValueError("ONERAG_EMBEDDING_DIM 必须大于 0")
        app_config.models.embedding.dimension = dimension
    if os.getenv("ONERAG_CHAT_MODEL"):
        app_config.models.chat.name = os.environ["ONERAG_CHAT_MODEL"].strip()
    if os.getenv("ONERAG_JUDGE_MODEL"):
        app_config.models.judge.name = os.environ["ONERAG_JUDGE_MODEL"].strip()
    if os.getenv("ONERAG_RERANK_MODEL"):
        app_config.models.reranker.name = os.environ["ONERAG_RERANK_MODEL"].strip()
    if os.getenv("ONERAG_VISION_MODEL"):
        app_config.models.vision.name = os.environ["ONERAG_VISION_MODEL"].strip()

    data_dir_raw = os.getenv("ONERAG_DATA_DIR")
    data_dir = (
        Path(data_dir_raw).expanduser().resolve()
        if data_dir_raw
        else (ROOT_DIR / "data").resolve()
    )

    database_url = os.getenv("ONERAG_DATABASE_URL") or (
        f"sqlite:///{(data_dir / 'onerag.db').as_posix()}"
    )

    online_key = os.getenv("MINERU_ONLINE_API_KEY") or os.getenv("MINERU_API_KEY") or ""
    online_base = (
        os.getenv("MINERU_ONLINE_BASE_URL") or "https://mineru.net/api/v4"
    ).rstrip("/")

    local_timeout = _env_int("MINERU_LOCAL_TIMEOUT_SECONDS")
    timeout = _env_int("MINERU_ONLINE_TIMEOUT_SECONDS")
    poll_seconds = _env_int("MINERU_ONLINE_POLL_SECONDS")
    max_file_mb = _env_int("MINERU_MAX_FILE_MB")
    max_pages = _env_int("MINERU_MAX_PAGES")
    is_ocr = _env_bool("MINERU_IS_OCR")

    return Settings(
        root_dir=ROOT_DIR,
        config_path=resolved_config,
        data_dir=data_dir,
        database_url=database_url,
        app=app_config,
        mineru_online_api_key=online_key,
        mineru_online_base_url=online_base,
        mineru_local_command=os.getenv(
            "MINERU_LOCAL_COMMAND", DEFAULT_MINERU_LOCAL_COMMAND
        ),
        mineru_local_timeout_seconds=(
            local_timeout if local_timeout is not None else 1800
        ),
        mineru_online_timeout_seconds=timeout if timeout is not None else 1800,
        mineru_online_poll_seconds=poll_seconds if poll_seconds is not None else 5,
        mineru_max_file_mb=max_file_mb if max_file_mb is not None else 200,
        mineru_max_pages=max_pages if max_pages is not None else 200,
        mineru_is_ocr=is_ocr if is_ocr is not None else False,
    )


def get_settings() -> Settings:
    return load_settings()
