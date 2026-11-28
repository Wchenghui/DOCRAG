# ONERAG

ONERAG 是一个面向中文 PDF 的可扩展 RAG 系统。Phase 1 完成基础闭环，Phase 2 补上可复现的评测基线，Phase 3 加入可开关的 BM25 混合检索，Phase 4 加入可开关的 small-to-big 上下文扩展，Phase 5 加入可开关的向量重排序，Phase 6 加入可开关的表格/图片/图表增强，并提供独立的评测 Judge 模型：

```text
上传 PDF → MinerU 解析（在线 API / 本地部署）→ 章节感知切片（表格/图片/图表独立成片）→
OpenAI 兼容 Embedding（默认 agicto）→ Faiss Dense 召回 ─┐
jieba 分词 → 每文档 BM25 索引 → BM25 召回 ─┴→ RRF 融合 → OpenAI 兼容 rerank →
small-to-big 父片段扩展 → 表格 Markdown 还原 / 图片视觉描述 / 图表数值提取（可选）→
OpenAI 兼容 Chat 回答 → 结构化页码/表格/图片/图表引用
                              ↓
固定数据集评测 → Chat 生成答案 + 独立 Judge 评审 → 指标 / 延迟 / 题型拆分 → 与上一版本自动对比
```

## 当前能力

- PDF 上传、本地保存、后台解析与索引进度跟踪；
- 每份文档可选择 MinerU 在线 API 或本地部署，统一输出 `ParsedDocument`；
- 保留页码、章节路径、图片/表格/图表资源；HTML/Markdown 表格展开 `rowspan`/`colspan` 并保留多级表头，表格、图片与图表独立成片（chunker v4）；
- 表格增强：查询期把命中表格还原为“标题 + 多级表头 Markdown + 脚注”送入上下文，引用返回 `header_labels/rows/markdown/caption/footnote` 与表格截图；关闭时回退普通文本；
- 图片增强：图片切片带图注与前后正文，开启后按需调用视觉模型生成描述并写入本地缓存；未配置模型或调用失败时保留图注与上下文；
- 图表增强：`chart` 保持独立内容类型，但共用图片增强开关、`metadata["image"]`、资源接口与缓存；视觉提示词侧重坐标轴、图例和各数据系列的具体数值，缓存提示词版本使用 `-chart` 后缀；
- 引用区只展示文档原始内容：图片/图表展示原图与图注，表格展示结构化表格与原文；视觉描述、缓存描述和图片上下文仅用于回答生成，不在引用区复述；
- 每份文档独立 Faiss 索引，保存 `position -> chunk_id` 映射和索引签名；
- 每份文档独立 BM25 索引（jieba search 模式分词、BM25L），索引缺失或过期时在查询中惰性重建；
- Dense + BM25 双路召回与 RRF 融合；关闭 `enable_bm25` 时走 Phase 1 的 Dense 路径；
- small-to-big 上下文扩展：子片段负责召回，查询期按顶层章节和字符预算聚合父片段送入上下文；关闭 `enable_small_to_big` 时只使用命中的子片段，且不改变检索指标；
- 向量重排序：抽取 Dense 或融合后的候选池（最终 Top-K×4，上限 100），通过 OpenAI 兼容 `/rerank` 端点重排后再取最终 Top-K；关闭 `enable_rerank` 时跳过重排，失败时自动回退原召回顺序；
- 最终 Top-K（1–50）由页面/请求控制，问答页可独立于重排开关调整；
- Dense / 混合 Top-K 检索、中文回答、基于检索元数据的引用（文件名、页码、章节、原文片段）；扩展引用展示父片段页码范围并保留命中子片段 ID；
- 非流式与 SSE 流式问答；回答附带 `config_hash`、模型/开关快照和耗时（含重排、表格/图片增强耗时与运行时计数）；
- 图片/图表增强日志逐条记录命中的 `chunk_id`、内容类型、资源路径、图注、上下文，以及描述来自 `cache`、`vision` 还是失败；
- 索引过期检测与重新索引；
- 评测数据集手工录入与 JSONL 导入，样本 `sample_id` 去重，数据集哈希稳定；
- 异步评测运行，记录逐样本检索结果、dense/BM25/融合/重排召回轨迹、small-to-big 扩展轨迹、表格/图片增强运行时、回答、引用、评审理由与分段耗时；
- Recall@K、MRR、Citation Precision、Answer Relevance、Faithfulness 与 P50/P95 延迟（含重排 P50/P95），并按 `question_type` 拆分指标；
- 单次评测明细、历史评测按需加载、逐样本明细默认折叠、与上一版本自动对比，以及按 ID/名称选择版本的指标与延迟对比；
- Streamlit 文档管理、问答和评测基线页面；侧栏展示 Embedding、Chat、Rerank、Vision 与 Judge 五类模型。

后续阶段将加入生产化与多格式扩展能力。

## 快速开始

### 1. 安装依赖

在项目根目录：

项目固定使用 `uv` 管理的 **Python 3.12 全局环境**，不使用虚拟环境：

```powershell
uv python install 3.12
uv pip install --python 3.12 --system --break-system-packages -r backend/requirements.txt -r frontend/requirements.txt
Copy-Item config/config.example.yaml config/config.yaml
Copy-Item .env.example .env
```

`--break-system-packages` 仅用于允许 uv 向其托管的独立 Python 3.12 安装依赖，不会修改系统 Python。

在 `.env` 中填写密钥（`.env` 已被 Git 忽略）：

```dotenv
AGI_API_KEY=sk-...
MINERU_ONLINE_API_KEY=...
```

模型名称、向量维度和解析器默认模式在 `config/config.yaml` 中配置；密钥只能通过环境变量或 `.env` 提供，页面请求不能覆盖模型与密钥。模型还可用环境变量覆盖：`ONERAG_EMBEDDING_MODEL`、`ONERAG_EMBEDDING_DIM`、`ONERAG_CHAT_MODEL`、`ONERAG_JUDGE_MODEL`、`ONERAG_RERANK_MODEL`、`ONERAG_VISION_MODEL`。切换模型供应商（如 agicto、OpenAI、Gemini 的 OpenAI 兼容端点）只需修改 `config/config.yaml` 的 `providers` 注册表与 `models.*.provider` 引用。

### 2. 配置 MinerU

在线 API 需要配置 `MINERU_ONLINE_API_KEY`；本地部署需要安装 MinerU 4.x，并确保 `mineru-kit` 命令可用。

- 在线 API：使用官方 mineru.net 的 Key，单文件上限 200MB / 200 页；
- 本地部署：安装 MinerU 4.x 后，将 `MINERU_LOCAL_COMMAND` 配置为 `mineru-kit parse {input} --output {output} --format zip`；
- 页面左侧栏可按文档选择解析方式；默认模式取自 `config.yaml` 的 `parser.mode`。

### 3. 启动服务

FastAPI（项目根目录）：

```powershell
$py = uv python find 3.12
$env:PYTHONPATH = "backend"
& $py -m uvicorn app.main:app --reload --port 8000
```

Streamlit（另开终端）：

```powershell
$py = uv python find 3.12
& $py -m streamlit run frontend/app.py --server.port 8501
```

打开 `http://localhost:8501`。若后端不在默认地址，启动前端前设置：

```powershell
$env:ONERAG_API_URL = "http://127.0.0.1:8000/api"
```

### 4. 使用流程

1. 在“文档管理”页选择解析方式并上传 PDF；
2. 等待解析、切片、Embedding 与索引完成（页面会轮询任务进度）；
3. 在“文档问答”页选择检索范围（留空表示全部可用文档），输入问题；
4. 查看回答、引用页码/章节/原文片段，以及耗时和配置快照；
5. 在“评测基线”页录入或导入数据集，提交评测并查看逐样本明细与版本对比；
6. Embedding 或切片参数变化后，文档会显示“索引过期”，需重新索引。

## 评测基线

评测用于在固定数据集上比较检索配置、回答质量和延迟。数据集使用 JSONL，每行一个样本，存放于 `data/evaluations/datasets/<name>.jsonl`：

```json
{"sample_id": "sample_001", "document_id": "doc_xxx", "question": "示例问题是什么？", "answer": "示例答案", "evidence": [{"page_start": 6, "page_end": 6, "text": "示例证据"}], "question_type": "detail"}
```

### 操作步骤

1. 解析文档并完成切片、Embedding 和索引。
2. 按统一格式录入或导入评测集，确保 `sample_id` 唯一，证据页码与原文对应。
3. 选择基线配置和候选配置，按需开启 BM25、small-to-big、重排、表格/图片增强。
4. 在“评测基线”页面提交运行，或调用 `POST /api/evaluations/run`：

```json
{"dataset_name": "your-dataset", "retrieval_k": 8, "options": {"enable_bm25": true, "enable_small_to_big": true, "enable_rerank": true}}
```

5. 对比 Recall@K、MRR、Citation Precision、Answer Relevance、Faithfulness 和 P50/P95 延迟，并逐样本检查检索轨迹、回答、引用与评审理由。
6. 切换模型、索引或切片参数后，使用相同数据集重新评测，不直接比较不同口径的结果。

### 结果判读

- Recall@K 和 MRR 用于判断目标证据是否进入召回结果及其排名。
- Citation Precision 用于判断回答引用是否准确；Answer Relevance 和 Faithfulness 由独立 Judge 评审。
- 延迟需要结合检索、重排、增强、生成和评审分段查看，避免只比较总耗时。
- 每次运行都会保存配置快照和逐样本结果，版本对比应确保索引口径与功能开关一致。

### 最终结论

- BM25 混合检索相比纯 Dense 能补齐关键词召回，提升整体召回效果。
- 重排进一步提升召回与 MRR，但会增加延迟，部分表格切片的排序可能下降。
- small-to-big 不改变召回结果，主要影响引用和生成；跨章节问题可能受益，但也可能带入相邻无关内容。
- 表格/图片增强发生在重排之后，不改变检索指标，主要改善上下文表达与引用展示。
- 生成模型和 Judge 都存在波动，小幅指标变化应结合逐样本结果判断，不能单独归因于某一项功能。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查（含数据库） |
| GET | `/api/config` | 非敏感配置、能力探测与索引签名 |
| GET | `/api/documents` | 文档列表与最新任务 |
| POST | `/api/documents` | 上传 PDF，`parser_mode=local\|online` |
| GET | `/api/documents/{document_id}` | 文档详情 |
| GET | `/api/documents/{document_id}/assets/{asset_path}` | 表格/图片截图等解析产物，拒绝目录穿越 |
| POST | `/api/documents/{document_id}/reindex` | 重建索引，可 `reparse=true` |
| GET | `/api/tasks/{task_id}` | 任务状态、阶段与进度 |
| POST | `/api/chat` | 问答，`enable_streaming=true` 时返回 SSE |
| GET | `/api/evaluations/datasets` | 评测数据集列表 |
| POST | `/api/evaluations/datasets` | 人工录入或追加样本 |
| POST | `/api/evaluations/datasets/import` | 导入 JSONL（multipart：`file`、`name`、`append`） |
| GET | `/api/evaluations/datasets/{name}` | 数据集详情与样本 |
| POST | `/api/evaluations/run` | 提交后台评测，返回 202 |
| GET | `/api/evaluations` | 评测运行列表 |
| GET | `/api/evaluations/{evaluation_id}` | 单次评测明细与逐样本结果 |
| GET | `/api/evaluations/compare?base=...&candidate=...` | 按 ID 或版本名对比指标与延迟 |

流式响应事件：`meta`（配置快照、检索/重排/增强耗时）、`token`（增量文本）、`done`（回答、引用、耗时）、`error`。

## 测试

```powershell
$py = uv python find 3.12
$env:PYTHONPATH = "backend;frontend"
& $py -m pytest backend/tests frontend/tests -q
```

后端测试通过依赖注入使用假解析器、Embedding、Chat、Judge 与重排服务，不访问外部 API；前端使用 Streamlit `AppTest` 验证侧栏模型信息等页面行为。当前完整套件为 204 项测试。

## 数据目录

```text
data/
├── uploads/{document_id}/original.pdf
├── parsed/{document_id}/parsed.json + 图片/表格资源 + document.md
├── indexes/{document_id}/index.faiss + bm25.pkl + manifest.json + bm25_manifest.json
├── cache/image_descriptions.json  # 图片/图表视觉描述缓存
├── evaluations/datasets/*.jsonl   # 评测数据集
├── mineru_work/            # MinerU 临时目录；在线完成后清理，本地保留以便排错
└── onerag.db               # SQLite（WAL，含评测运行与逐样本结果）
```

`data/`、`.env` 与 `config/config.yaml` 均不提交到 Git。

## 已知限制

- MinerU 在线 API 官方限制为单文件 200MB / 200 页；超限文件需拆分后上传；
- 本地 MinerU 不随本项目安装，需单独部署 MinerU 4.x 并配置 `mineru-kit` 命令；
- 章节路径优先按“第X节 / 一、 / (一) / 1、”等标题编号推断层级，无法识别时回退 MinerU 的标题级别或 Markdown 标题；无编号且未被识别为标题的小标题不会进入章节路径；
- 示例配置使用 `text-embedding-v4`（维度 1024）；更换 embedding 模型（名称/维度/供应商）后需重新索引；
- 当前不支持删除文档、OCR 语言切换、多用户与权限控制；
- 只有 MinerU 输出 HTML 或 Markdown 结构的表格才能还原多级表头与 `rowspan`/`colspan`；纯文本表格仍按字符切分，表格增强只对前者生效；
- 表格/图片/图表资源依赖解析产物中真实存在的文件；资源缺失时引用仍展示 Markdown、图注或原文，但不会显示图片；资源接口拒绝 `parsed/<document_id>` 之外的路径；
- 图片/图表增强调用云端多模态模型并按次计费：单次问答最多描述 4 个候选、描述截断 600 字符；未配置 `AGI_API_KEY` 或调用失败时自动回退图注与上下文，原因写入 `retrieval_runtime.image_enhancement.errors`；描述缓存位于 `data/cache/image_descriptions.json`，按资源路径、mtime/大小、模型与提示词版本失效，图表使用 `-chart` 提示词版本后缀；
- BM25 不可用时后端自动回退 Dense，并在快照 `retrieval_runtime.bm25_error` 中记录原因；
- BM25 使用 jieba search 模式分词，未加载自定义词典，领域术语可能被切分；RRF 固定 `rrf_k=60`，候选数为 Top-K×4（上限 100），未做分数归一化；
- 重排依赖 OpenAI 兼容 `/rerank` 端点（默认模型 `qwen3-rerank`）；调用失败或未配置时回退原召回顺序，原因写入 `retrieval_runtime.rerank.error`；候选数为最终 Top-K×4（上限 100），单条候选文本截断 2000 字符；
- 重排返回的 `relevance_score` 与 RRF 分数不同量纲，只用于重排后的排序，不能与召回分数直接比较；重排会增加检索延迟，部分表格题的正确切片可能被后移；
- 模型费用与额度由当前 OpenAI 兼容供应商决定；切换模型或重跑评测前需确认目标供应商的可用额度；
- 已索引文档的 BM25 缺失或过期时会在首次查询中惰性重建，导入时构建失败不会中断 Dense 索引，但会推迟到查询时补建；
- 索引变更后不会自动重建，需要用户在文档页触发重新索引。
- small-to-big 的父片段在查询期从所选文档的全部切片重新构建，文档很大时会增加检索耗时；分组只按顶层章节与固定 1500 字符预算，不识别语义边界，解析顺序中交错的表格/附录可能被并入同一父片段；
- 扩展引用的页码使用父片段范围，粒度比子片段粗；命中子片段 ID 保存在 `chunk_ids` 中，便于后续在页面展开子片段页码；
- 评测的检索/引用指标按“页码区间相交”判定，粒度到页而非切片；`evidence` 列表按联合必需证据处理，同一事实的替代页不重复标注，当前数据模型不支持“替代来源/证据组”；表格证据保留页码定位，`text` 为便于阅读的转述，不是逐字引文；LLM 评审为单次打分存在波动，跨版本比较时应结合逐样本理由；
- 纯 Dense 检索可能漏掉短事实答案；无效引用编号会触发展示全部来源的保守回退。
