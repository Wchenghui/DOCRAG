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

数据集使用 JSONL，每行一个样本，存于 `data/evaluations/datasets/<name>.jsonl`：

```json
{"sample_id": "q_001", "document_id": "doc_xxx", "question": "全年销售收入是多少？", "answer": "578 亿元", "evidence": [{"page_start": 6, "page_end": 6, "text": "全年销售收入为人民币 578 亿元"}], "question_type": "detail"}
```

页面支持手动录入或导入 UTF-8 JSONL（上限 5 MB）；同一数据集内 `sample_id` 重复会被拒绝。评测在后台执行，运行记录和逐样本结果写入 SQLite，包含 `config_hash`、模型名称、解析器/切片参数、功能开关和文档索引快照。

评测答案由 `models.chat` 生成，Answer Relevance / Faithfulness 由独立的 `models.judge` 评审；默认 Judge 为 `cs-deepseek-v4-pro-0813`，温度 `0.0`。Judge 配置参与评测 `config_hash`，但不进入普通问答哈希；更换 Judge 不需要重建索引，也不会改变普通问答模型。

`baseline-v1`（2026-10-21，6 条样本，Top-K=8，全部扩展关闭，`qwen-plus` + `text-embedding-v4`）：

| 指标 | 值 |
|---|---|
| Recall@K | 0.667 |
| MRR | 0.431 |
| Citation Precision | 0.479 |
| Answer Relevance | 0.750 |
| Faithfulness | 0.833 |
| 总延迟 P50 / P95 | 4653 / 11590 ms |

基线中 q_003、q_004 的证据页未进入 Top-8，说明纯 Dense 仍有短事实漏召回；q_006 因模型输出不存在的引用编号触发“展示全部来源”回退，引用精度偏低。详细定义和逐样本结果可在评测页面查看。

### `eval-30` 数据集

`eval-30` 是覆盖两份已解析 PDF 的 30 条评测集，存于 `data/evaluations/datasets/eval-30.jsonl`，当前数据集哈希为 `c7c5693e89ec67265dcc1bd6529340b0fac7597c5c1c65eaec30e41265c050d2`。

构建原则：

- 两份文档合并为一个数据集，而不是各建一份；每条样本用 `document_id` 限定检索范围，版本对比只需维护一套基线；
- 样本量按文档规模分配（222 页 vs 9 页），同时为小文档保留足够的题型覆盖；
- 覆盖四类 `question_type`：`detail` 单点事实、`broad` 章节级归纳、`table` 表格查值、`cross_section` 跨页/跨章节对比或计算。

| 文档 | 页数 | 样本 | detail | broad | table | cross_section |
|---|---|---|---|---|---|---|
| 中芯国际 2024 年年度报告 | 222 | 24 | 10 | 4 | 6 | 4 |
| 浦发西安分行个金客户经理考核办法 | 9 | 6 | 3 | 1 | 1 | 1 |
| 合计 | 231 | 30 | 13 | 5 | 7 | 5 |

标注流程：

1. 以 `data/parsed/<document_id>/parsed.json` 为准，先按 `section_path`、`block_type`、`page_no`（已对齐 PDF 页码）整理章节大纲；
2. 按题型选取候选章节：事实题命中正文块，表格题命中 `table` 块，跨章节题组合多个章节或多个页码；
3. 抽取目标页的正文与表格，逐项核对数字、单位、口径后再写问题和参考答案；
4. 证据按实际出处标注 `page_start` / `page_end` 和原文片段；跨页题拆成多条 `evidence`，不使用一个覆盖多页的宽区间；
5. 原始 `data/mineru_work/` 与 PDF 仅在表格结构或 OCR 存疑时复核，不作为主要标注来源。

校验方式：用 `load_dataset` / `dataset_hash` 加载，确认样本数为 30、`sample_id` 与问题均唯一、证据页码落在文档 `page_count` 内且对应页存在；同时确认两份文档均为 `ready` 且已用 `text-embedding-v4` 建索引。本次校验无结构错误。

运行方式：在前端“评测基线”页选择 `eval-30`（Top-K 默认 8，可勾选 BM25、small-to-big 与向量重排），或调用 `POST /api/evaluations/run`：

```json
{"dataset_name": "eval-30", "retrieval_k": 8, "options": {"enable_bm25": true, "enable_small_to_big": true, "enable_rerank": true}}
```

首轮评测（2026-10-24，`qwen-flash` + `text-embedding-v4`，30/30 成功）：

| 指标 | Dense 基线 `eval_ad14848e351d44cd` | BM25 混合 `eval_1177a2b82e8343be` | 变化 |
|---|---|---|---|
| Recall@K | 0.622 | 0.717 | +0.094 |
| MRR | 0.521 | 0.647 | +0.126 |
| Citation Precision | 0.532 | 0.628 | +0.096 |
| Answer Relevance | 0.693 | 0.863 | +0.170 |
| Faithfulness | 0.732 | 0.860 | +0.128 |
| 总延迟 P50 / P95 | 2952 / 5351 ms | 2695 / 5509 ms | -257 / +158 ms |

BM25 运行的配置快照记录 `retrieval_runtime = {"bm25_used": true, "channels": {"dense": 32, "bm25": 32, "fused": 8}}`，逐样本结果保存三路召回轨迹；检索 P50 为 186.5 ms。检索与引用指标提升来自关键词召回补齐，Answer Relevance / Faithfulness 同时受生成模型波动影响，解读时应以 Recall@K、MRR、Citation Precision 为主并回看逐样本理由。

Phase 4 对比（BM25 基线 `eval_1177a2b82e8343be` → + small-to-big `eval_3e13c752eda14df0`，配置哈希 `38b28418…`，30/30 成功）：

| 指标 | BM25 基线 | + small-to-big | 变化 |
|---|---|---|---|
| Recall@K | 0.717 | 0.717 | 0 |
| MRR | 0.647 | 0.647 | 0 |
| Citation Precision | 0.628 | 0.639 | +0.011 |
| Answer Relevance | 0.863 | 0.863 | 0 |
| Faithfulness | 0.860 | 0.837 | -0.023 |
| 总延迟 P50 / P95 | 2695 / 5509 ms | 3222 / 5980 ms | +527 / +471 ms |

small-to-big 不改变召回结果，因此 Recall@K / MRR 按设计保持不变；变化集中在引用与生成。按题型拆分（Citation Precision / Answer Relevance / Faithfulness）：

| 类型 | 样本 | BM25 基线 | + small-to-big |
|---|---|---|---|
| broad 宏观归纳 | 5 | 0.400 / 0.960 / 0.920 | 0.533 / 0.980 / 0.970 |
| detail 单点事实 | 13 | 0.654 / 0.946 / 0.923 | 0.577 / 0.946 / 0.908 |
| table 表格查值 | 7 | 0.607 / 0.657 / 0.786 | 0.643 / 0.714 / 0.714 |
| cross_section 跨章节 | 5 | 0.817 / 0.840 / 0.740 | 0.900 / 0.740 / 0.690 |

宏观与跨章节题的引用精度提升最明显；细节题下降，主要因为父片段会把同章节的相邻无关段落带入上下文，模型选择了范围更宽或相邻但不精确的引用页。逐样本 `retrieval_trace.small_to_big` 记录每个父片段的页码、章节、字符数、命中子片段及排名，评测页的“上下文扩展（父片段）”表可直接回看。

Phase 5 对比（BM25 基线 `eval_79f048dddd074150` → + rerank `eval_b9cc0e7ac3f44dba`，`qwen-max` + `text-embedding-v4` + `qwen3-rerank`，Top-K=8，候选池 32，30/30 成功）：

| 指标 | BM25 基线 | + rerank | 变化 |
|---|---|---|---|
| Recall@K | 0.742 | 0.831 | +0.089 |
| MRR | 0.701 | 0.733 | +0.032 |
| Citation Precision | 0.717 | 0.756 | +0.039 |
| Answer Relevance | 0.880 | 0.940 | +0.060 |
| Faithfulness | 0.950 | 0.937 | -0.013 |
| 总延迟 P50 / P95 | 5475 / 14549 ms | 5969 / 11651 ms | +495 / -2898 ms |
| 检索 P50 / P95 | 211 / 516 ms | 464 / 671 ms | +253 / +155 ms |
| 重排 P50 / P95 | — | 264 / 315 ms | — |

重排运行快照记录 `retrieval_runtime.rerank = {"used": true, "candidates": 32, "returned": 8, "latency_ms": 259}`，逐样本 `retrieval_trace.rerank` 保存候选、重排前后排名与分数。候选池与基线相同（融合后 32 条），重排本身约 260 ms，基本解释了检索 P50 的增量。

按题型拆分（Recall@K / MRR / Citation Precision）：

| 类型 | 样本 | BM25 基线 | + rerank |
|---|---|---|---|
| broad 宏观归纳 | 5 | 0.600 / 0.600 / 0.433 | 0.733 / 0.800 / 0.533 |
| detail 单点事实 | 13 | 0.615 / 0.503 / 0.564 | 0.769 / 0.718 / 0.615 |
| table 表格查值 | 7 | 1.000 / 1.000 / 1.000 | 1.000 / 0.595 / 1.000 |
| cross_section 跨章节 | 5 | 0.850 / 0.900 / 1.000 | 0.850 / 0.900 / 1.000 |

提升集中在 broad 与 detail；表格题 Recall 已饱和，但 MRR 下降，说明 `qwen3-rerank` 会把正确表格切片在 Top-8 内后移。Faithfulness 的小幅下降与生成模型波动有关，引用与召回指标提升更稳定。

索引口径说明：Phase 5 前表格切片的 Embedding 文本已改为携带文档与章节上下文，索引签名从 `6c1ae422…` 变为 `4d64daa3…`，因此本表两臂都在当前索引上重跑，不能与 Phase 3/4 的旧索引结果直接横比。首次用 `qwen-flash` 运行重排评测时 DashScope 免费额度耗尽（`eval_26a8c0a8cc694f12`，30 条中 10 条失败），仅留档；两臂最终均改用 `qwen-max`，Phase 5 内部两臂可比，但与 Phase 3/4 的 `qwen-flash` 表格不可横比。

当前 30 条样本全部为有答案的正面问题，未覆盖无答案/错误前提和多文档选择；证据覆盖中芯国际年报 21/222 页（最大引用第 111 页），第十节财务报告（第 113 页起）尚未覆盖，后续扩充样本时应优先补齐。

#### Phase 6 对比：表格/图片增强

两张运行都在 chunker v4 索引上执行（`index_signature=ece8a3c4…`，`qwen-max` + `text-embedding-v4` + `qwen3-rerank`，Top-K=8，BM25 + rerank 开启、small-to-big 关闭），仅候选组额外开启表格与图片增强，30/30 成功：

| 指标 | v4 控制组 `eval_78896dc4` | + 表格/图片增强 `eval_d685f4cc` | 变化 |
|---|---|---|---|
| Recall@K | 0.789 | 0.789 | 0.000 |
| MRR | 0.711 | 0.711 | 0.000 |
| Citation Precision | 0.739 | 0.739 | 0.000 |
| Answer Relevance | 0.925 | 0.940 | +0.015 |
| Faithfulness | 0.943 | 0.953 | +0.010 |
| 总延迟 P50 / P95 | 6794 / 10399 ms | 5781 / 10081 ms | -1013 / -318 ms |
| 检索 P50 / P95 | 476 / 668 ms | 456 / 674 ms | -20 / +6 ms |

按题型拆分（Recall@K / MRR / Citation Precision / Answer Relevance / Faithfulness）：

| 类型 | 样本 | v4 控制组 | + 表格/图片增强 |
|---|---|---|---|
| broad 宏观归纳 | 5 | 0.733 / 0.800 / 0.533 / 0.740 / 0.800 | 同左 |
| detail 单点事实 | 13 | 0.692 / 0.641 / 0.615 / 1.000 / 1.000 | 同左 |
| table 表格查值 | 7 | 1.000 / 0.643 / 1.000 / 1.000 / 1.000 | 同左 |
| cross_section 跨章节 | 5 | 0.800 / 0.900 / 0.900 / 0.810 / 0.860 | 0.800 / 0.900 / 0.900 / 0.900 / 0.920 |

召回/重排指标逐位相同，因为增强发生在重排与截断之后，只替换上下文正文；控制组 20 条表格引用均为纯文本，候选组返回 19 条结构化表格引用（含表头、行、Markdown、标题与脚注）。表格题两臂均已满分，提升集中在 cross_section；样本量仅 30 条，生成与评审波动不可忽略，不宜把小幅提升全部归因于增强。总延迟下降主要来自生成/评审波动，检索 P50 基本持平。

`eval-30` 没有图片说明或图表数值题：运行快照记录 `table_enhancement={"used": true, "tables": 6}`，首个样本 `image_enhancement={"used": false, "candidates": 0}`。图片增强目前由单元/集成测试和真实视觉模型调用验证（对年报插图返回 686 字描述），量化评测待补充图片/图表题。图表使用独立 `chart` 类型和数值提取提示词，但复用图片增强开关与缓存；运行时 `image_enhancement.details` 会逐条列出实际找到的图片/图表切片及描述来源。

与 Phase 5 不可横比：chunker v4 让表格/图片独立成片并改变嵌入文本，索引签名从 `4d64daa3…` 变为 `ece8a3c4…`；相对 Phase 5，控制组 Recall 0.831→0.789、表格 MRR 1.000→0.643，属于切片口径变化，而非增强导致。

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
- 重排返回的 `relevance_score` 与 RRF 分数不同量纲，只用于重排后的排序，不能与召回分数直接比较；eval-30 中重排使检索 P50 增加约 250 ms（其中重排约 260 ms），表格题的正确切片可能被后移（MRR 1.000→0.595）；
- 模型费用与额度由当前 OpenAI 兼容供应商决定；Phase 5 历史评测曾受 DashScope 免费额度影响，切换模型或重跑评测前需确认目标供应商的可用额度；
- 已索引文档的 BM25 缺失或过期时会在首次查询中惰性重建，导入时构建失败不会中断 Dense 索引，但会推迟到查询时补建；
- 索引变更后不会自动重建，需要用户在文档页触发重新索引。
- small-to-big 的父片段在查询期从所选文档的全部切片重新构建，文档很大时会增加检索耗时（eval-30 检索 P50 +60 ms）；分组只按顶层章节与固定 1500 字符预算，不识别语义边界，解析顺序中交错的表格/附录可能被并入同一父片段；
- 扩展引用的页码使用父片段范围，粒度比子片段粗；命中子片段 ID 保存在 `chunk_ids` 中，便于后续在页面展开子片段页码；
- 评测的检索/引用指标按“页码区间相交”判定，粒度到页而非切片；`evidence` 列表按联合必需证据处理，同一事实的替代页不重复标注，当前数据模型不支持“替代来源/证据组”；表格证据保留页码定位，`text` 为便于阅读的转述，不是逐字引文；LLM 评审为单次打分存在波动，跨版本比较时应结合逐样本理由；
- 纯 Dense 检索在 baseline-v1 中出现短事实漏召回（q_003、q_004），无效引用编号会触发展示全部来源的保守回退（q_006）。
