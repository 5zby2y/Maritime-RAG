# Maritime-RAG 后端

HTTP 服务由 [main.py](app/main.py) 装配，部署入口为 `backend.app.main:app`。命令行从 [cli.py](app/cli.py) 进入。下表按要修改的业务列出起点。

| 目标 | 首先看这里 |
| --- | --- |
| HTTP 路径、参数、错误响应 | [api/routes.py](app/api/routes.py) · [schemas.py](app/api/schemas.py) · [middleware.py](app/api/middleware.py) |
| 会话、异步问答、取消与重试 | [services/chat_service.py](app/services/chat_service.py) · [jobs.py](app/services/jobs.py) |
| 规划、工具执行和回答合成 | [agent/loop.py](app/agent/loop.py) · [executor.py](app/agent/executor.py) · [synthesis.py](app/agent/synthesis.py) |
| 检索、排名和证据引用 | [rag/retriever.py](app/rag/retriever.py) · [fusion.py](app/rag/fusion.py) · [citation.py](app/rag/citation.py) |
| PDF、切块、向量生成和发布 | [ingestion/pipeline.py](app/ingestion/pipeline.py) |
| 大模型、向量模型、分词和缓存 | [models/](app/models/) |
| PostgreSQL 文档目录、索引和 SQLite 会话 | [database/](app/database/) |
| 工具注册、AIS、联网和 MCP 连接 | [tools/registry.py](app/tools/registry.py) · [ais_mcp.py](app/tools/ais_mcp.py) · [web.py](app/tools/web.py) · [mcp_client.py](app/tools/mcp_client.py) |
| 项目配置、回答选项、文件路径与错误类型 | [core/config.py](app/core/config.py) · [storage.py](app/core/storage.py) · [exceptions.py](app/core/exceptions.py) |

## 三条主要流程

**问答**　路由把请求交给 `ChatService`。`ChatWorker` 按会话和请求编号去重并调度，`ChatJob` 保存状态。[运行时](app/agent/runtime.py) 加载历史、装配工具并保存答案。[上下文](app/agent/context.py) 管理压缩与轮次，[消息](app/agent/messages.py) 负责模型协议，[观察记录](app/agent/observations.py) 整理证据和附件。一次会话只允许一个活动任务，每个进程最多两个。取消后，已经启动的同步调用可能需要等待线程退出。

**检索**　`SearchEngine.search` 校验检索计划，在同一只读事务中读取文档范围、检索结果和相邻切块。文档版本与查询词在 [query_rewrite.py](app/rag/query_rewrite.py) 中处理。术语表在 [lexicon.py](app/rag/lexicon.py)，向量和关键词 SQL 在 [channels.py](app/rag/channels.py)，跨文档比较在 [comparison.py](app/rag/comparison.py)。

**入库**　[解析 PDF](app/ingestion/parser/engine.py) → [结构化切块](app/ingestion/chunker/engine.py) → [生成向量](app/ingestion/embedder.py) → [校验并导入](app/ingestion/indexer.py)。执行 `ingest --publish` 时，只导入本次生成的批次。[索引仓库](app/database/index.py) 完成写入和核对后才切换当前批次。

## 旧脚本迁移

下表的模块名均相对于 `backend.app`。常用的 `ingestion.parser.parse_pdf`、`ingestion.chunker.chunk_document`、`rag.retriever.SearchEngine` 保持不变。直接运行解析或切块时使用 `python -m backend.app.cli parse` 和 `python -m backend.app.cli chunk`。

| 原位置 | 新位置 |
| --- | --- |
| `api.chat_router`、`api.knowledge_router`、`api.exception_handlers` | 两组路由在 `api.routes`，错误处理在 `api.middleware` |
| `infra.db`、`infra.conversation_repo`、`infra.document_repo`、`infra.index_repo` | `database.postgres`、`database.conversations`、`database.documents`、`database.index` |
| `infra.llm_client`、`infra.model_provider` | `models.llm` |
| `infra.embedding_client`、`infra.embeddings.*` | `models.encoder` 管查询编码，`models.embeddings` 管推理，`models.config` 管配置和分词，`models.batch` 管批次与缓存 |
| `infra.model_cache`、`infra.token_counter`、`infra.embedding_store` | 模型路径与分词在 `models.config`，批次读取在 `models.batch` |
| `infra.storage`、`core.options` | `core.storage`、`core.config` |
| `infra.ais_db`、`infra.mcp_client`、`infra.deepseek_web` | `tools.ais_db`、`tools.mcp_client`、`tools.web` |
| `infra.ais.*`、`tools.native_tools`、`tools.deepseek_mcp`、`tools.mcp_server` | `tools.ais_data`、`tools.registry`、`tools.web`、`main` |
| `rag.search_plan`、`rag.search_results`、`rag.snapshot` | 检索计划和结果在 `rag.retriever`，快照读取在 `rag.channels` |
| `rag.encoding`、`rag.scope`、`rag.neighbors` | `models.encoder`、`rag.query_rewrite`、`rag.fusion` |
| `ingestion.cleaner`、`ingestion.sources`、`ingestion.validation` | 文本清理在 `ingestion.text`，来源和校验在 `ingestion.indexer` |
| `ingestion.parsing.*`、`ingestion.chunking.*` | `ingestion.parser.*`、`ingestion.chunker.*` |
| `ingestion.assets`、`ingestion.models` | `ingestion.parser.images`、`tables`、`rows` 和 `types` |
| `agent.memory`、`agent.routing` | 压缩归 `agent.context`，路由判断分别归 `loop`、`executor`、`synthesis` |
| `services.chat_job`、`services.job_manager`、`services.knowledge_service` | `services.jobs` 管任务，`database.documents` 管目录同步 |

## 本地检查

在项目根目录用 Python 3.12 执行以下命令。

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check backend tests main.py
python -m backend.app.cli --help
```

`python -m backend.app.cli serve` 启动服务。实际问答需要模型配置。实际检索需要 PostgreSQL、pgvector 和已发布的向量批次。本地 BGE-M3 推理还需要模型文件、PyTorch、Transformers 和 FlagEmbedding。

`database --check` 检查结构，`database --init` 初始化空库。`catalog-sync` 默认预览，加 `--execute` 才写入。
