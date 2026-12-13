# Maritime-RAG 后端导航

HTTP 服务从 [app/main.py](app/main.py) 启动，命令行入口在 [app/cli.py](app/cli.py)。下面的路径按实际调用顺序排列。

## 一次问答

1. [chat_router.py](app/api/chat_router.py) 接收请求。[AnswerOptions](app/core/options.py) 统一校验模型、思考模式、联网开关和技能列表。
2. [ChatService](app/services/chat_service.py) 检查会话。[ChatWorker](app/services/job_manager.py) 按会话和请求编号去重、分配线程。[ChatJob](app/services/chat_job.py) 维护单个任务的状态、事件和取消操作。
3. [AgentHarness](app/agent/runtime.py) 加载历史，装配模型和工具。[AgentLoop](app/agent/loop.py) 决定何时继续规划、执行工具或结束。
4. [答案合成](app/agent/synthesis.py) 根据证据选择回答方式。[引用校验](app/rag/citation.py) 检查来源。[会话仓库](app/infra/conversation_repo.py) 将结果写入 SQLite，返回稳定的 `turn_id`。

| 需要修改的行为 | 代码位置 |
| --- | --- |
| 工具协议、模型消息格式 | [agent/messages.py](app/agent/messages.py) |
| 历史、轮次、压缩策略 | [agent/context.py](app/agent/context.py)、[agent/memory.py](app/agent/memory.py) |
| 工具注册、并发、顺序和超时 | [tools/registry.py](app/tools/registry.py)、[agent/executor.py](app/agent/executor.py) |
| 工具结果预览、证据编号和附件 | [agent/observations.py](app/agent/observations.py) |
| 模型设置、请求与重试 | [infra/model_provider.py](app/infra/model_provider.py)、[infra/llm_client.py](app/infra/llm_client.py) |
| 船舶数据集、查询条件和导出 | [infra/ais/](app/infra/ais/)、[infra/ais_db.py](app/infra/ais_db.py) |

任务状态保存在进程内。同一会话一次只运行一个任务，整个进程最多同时运行两个。取消时，已启动的同步调用可能需要等待线程退出。已保存的答案会保留。

## 一次检索

[SearchEngine.search](app/rag/retriever.py) 负责调度。一次查询的文档范围、检索通道和相邻切块都使用同一个只读事务。

| 需要修改的行为 | 代码位置 |
| --- | --- |
| 参数检查、候选数量和通道选择 | [search_plan.py](app/rag/search_plan.py) |
| 当前批次、目录读取和版本选择 | [snapshot.py](app/rag/snapshot.py)、[scope.py](app/rag/scope.py) |
| 海事词表、法规编号和中英文分词 | [lexicon.py](app/rag/lexicon.py)、[query_rewrite.py](app/rag/query_rewrite.py) |
| 向量编码复用、PostgreSQL 查询 | [encoding.py](app/rag/encoding.py)、[channels.py](app/rag/channels.py) |
| 排名融合、上下文扩展和结果字段 | [fusion.py](app/rag/fusion.py)、[neighbors.py](app/rag/neighbors.py)、[search_results.py](app/rag/search_results.py) |
| 跨文档比较和可选的模型重排 | [comparison.py](app/rag/comparison.py) |

目录同步可以在同一向量批次内更新别名和版本状态。自动匹配文档时读取当前事务中的目录，显式指定文档或文件时跳过目录查询。

## 一次入库

[pipeline.py](app/ingestion/pipeline.py) 串联四个阶段。每个入口都能用命令行单独运行。

| 阶段 | 入口 | 实现 |
| --- | --- | --- |
| PDF 解析 | [parser.py](app/ingestion/parser.py) | [parsing/](app/ingestion/parsing/) 按页面提取、版面、标题、表格、图片、重排和导出分工 |
| 切块 | [chunker.py](app/ingestion/chunker.py) | [chunking/](app/ingestion/chunking/) 跟踪章节、生成内容单元、拆分超长表格 |
| 向量生成 | [embedder.py](app/ingestion/embedder.py) | [infra/embeddings/](app/infra/embeddings/) 管理模型配置、编码、归一化和缓存 |
| 写入索引 | [indexer.py](app/ingestion/indexer.py) | [validation.py](app/ingestion/validation.py) 校验批次，[sources.py](app/ingestion/sources.py) 整理来源，[index_repo.py](app/infra/index_repo.py) 写入、核对并切换批次 |

向量生成完成后才更新磁盘上的 `current.json`。执行 `ingest --publish` 时，入库批次必须与本次生成的路径一致。数据库中的当前批次只在写入和核对都成功后切换。目录同步和入库共用 [文档仓库](app/infra/document_repo.py) 中的事务锁。

## 本地检查

在项目根目录使用 Python 3.12 运行以下命令。

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check backend tests main.py
python -m backend.app.cli --help
```

使用 `python -m backend.app.cli serve` 启动服务。实际问答需要模型配置，实际检索需要 PostgreSQL、pgvector 和已发布的向量批次。本地 BGE-M3 推理还需要模型文件、PyTorch、Transformers 和 FlagEmbedding。

`database --check` 检查数据库结构。`database --init` 初始化空库。`catalog-sync` 默认预览，加 `--execute` 才写入。
