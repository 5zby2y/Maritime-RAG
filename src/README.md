# 代码目录

按功能分文件夹，使用普通脚本导入，不需要 `__init__.py`。

| 目录 | 职责 | 主要入口 |
| --- | --- | --- |
| `ingestion/` | PDF解析、切块、向量化及模型管理 | `pdf_parser.py`、`document_chunker.py`、`embeddings.py` |
| `storage/` | 数据库初始化、检查及向量入库 | `database.py`、`import_vectors.py` |
| `rag/` | 检索、比较问题的证据检索、DeepSeek调用及带引用回答 | `search.py`、`answer_generator.py` |
| `common/` | 来源路径和token计数 | 由其他脚本调用 |
| `evaluation/` | 标注问题的检索与回答评测 | `evaluate_rag.py` |
| `tools/` | MCP客户端和自定义工具服务 | `tool_server.py` |
| `ui/` | 本地聊天页面、会话与工具状态展示 | `chat_server.py` |

## 依赖

```bat
python -m pip install -r requirements.txt       检索、问答、网页工具
python -m pip install -r requirements-mcp.txt   MCP工具接入
python -m pip install -r requirements-full.txt  再加向量化与PDF解析
```

## 测试

```bat
python -m pytest tests -q
```

`tests/`为纯函数回归测试，不需要模型、数据库和网络：引用逐字校验、引用候选生成、
几何与CPA计算、单位换算、网页正文提取与地址校验、DeepSeek限流重试。

## 运行

在项目根目录执行：

```bash
python src/run.py parse
python src/run.py chunk
python src/run.py embed
python src/run.py database
python src/run.py import
python src/run.py search "船舶防台风有哪些准备要求？"
python src/run.py ask "船舶防台风有哪些准备要求？"
python src/run.py agent
python src/run.py chat
python src/run.py evaluate
```

各命令可加 `--help` 查看参数，也可以直接运行对应入口文件。
`export-cache` 导出已经完成的缓存向量，供只导入部分数据时使用。

## 调用关系

```text
资料：pdf_parser → document_chunker → embeddings → import_vectors
检索：search → Dense(pgvector) + Lexical(FTS) → RRF → 数据库
问答：answer_generator → rag_retrieval → search → 数据库
      answer_generator → deepseek_client → 回答与引用校验
```

`search.py` 默认执行 BGE-M3 Dense + PostgreSQL FTS + RRF 的 Hybrid Retrieval；可用 `--strategy dense` 回到原 Dense-only。
`rag_retrieval.py` 在普通问题上复用基础检索，跨文档比较时拆解问题并组织证据。
知识库无法回答或未检索到证据时，问答入口会使用DeepSeek已有知识回答，
明确标注“通用知识回答，非知识库证据”，不附加知识库引用。部分证据回答仍保留引用和不足说明。
统一ask/agent保存会话，模型使用最近六轮；ask-local仅保留内存会话。
历史只作对话背景，不作为引用证据；输入 `/clear` 清空。
新增海事工具、网页入库和工具评测说明见`ui/README.md`。
`runtime.py` 统一配置以上功能目录的导入路径，`run.py` 提供统一入口。

项目根目录的 `data/` 存放资料和处理产物，`sql/` 存放数据库建表脚本，
`tests/` 存放回归测试。
