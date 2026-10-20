# Maritime-RAG 主干代码

系统保留六个功能目录，使用 `src/run.py` 作为统一入口。普通脚本可直接在 PyCharm 中运行，`runtime.py` 只负责项目路径和跨目录导入。

| 目录 | 作用 | 阅读入口 |
| --- | --- | --- |
| `ingestion/` | PDF 解析、切块、向量化和网页入库 | `pdf_parser.py` → `document_chunker.py` → `embeddings.py` |
| `storage/` | PostgreSQL 建表与入库、SQLite 会话保存 | `database.py`、`import_vectors.py`、`conversation_store.py` |
| `rag/` | 混合检索、证据组织、大模型回答 | `search.py`、`evidence.py`、`mcp_agent.py` |
| `tools/` | MCP 连接与工具实现 | `mcp_client.py`、`tool_server.py` |
| `ui/` | 本地聊天服务和静态界面 | `chat_server.py`、`chat.js` |
| `common/` | 环境配置、来源路径、token 计数 | `settings.py`、`source_paths.py`、`token_counter.py` |

## 安装和配置

Python 需要 3.11 或更高版本。数据库和模型密钥使用项目根目录 `.env` 或进程环境变量；密钥不要写入源码。

```powershell
python -m pip install -r requirements.txt
# PDF/OCR、向量化以及 Dense/Hybrid 检索需要完整依赖：
python -m pip install -r requirements-full.txt
```

向量检索还需要与入库批次一致的本地 BGE-M3 模型。模型缓存由 `MARITIME_MODEL_CACHE` 配置，具体路径规则在 `ingestion/model_cache.py`。MCP 服务及工具白名单在 `config/mcp.json`。

## 常用命令

在项目根目录执行，各命令后加 `--help` 查看参数：

```powershell
python src/run.py parse
python src/run.py chunk
python src/run.py embed --local-only
python src/run.py database
python src/run.py import
python src/run.py search "船舶防台风有哪些准备要求？"
python src/run.py ask "船舶防台风有哪些准备要求？"
python src/run.py chat
```

- `search`：只返回检索证据，默认 Dense + Lexical + RRF，可用 `--strategy lexical` 或 `dense` 切换。
- `ask`：知识库、联网和海事工具问答，保存会话；`agent` 保留为同一命令的兼容别名。
- `ask-local`：只使用本地知识库和模型回答，不连接 MCP；最近六轮只保存在内存。
- `web-import URL`：保存网页；`web-import --publish` 合并已有资料并发布新完整批次。
- `database --check`：只检查数据库；省略 `--check` 才执行尚未应用的迁移。

评测命令和部分缓存导出脚本已移除。中断的向量化继续执行原 `embed` 命令，仍会复用已计算缓存并在整批完成后发布。

## 主调用链

```text
PDF → pdf_parser → document_chunker → embeddings → import_vectors → PostgreSQL
网页 → web_import ────────────────→ embeddings → import_vectors → PostgreSQL

chat_server / ask → mcp_agent → mcp_client → MCP 工具
                                              ├─ knowledge_search → rag_retrieval → search → PostgreSQL
                                              ├─ read_webpage / Exa
                                              └─ maritime_tools

ask-local → answer_generator → rag_retrieval → search → PostgreSQL
                            → deepseek_client → evidence 引用校验

聊天记录 → conversation_store → data/chat/sessions.sqlite3
```

`search.py` 负责双路检索和 RRF；`rag_retrieval.py` 只负责跨文档比较与可选模型重排；`evidence.py` 统一处理证据整理、逐字引用校验和回答排版。普通检索不会因为加载命令帮助而初始化模型或访问数据库。

`deepseek_client.py` 负责模型配置和请求重试，直接使用 `common/settings.py` 读取环境配置，不依赖数据库模块。模型回答缺乏证据时明确标为通用知识，不能伪造引用；历史只作为对话上下文。

数据及模型不随本次源码精简删除。数据库仍使用原 `maritime_rag` 表结构，`sql/design/` 中的设计稿尚未接入。UI 操作见 [ui/README.md](ui/README.md)，工具说明见 [tools/README.md](tools/README.md)。
