# Maritime-RAG

海事知识检索与问答系统（React + TypeScript + Vite 前端 / FastAPI + PostgreSQL pgvector + DeepSeek 后端）。

## 快速启动

### 1. 一体化运行（推荐）

构建前端后，后端 `FastAPI` 自动托管 `frontend/dist` 与 `/api`：

```powershell
npm run build
.venv\Scripts\python.exe main.py
```

访问 `http://127.0.0.1:8000`（API 文档：`http://127.0.0.1:8000/docs`）。

### 2. 前后端分离开发

终端 1 启动后端：

```powershell
.venv\Scripts\python.exe main.py
```

终端 2 启动前端开发服务器（自动将 `/api` 代理到 `127.0.0.1:8000`）：

```powershell
npm run dev
```

访问 `http://127.0.0.1:5173`。

## 配置

真实配置位于 `backend/.env`（环境变量优先于 `.env`）：

- `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`：模型密钥与默认模型。
- `DB_HOST` / `DB_PORT` / `DB_NAME` / `DB_USER` / `DB_PASSWORD`：PostgreSQL 连接配置。
- `MARITIME_RETRIEVAL_STRATEGY`：检索策略（默认 `hybrid`，可选 `dense` / `lexical`）。
- `MCP_BASE_URL`：常驻 HTTP MCP 服务根地址（默认随主服务挂载在 `http://127.0.0.1:8000/mcp`）。
- `MARITIME_CORS_ORIGINS`：允许跨域的前端来源列表。

## 目录结构

```text
Maritime-RAG/
├── main.py                      # 后端兼容启动入口（python main.py / uvicorn main:app）
├── package.json                 # 根目录前端脚本（dev / build / preview / lint）
├── data/                        # 本地 PDF、切块、向量批次、会话 SQLite（不提交 Git）
├── frontend/                    # React 18 + TypeScript + Vite 前端
│   └── src/
│       ├── components/          # Answer / Composer / ConfirmDialog / Icon / Sidebar
│       └── lib/                 # api / chat / questionFlow
└── backend/
    ├── .env                     # 本地环境配置
    ├── config/mcp.json          # MCP 服务白名单配置
    ├── migrations/001_initial.sql
    ├── skills/                  # SKILL.md 工作流指令
    └── app/
        ├── main.py              # FastAPI 应用入口 + 静态前端托管
        ├── cli.py               # 统一命令行入口
        ├── core/                # config（路径/环境/日志）、exceptions（AppError/脱敏错误）
        ├── api/                 # chat_router、knowledge_router、schemas、middleware、exception_handlers
        ├── services/            # chat_service、job_manager、knowledge_service
        ├── rag/                 # channels、neighbors、retriever、query_rewrite、comparison、citation、writer
        ├── agent/               # runtime、loop（完成驱动循环）、context（长任务压缩与熔断）、routing、skills
        ├── tools/               # registry、native_tools、knowledge_tool、shell_tool、deepseek_mcp、ais_mcp
        ├── infra/               # db、ais_db、conversation_repo、document_repo、llm_client、mcp_client、embedding_client、model_cache、token_counter、storage、deepseek_web
        └── ingestion/           # models、cleaner、assets、parser、chunker、embedder、indexer、pipeline
```

## 命令行工具

```powershell
python -m backend.app.cli --help
python -m backend.app.cli parse
python -m backend.app.cli chunk
python -m backend.app.cli embed
python -m backend.app.cli import
python -m backend.app.cli ingest --publish
python -m backend.app.cli database --check
python -m backend.app.cli catalog-sync
python -m backend.app.cli serve
```

## 部署检索模式

服务器可配置 MARITIME_RETRIEVAL_STRATEGY=lexical 使用关键词检索，不加载本地向量模型；默认 hybrid。部署文件见 deploy/README.md。
