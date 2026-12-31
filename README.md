# Maritime-RAG

面向海事领域的多模态法规检索与实测数据分析 Agent 系统：融合 **中英文海事法规/国际公约混合检索（PostgreSQL + pgvector + FTS + BGE-M3）**、**5,000 万级 AIS 船舶轨迹分析（DuckDB）**、**台风与 ERA5 海洋气象联动（xarray）**、**独立零侵入可观测性（Langfuse 5.x）** 与 **自动化量化评测体系（Ragas + 海事业务规则）**。

## 项目结构

```text
Maritime-RAG/
├── main.py                  # 后端统一启动入口
├── backends/                # 核心业务后端（FastAPI + MCP 2.x + 自研 AgentRuntime）
│   ├── app/
│   │   ├── agent/           # ReAct 规划循环、上下文记忆压缩、工具调度、引文合成器
│   │   ├── rag/             # 双路混合检索、RRF 融合、多文档对比保底、逐字引文校验
│   │   ├── tools/           # 原生工具 + Streamable HTTP MCP 服务端（AIS / 气象 / 联网）
│   │   ├── repository/      # PostgreSQL 知识库、AIS DuckDB、ERA5 气象、SQLite 会话
│   │   ├── ingestion/       # PDF 解析、图表提取、BGE 分词切块、断点向量化入库
│   │   ├── service/         # 聊天编排、SSE 游标流任务管理、知识库入库服务
│   │   ├── controller/      # REST & SSE API 路由
│   │   ├── client/          # 异步 LLM 客户端、MCP 客户端、BGE-M3 编码器
│   │   └── config/          # 强类型 Settings、依赖注入容器与日志配置
│   ├── config/mcp.json      # MCP 工具白名单、只读并发与重试策略
│   ├── migrations/          # PostgreSQL + pgvector 初始化 SQL
│   └── skills/              # 按需动态加载的海事工作流技能（SKILL.md）
├── frontend/                # React + TypeScript + Vite 流式问答前端（支持 SSE 断点续传）
├── observability/           # 独立零侵入可观测性模块（Langfuse 5.x 事件观察者）
├── eval/                    # 独立量化评测体系（200 题海事基准 + 检索消融 + Ragas）
└── scripts/                 # 辅助脚本（海事公开法规 PDF 批量下载器 maritime_fetch.py）
```

## 快速启动

```powershell
# 1. 安装依赖（Python >= 3.12）
pip install -r requirements.txt

# 2. 初始化 PostgreSQL 知识库与入库 PDF（将 PDF 放入 data/pdfs/）
python -m backends.app.cli database --init
python -m backends.app.cli ingest data/pdfs --device cuda --fp16 --batch-size 4

# 3. 启动后端（自动挂载 FastAPI + /mcp/ais + /mcp/weather + /mcp/deepseek）
python main.py

# 4. 启动前端
cd frontend
npm install
npm.cmd run dev
```

## 可观测性与评测

- **可观测性（零业务代码侵入）**：详见 [observability/README.md](observability/README.md)，在 `backends/.env` 配置 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 即自动开启全链路追踪。
- **离线评测**：详见 [eval/README.md](eval/README.md)

```powershell
# 检索层 93 题消融（dense / lexical / hybrid）
python -m eval.run_retrieval_eval --strategies dense lexical hybrid --top-k 5

# 端到端 Agent 评测（支持 --concurrency 并发、--resume 断点续跑、--ragas、--langfuse）
python -m eval.run_agent_eval --concurrency 4 --run-name benchmark_200
```

### 已验证量化基线（v3.6）

| 评测项 | 核心结果 |
|---|---|
| **93 题检索层消融（Top-5）** | `hybrid` **Hit@5 0.946 / Recall@5 0.891 / MRR 0.873**，三项全面优于单路 `dense`（MRR 0.838）与 `lexical`（MRR 0.844） |
| **200 题端到端基准（v3.6 严格规则）** | `regulation_qa` **30/30（100%）**、`scenario_qa` **30/30（100%）**、`evidence` 模式 **91.6%（76/83）**、禁调安全 **100%**、严格引文 **86.0%**、工具选择 **88.4%**、单题平均耗时 **15.3 s**（全量 200 题明细见 `eval/results/v3.6_benchmark_200.jsonl`） |
