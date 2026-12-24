# Maritime-RAG 项目架构迭代与演进记录

本文档完整梳理 **Maritime-RAG** 从早期海事法规问答原型，演进为“**原生 Agent 编排 + 严格防幻觉海事 RAG + 多模时空数据（纯 AIS / 台风 / ERA5 风浪）+ 标准化 MCP 生态**”工程级系统的完整迭代过程、关键架构取舍、Bug 修复记录与后续“感知—规划—决策”演进路线。

---

## 一、演进全景总览

```mermaid
flowchart LR
    V1["阶段 1：初始单体原型<br/>legacy backend/<br/>固定流程 RAG + 耦合 PG AIS"]
    V2["阶段 2：分层重构与协议统一<br/>backends/ 11层架构<br/>SSE 流式 + 14 工具 + 前端升级"]
    V3["阶段 3：多模存储解耦（全 UTC）<br/>PG knowledge + DuckDB/Parquet AIS<br/>+ xarray ERA5 + IBTrACS 台风"]
    V4["阶段 4：Agent 与 Service 深度加固<br/>统一 Agent Loop + MCP 懒连接缓存<br/>+ 逐屏障去重 + 零丢包 SSE"]
    V5["下一阶段：感知-规划-决策闭环<br/>/mcp/routing/ 避台航线<br/>+ OpenS100 海图 + 视觉/3D 态势"]

    V1 --> V2 --> V3 --> V4 --> V5
```

| 维度 | 重构前（旧 `backend/`） | 当前最新状态（`backends/` + `frontend/`） |
|---|---|---|
| **后端架构** | `core/`、`infra/`、`services/` 职责混杂，存在模块级全局单例 | Spring-Boot 风格 11 明确分层（`common`/`config`/`handler`/`controller`/`service`/`agent`/`rag`/`tools`/`client`/`repository`/`ingestion`，共 65 个模块），显式 IoC 容器零全局单例 |
| **前端交互** | 轮询为主，思考链与流式正文展示割裂 | `POST /api/ask/stream` 实时 SSE 流式 Markdown + 可折叠深度思考链 + `answer_reset` 防拼串 + 来源徽章（法规/联网/AIS/气象） |
| **Agent 决策方式** | 硬编码正则寒暄路由（`is_greeting`），`executor.py` 724 行职责过重 | **统一原生 Function Calling Agent Loop**，由模型自主决策；`Runtime` / `ToolExecutor` / `Context` / `Synthesizer` / `Skills` 职责彻底解耦 |
| **工具体系** | 13 个工具，AIS 与台风字段硬耦合 | **17 个工具**（6 原生 + 5 纯 AIS MCP + 4 气象台风 MCP + 2 联网 MCP），全由 `mcp.json` 驱动白名单与并发安全策略，支持 **Schema 缓存与按服务懒连接** |
| **数据底座** | 双 PG 库（`maritime_rag_v2_lite` + `ship_ais`），AIS 与台风冗余混存 | **多模异构存储（全链路 UTC）**：单 PG `maritime_rag`（`knowledge` 模式）+ `DuckDB/Parquet` 纯 AIS（5,069 万行，`YYYY/MM` 分区）+ `DuckDB/xarray` 独立气象台风（IBTrACS + ERA5）+ SQLite 会话 |
| **自动化验证** | 零散手工脚本 | 固化离线回归测试套件（`backends/tests/`，**24 项 pytest 全部通过**）+ `ruff` 0 错 + 前端 `eslint` 0 警告 & `vite build` 通过 |

---

## 二、分阶段迭代明细

### 阶段 1：后端全面分层重构与基础能力补齐

**目标**：彻底淘汰旧版 `backend/`，建立高内聚、低耦合、可测试的工程底座。

1. **统一分层与异常处理**
   - `common/`：收敛为单一异常类 `AppError(ErrorCode, ...)` 与强类型数据模型（`AgentEvent`、`LLMToolResponse`、`StreamChunk`），并通过 `protocols.py` 解耦各层接口。
   - `config/`：基于 `pydantic-settings` 建立强类型 `Settings`（自动加载 `backends/.env`），新增 `AppContainer` 显式装配并统一托管资源释放。
   - `handler/`：统一异常映射中间件、CORS 与同源写请求防护（拦截非法跨源 POST）。
2. **Tools 与安全边界加固**
   - 统一 `ToolRegistry`：固定工具排序保证 KV-Cache 前缀稳定、**执行白名单改为必传**、禁止跨来源覆盖原生工具、注册阶段通过 `jsonschema` 预检并缓存校验器。
   - 权限与并发策略完全由 [mcp.json](file:///e:/pythonCode/Maritime-RAG/backends/config/mcp.json) 驱动，并实现**参数感知读写并发屏障**（如带 `export_csv` 的只读查询自动降级为串行屏障，且禁止自动重试）。
   - 新增 `search_knowledge_documents` 实现**RAG 书目按需发现**，彻底移除 System Prompt 中静态注入的全部 PDF 书单，显著节省上下文 Token。
   - 新增 `web_client.py` 公网域名 SSRF 防护（拦截 `localhost`、内网段、元数据地址、`file://`）。
3. **RAG 检索与逐字引文校验升级**
   - `query_rewriter.py`：统一 `NFKC` 归一化，修复 `MLC`/`STCW`/`ISM`/`ISPS` 等短公约缩写词边界匹配、罗马数字条款编号（`Regulation II-2/4.5`、`Annex V`）与真相邻英文双词短语。
   - `retriever.py` & `reranker.py`：在邻块扩展前保留 `matched_text` 供精排（避免邻块截断核心命中段）；修复 `set(ids)` 遇不可哈希 JSON 元素的崩溃 Bug；严格遵守 `rerank=False`；跨文档对比缺失某方证据时明确返回 `comparison_complete=False` 与 `missing_sources`。
   - `citation.py`：分离 `section_path` 与逐字匹配正文，严格执行 `QUOTE_CHOICES_TOTAL = 300` 全局上限。
4. **前端升级与旧版清理**
   - 升级 `frontend/` 全面对接 `POST /api/ask/stream` 与 `GET /api/jobs/{jid}/stream` 断线重放、实时思考链折叠与 `answer_reset` 清空机制。
   - 删除旧版 `backend/`、`deploy/`、`backends_langchain_graph/` 残留目录，修复根目录 [main.py](file:///e:/pythonCode/Maritime-RAG/main.py) 入口，全仓零旧引用。

---

### 阶段 2：数据库现代化与多模异构存储解耦（全链路 UTC）

**核心理念**：**不把所有形态的数据硬塞进同一个数据库**——结构化法规走关系/向量库，亿级点位轨迹走列式数据湖，三维气象网格走科学多维数组，各层通过标准 MCP 协议解耦联动。

#### 1. 法规知识库重构（PostgreSQL `maritime_rag`）
- 废弃旧模式名 `maritime_rag_v2_lite` 与旧库 `ship_ais`，统一迁移至简洁规范的 **`knowledge`** 模式（[001_initial.sql](file:///e:/pythonCode/Maritime-RAG/backends/migrations/001_initial.sql)）。
- 补齐两张高频查询索引：`chunks_version_chunk_idx (version_id, chunk_index)` 与 `document_versions_source_file_idx (source_file)`。
- 配置本地离线 `BAAI/bge-m3` 缓存目录（`MARITIME_MODEL_CACHE=D:\Maritime-RAG\huggingface`），全量重新解析、切块、向量化并原子入库 **15 份海事法规 PDF → 1,061 块 1024 维向量 → 196 项图像资产**（批次 `run_7a9b00cd2be44e9f`）。

#### 2. 纯 AIS 存储引擎重构（DuckDB + 按年月分区 Parquet）
- 彻底脱离 PostgreSQL，将 5,069 万行带精细港态（`Open_Sea` / `In_Port_Stopped` / `In_Port_Low_Speed` / `In_Port_Moving`）的纯 AIS 数据按 **UTC 年月目录**合并重排（按 `(mmsi, updatetime)` 排序、ZSTD 压缩、25 万行/Row Group）：
  ```text
  D:\Maritime-RAG\ais\
  └── 2023\
      ├── 06\ais_2023_06.parquet   (5.2 MB   |    601,537 行 |  2,330 艘船)
      └── 07\ais_2023_07.parquet   (487.8 MB | 50,092,464 行 | 10,973 艘船)
  ```
- 重写 [ais_repo.py](file:///e:/pythonCode/Maritime-RAG/backends/app/repository/ais_repo.py)（基于嵌入式 DuckDB）：
  - 自动递归发现目录，注册全量统一视图 `ais_all`（跨月查询无缝拼接）与按月视图 `ais_2023_06`、`ais_2023_07`；
  - 每次连接强制 `SET TimeZone = 'UTC'` + 15 秒 `conn.interrupt()` 硬超时保护；
  - 基于 `sqlglot(read="duckdb")` 的 AST 只读 SQL 护栏，拦截外部文件路径、表函数（`read_parquet`/`glob`/`duckdb_*`）、`COPY`/`ATTACH`/`PRAGMA` 及写操作；
  - 升级港口活动为三层语义（在港船舶 / 在港停泊船舶 / 目的港在航船舶），海域查询补全全区域汇总统计，CSV 导出（上限 5 万行）补齐 `export_truncated` 标识。
  - **实测性能**：5,069 万行中单船轨迹查询 **`~90 ms`**，港口活动统计 **`~715 ms`**，按船型全库聚合 **`~235 ms`**。

#### 3. 独立海洋气象与台风模块（`/mcp/weather/`）
- **台风最佳路径**：从 174 列 IBTrACS v04r01 原始表中提取并清洗出 **美国口径（JTWC/NHC）22 个核心字段**（修复 `"NA"` 海盆误判 `NaN` 坑），输出 [ibtracs_usa.parquet](file:///D:/Maritime-RAG/weather/typhoon/ibtracs_usa.parquet)（280.8 KB，383 个气旋，2022~2025 UTC）。
- **ERA5 风浪气压场**：将 0.25° 大气场（`u10`/`v10`/`msl`）与 0.50° 海浪场（`swh`/`shts`/`mdts`）分离压缩归档至 `D:\Maritime-RAG\weather\era5\2023\06` & `07`。
- 新建 [weather_repo.py](file:///e:/pythonCode/Maritime-RAG/backends/app/repository/weather_repo.py) 与独立 MCP 服务 [weather_tool.py](file:///e:/pythonCode/Maritime-RAG/backends/app/tools/mcp/weather_tool.py)（`/mcp/weather/`，4 工具）：
  - `list_typhoons` / `get_typhoon_track`（DuckDB 查台风目录与 34/50/64 节四象限风圈）；
  - `query_marine_weather`（`xarray` 按月切片，支持单点双线性插值与矩形海域极值统计，自动解算合风速、气象来向风向与蒲福风级）；
  - `query_typhoon_impact`（用 DuckDB `ASOF JOIN` + Haversine 球面距离**动态实时联动台风路径与 5,069 万行纯 AIS**，无需在 AIS 表中冗余存气象列）。

---

### 阶段 3：Agent 核心引擎深度重构与可靠性加固

针对多轮源码审查与隔离测试暴露出的工程缺陷，对 `backends/app/agent/` 进行了两轮精准打磨，保持简洁的 6 文件结构：

| 类别 | 原有问题 | 已落地优化 |
|---|---|---|
| **决策统一** | 硬编码正则 `is_greeting()` 路由 | 删除正则寒暄判断，全部请求进入**统一原生 Agent Loop**，由所选模型自主决策直答或按需调工具 |
| **职责拆分** | `executor.py` 724 行包揽 Loop、调度、证据与合成 | `runtime.py` 负责 Agent Loop 与生命周期；`executor.py` 专注 `ToolExecutor` 批次调度；`synthesizer.py` 负责证据路由与核验；`context.py` 为单次任务统一状态容器 |
| **轮次与超时** | 压缩重置 `len(tool_turns)` 绕过轮次上限；工具超时不严格 | 使用永不回退的 `current_turn_index` + `planner_calls` 计数；规划循环套用 `asyncio.timeout_at(deadline)` 硬截止，最终合成享有独立超时预算 |
| **工具去重与落账** | 整批预检导致同批 `read -> shell -> read` 误杀；后续超时丢失前序成果 | 引入 `workspace_version` 版本化读缓存；改为**逐读写屏障实时去重、执行并即时落账**，写操作后自动递增版本 |
| **Token 预算** | `working_tokens()` 漏算 System Prompt 与长 Skill 正文；缺硬上限 | 直接对最终完整 `messages + tools` 估算；区分 `SOFT_TOKEN_LIMIT (36k)` 触发压缩与 `HARD_TOKEN_LIMIT (96k)` 强制收紧/熔断；重写 `_clamp_memory()` 严格限长 |
| **Skill 状态** | 自主 `load_skill` 后三处状态不同步；反复扫盘 | `SkillLoader` 增加基于目录 `mtime` 的元数据缓存；以 `ctx.active_skills` 为**唯一事实来源**，并限制最多 3 个技能、总长 <= 24,000 字符 |
| **证据防幻觉** | Shell 与严格引文校验互斥；核验失败降级流式输出未验证正文；超 16k 字符长证据截断后重复入池 | 解耦 Shell 与严格核验（生成 Word/图表时法规结论仍强制逐字校验，并提示单独复核附件）；核验失败**严禁 `stream_reply` 降级**，改为返回确定性拦截说明与原始依据列表；改用未截断文本 SHA-256 + 文档/页码/chunk 指纹去重 |
| **MCP 懒连接与观测** | 每次寒暄也提前连接全部 MCP 服务；指标不完整 | 增加进程级 MCP Schema 缓存（TTL + `warmup_mcp_catalog()`）与**按服务懒连接**（简单问答 `mcp_connect_ms = 0.0`，调 `ais__*` 只连 `ais`）；`context_stats` 完整输出 `request_id`、`ttft_ms`、`total_latency_ms`、`mcp_connect_ms`、`tool_execution_ms` 与分类型模型调用次数 |

---

### 阶段 4：Service 层并发安全、任务生命周期与零丢包 SSE

针对 `backends/app/service/` 逐项修复隔离测试发现的高风险隐患：

1. **[job_service.py](file:///e:/pythonCode/Maritime-RAG/backends/app/service/job_service.py)**
   - **修复立即取消卡死在 `cancelling`**：引入幂等 `_finish_job()` 与 `task.add_done_callback(_on_task_done)` 兜底，即便任务在尚未进入 `_execute()` 前就被 `cancel()`，也能立刻收敛为 `cancelled` 并释放会话与并发配额。
   - **游标式有界 SSE 广播**：用共享有界 `deque(maxlen=4096)` + 单调递增 `event_id` + `answer_snapshot` + `asyncio.Event` 替代易静默丢包的 `Queue(256)`；常规突发零丢包且绝不丢失 `answer_reset`；滞后超出缓冲窗口时自动发送 `answer_reset` + 快照/终态重同步。
   - 全链路透传 `request_id` 至 `AgentRuntime.answer()`。
2. **[chat_service.py](file:///e:/pythonCode/Maritime-RAG/backends/app/service/chat_service.py)**
   - 引入按 `sid` 分片的会话级 `asyncio.Lock`，统一保护 `ask()`、`clear_session()`、`delete_session()`，消除并发竞态，并在删除会话后自动清理锁条目。
3. **[knowledge_service.py](file:///e:/pythonCode/Maritime-RAG/backends/app/service/knowledge_service.py)**、[postgres_repo.py](file:///e:/pythonCode/Maritime-RAG/backends/app/repository/postgres_repo.py) & **[cli.py](file:///e:/pythonCode/Maritime-RAG/backends/app/cli.py)**
   - 将 `sync_catalog()` 的裸 SQL 与事务迁回 `postgres_repo.py`（调整为先 `pg_advisory_xact_lock` 再 `SELECT`），将 `catalog_sync_main()` CLI 入口迁入 `cli.py`，清理旧 `"V2-Lite"` 文案，`KnowledgeService` 精简为纯 Service 编排（78 行）。

---

## 三、当前系统最终架构

```mermaid
flowchart TB
    FE["React + Vite 前端<br/>SSE 实时流式 Markdown · 思考链 · 证据卡片 · 附件下载"]

    subgraph API["FastAPI 接入与编排层 (backends/app)"]
        CTRL["Controller + SSE<br/>/api/ask/stream · /api/jobs · /api/search · /api/source · /api/artifacts"]
        SVC["Service 层<br/>ChatService (会话锁) · JobService (有界可重同步 SSE) · KnowledgeService"]
        AGT["Agent 引擎层<br/>AgentRuntime (统一 Loop + MCP 缓存) · ToolExecutor (逐屏障去重)<br/>AgentContextManager (单状态源 + 软硬预算) · AnswerSynthesizer (严格引文)"]
    end

    subgraph TOOLS["工具与 MCP 协议层（共 17 个工具）"]
        NAT["Native Tools (6)<br/>knowledge_search · search_knowledge_documents<br/>load_skill · list_files · read_file · shell"]
        AIS_M["/mcp/ais/ (5)<br/>list_datasets · get_vessel_track<br/>query_area_vessels · query_port_activity · run_readonly_sql"]
        WTH_M["/mcp/weather/ (4)<br/>list_typhoons · get_typhoon_track<br/>query_marine_weather · query_typhoon_impact"]
        WEB_M["/mcp/deepseek/ (2)<br/>web_search · web_fetch (SSRF 防护)"]
    end

    subgraph DATA["多模异构数据底座（全链路 UTC）"]
        PG["PostgreSQL maritime_rag<br/>knowledge 模式 · pgvector + FTS (15 PDF / 1,061 块)"]
        PQ["DuckDB + Parquet<br/>D:\Maritime-RAG\ais\YYYY\MM\ (5,069 万行纯 AIS)"]
        NC["DuckDB + xarray / NetCDF<br/>D:\Maritime-RAG\weather\ (IBTrACS + ERA5 风浪)"]
        SQLITE["SQLite<br/>data/chat/sessions.sqlite3 (多轮会话)"]
    end

    FE <--> CTRL --> SVC --> AGT
    AGT --> NAT & AIS_M & WTH_M & WEB_M
    NAT --> PG
    AIS_M --> PQ
    WTH_M --> NC
    WTH_M -. "ASOF JOIN 动态联动" .-> PQ
    SVC --> SQLITE
```

---

## 四、自动化验证基线

项目已固化全套离线自动化测试与静态检查（零外部数据库/网络依赖即可秒级运行）：

| 检查项 | 执行命令 | 当前状态 |
|---|---|---|
| **后端代码规范** | `.\.venv\Scripts\python.exe -m ruff check --target-version py312 backends main.py` | **0 errors** |
| **后端回归测试** | `.\.venv\Scripts\python.exe -m pytest backends\tests -v --basetemp=.pytest_cache\backends-tmp` | **24 passed (5.43s)** |
| **前端静态检查** | `npm.cmd --prefix frontend run lint` | **0 errors, 0 warnings** |
| **前端生产构建** | `npm.cmd --prefix frontend run build` | **通过 (`frontend/dist/`)** |

测试覆盖分布（`backends/tests/`）：
- [test_agent_loop.py](file:///e:/pythonCode/Maritime-RAG/backends/tests/test_agent_loop.py)（8 项）：轮次守卫、硬超时、Skill 唯一状态同步、单批 `read->shell->read` 逐屏障去重与超时落账、完整 Token 预算、长证据哈希去重、严格核验失败不降级流式输出、MCP 缓存零连接与单服务懒连接。
- [test_api_and_sse.py](file:///e:/pythonCode/Maritime-RAG/backends/tests/test_api_and_sse.py)（7 项）：HTTP 路由、CORS/同源防护、会话 CRUD、参数校验、幂等与 SSE 回放、立即取消任务终态收敛、慢速 SSE 越界重同步与会话锁。
- [test_rag_and_repo.py](file:///e:/pythonCode/Maritime-RAG/backends/tests/test_rag_and_repo.py)（6 项）：短别名与条款改写、逐字引文校验、精排回退、DuckDB/Parquet 纯 AIS 与 `sqlglot` AST 护栏、会话逆序分页、台风 + ERA5 + AIS `ASOF JOIN` 联动。
- [test_tools_and_clients.py](file:///e:/pythonCode/Maritime-RAG/backends/tests/test_tools_and_clients.py)（3 项）：工具权限与防覆盖、参数感知并发安全、SSRF 与 MCP 重试策略、Skill 发现。

---

## 五、后续演进路线（感知—规划—决策一体化平台）

遵循“**岸基监管/运营为主、船端离线只读辅助为延伸；确定性算法保安全下限，Agent 提复杂决策上限，人机协同兜底最终责任**”的现实工程边界，后续可按需渐进接入：

1. **路径规划 MCP（`/mcp/routing/`）**：双尺度障碍物底座——开阔海用开源海岸线 + GEBCO 水深对接台湾海峡 AIS + ERA5/台风（支持最短航线 vs 避台安全航线对比，并与真实商船 AIS 轨迹对照验证）；上海港区自动切换高精海图约束。
2. **电子海图 MCP（`/mcp/chart/`，OpenS100）**：封装上海及长江口区域 S-101 要素与 S-102 精细水深，提供富余水深（UKC）、分道通航制（TSS）与禁航区合规审查。
3. **实时预报与靠离港事件层**：在 `D:\Maritime-RAG\weather\forecast\` 挂载双时间轴（`init_time` + `step`）实时风浪/海流预报；参考 Global Fishing Watch `pipe-events` 派生 `port_calls` / `voyages` 轻量事件表解决跨月航次统计。
4. **视觉与 3D 态势延伸（快慢双系统）**：控制面走 Agent + `/mcp/vision/`（YOLO/SAR 船体检测与 AIS 融合识别黑船），数据面走 WebSocket 二进制流直连浏览器 Three.js 渲染（实船或内河场景下以告警事件唤醒 Agent，严禁大模型直接控舵）。
