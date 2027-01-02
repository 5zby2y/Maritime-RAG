# Maritime-RAG

**岸基海事智能体与态势决策分析平台**：融合 **PostgreSQL（pgvector）+ BM25 + BGE-M3 海事法规混合检索 RAG**、**5,069 万行历史 AIS 时空查询与空间统计（DuckDB + Parquet）**、**台风四象限风圈与 ERA5 风浪涌联动（xarray）**、**近岸 S-100 电子海图有向 A\* 避碰与 Safety Shield 硬护栏**、**远海 PyTorch CVaR-HRL + Rolling DP 多策略避台** 以及 **8 组 Streamable HTTP MCP 工具编排与自主 ReAct AgentRuntime**。

---

## AI 核心能力与界面展示

### 1. 船位态势工作台 × AI 法规混合检索（RAG + 可溯源引文）

在 MapLibre GL WebGL 态势大屏（台湾海峡 5,069 万行历史 AIS 聚合与单船轨迹回放）旁常驻 **AI 法规与航行副驾驶**。面对公约条款与合规问答，自动执行 **BM25 + BGE-M3 双路召回 → RRF 融合 → 邻块上下文扩展 → 轻量 LLM 重排序**，并输出带 PDF 页码、章节路径与原文溯源的 `[S1..Sn]` 证据卡片。

![船位态势与 AI 法规混合检索](docs/images/ai_rag_copilot.png)

### 2. 台风气象叠加 × AI 防台联动（MCP 工具编排）

叠加历史台风路径与 R34 / R50 / R64 四象限风圈及 ERA5 风浪涌图层，一键触发 **AI 防台**，由 Agent 通过 `asyncio` 并发调用气象台风、AIS 船位、空间统计等 MCP 工具，输出精确数据口径下的船舶风险分层统计与分级疏散建议。

![台风气象与 AI 防台 MCP 研判](docs/images/ai_typhoon_mcp.png)

### 3. 远海台风避台（PyTorch CVaR-HRL + Rolling DP）× AI 方案解读

支持地图直选任意起终点自动绕岛，并行推演并对比 **CVaR-HRL 强化学习推荐**、**Rolling DP 走廊绕航** 与 **原航线正常跟航** 三套方案（杜苏芮核心遭遇综合风险降低 **86.0%**、R34 入圈缩短 **6.0 h**）；AI 副驾驶自动关联当前避台结果并检索《船舶防台风指南》等法规依据，生成结构化决策解读。

![远海台风避台三方案对比与 AI 解读](docs/images/ai_avoidance_hrl.png)

### 4. 近岸 S-100 电子海图避碰 + Safety Shield 安全护栏 × AI 研判

基于 5m 精细 S-102 水深保守池化与 S-101 矢量障碍/分道通航制（TSS）构建规划格网，生成 3 套合规候选航线（最短安全 / 主航道深水 / 宽裕度降速）及沿程水深 UKC 剖面；所有方案须通过原始 5m 水深、COLREGs 与实时禁航区 **Safety Shield 二次硬校验**并支持人工复核留痕。Agent 仅通过 `get_plan_detail` 按 `plan_id` 读取真实校验指标进行对比研判，彻底杜绝坐标幻觉。

![近岸 S-100 航线规划与 Safety Shield AI 研判](docs/images/ai_s100_routing.png)

---

## 系统架构与核心模块

```text
Maritime-RAG/
├── main.py                      # 统一启动入口（后端 FastAPI + MCP 挂载）
├── backends/                    # 核心后端（FastAPI + 8 组 MCP / 27 工具 + 自研 AgentRuntime）
│   ├── app/
│   │   ├── agent/               # ReAct 执行循环、asyncio 读写屏障调度、Token 预算滚动压缩、Prompt Cache 前缀复用、map_action 联动
│   │   ├── rag/                 # PostgreSQL(pgvector) + BM25 混合检索、RRF 融合、邻块扩展、跨文档对比拆解与 LLM 重排
│   │   ├── algorithms/          # 独立科研算法层：模型延迟加载注册表、AIS 跳点 DP 清洗、IMO 稳性物理评估、CVaR-HRL + Rolling DP 避台
│   │   ├── tools/               # 原生工具 + 8 组 Streamable HTTP MCP 服务（AIS/空间统计/质控耐波/远海避台/气象/海图/近岸规划/联网搜索）
│   │   ├── repository/          # PostgreSQL 知识库、DuckDB AIS(5,069 万行)、ERA5/台风 NetCDF、S-100 电子海图、SQLite 审批与会话
│   │   ├── service/             # 聊天流式编排、近岸 S-100 规划与 Safety Shield、远海避台编排、耐波质控、知识库入库服务
│   │   ├── controller/          # REST & SSE API 路由
│   │   └── config/              # 强类型 Settings、依赖注入容器与日志配置
│   ├── config/mcp.json          # MCP 工具白名单、只读并发与重试/熔断策略
│   ├── migrations/              # PostgreSQL + pgvector 初始化 SQL
│   ├── skills/                  # 按需加载的海事领域工作流技能（SKILL.md）
│   └── tests/                   # 54 项 pytest 回归与数值等价测试
├── frontend/                    # React + TypeScript + Vite + MapLibre GL WebGL 态势与 AI 副驾驶工作台
├── docs/images/                 # 系统 AI 融合能力界面截图
├── observability/               # 独立零侵入可观测性模块（Langfuse 5.x 事件观察者）
├── eval/                        # 独立量化评测体系（200 题海事基准 + 93 题检索消融 + Ragas）
└── scripts/                     # 海事公开法规 PDF 批量下载器等辅助脚本
```

---

## 快速启动

```powershell
# 1. 安装后端依赖（Python >= 3.12）
pip install -r requirements.txt

# 2. 初始化 PostgreSQL 知识库与入库法规 PDF（将 PDF 放入 data/pdfs/）
python -m backends.app.cli database --init
python -m backends.app.cli ingest data/pdfs --device cuda --fp16 --batch-size 4

# 3. 启动后端（自动挂载 FastAPI 8000 端口及 8 组 MCP 服务，预热 27 个工具）
python main.py

# 4. 启动前端（Vite 5173 端口）
cd frontend
npm install
npm.cmd run dev
```

---

## 质量验证、可观测性与离线评测

- **自动化回归与数值等价测试**：`pytest backends/tests/ -v`（54 项测试覆盖近岸 S-100 规划护栏、AIS 跳点清洗、IMO 稳性/阻力功物理公式及 CVaR-HRL 避台推理逐点等价校验）。
- **零侵入可观测性**：详见 [observability/README.md](observability/README.md)，在 `backends/.env` 配置 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 自动开启全链路追踪。
- **离线评测**：详见 [eval/README.md](eval/README.md)。

```powershell
# 检索层 93 题消融（dense / lexical / hybrid）
python -m eval.run_retrieval_eval --strategies dense lexical hybrid --top-k 5

# 端到端 Agent 评测（支持 --concurrency 并发、--resume 断点续跑、--ragas、--langfuse）
python -m eval.run_agent_eval --concurrency 4 --run-name benchmark_200
```

### 已验证量化基线

| 评测项 | 核心结果 |
|---|---|
| **93 题检索层消融（Top-5）** | `hybrid` **Hit@5 0.946 / Recall@5 0.891 / MRR 0.873**，全面优于单路 `dense`（MRR 0.838）与 `lexical`（MRR 0.844） |
| **200 题端到端基准（严格规则）** | `regulation_qa` **30/30（100%）**、`scenario_qa` **30/30（100%）**、`evidence` 模式 **91.6%（76/83）**、禁调安全 **100%**、严格引文 **86.0%**、工具选择 **88.4%**、单题平均耗时 **15.3 s** |
| **后端自动化回归测试** | `pytest backends/tests/` **54/54 全部通过**；前端 `tsc --noEmit`、`eslint --max-warnings 0`、`vite build` 零告警通过 |
