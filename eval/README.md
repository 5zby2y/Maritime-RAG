# Maritime-RAG 评测与可观测性指南

本目录完全独立于 `backends/app/` 业务代码，采用 **Langfuse（全链路追踪与版本对比）+ Ragas（通用 RAG 指标）+ 海事自定义业务规则（工具选择/参数/引文/拒答）** 方案。

## 1. 启用 Langfuse 全链路可观测性（可选）

在 `backends/.env` 中配置以下变量即可自动开启主服务与评测脚本的全链路 Trace（未配置时自动零开销关闭）：

```env
LANGFUSE_PUBLIC_KEY=pk-lf-xxxx
LANGFUSE_SECRET_KEY=sk-lf-xxxx
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # 本地 Docker 部署可改为 http://127.0.0.1:3000
```

## 2. 评测数据集

- 正式评测集（默认）：`eval/datasets/maritime_benchmark_200.jsonl`（共 **200 题**，覆盖 4 种模式：`evidence` 83 / `live` 79 / `mock` 23 / `direct` 15）
  - `regulation_qa`（30 题）：海事法规与国际公约单文档查证与引文核验
  - `scenario_qa`（30 题）：实务情景合规判定与条款适用推理
  - `comparison`（20 题）：跨文档多法规/公约对照检索与综合比较
  - `ais_tool`（30 题）：AIS 视图、单船轨迹、港口活动、海域船流与只读 SQL
  - `weather_tool`（20 题）：台风目录/最佳路径、ERA5 海洋气象与台风-AIS 联动
  - `multi_tool`（30 题）：AIS × 气象多工具协同与仿真计算（含 `mock` 演练）
  - `dialogue_recovery`（20 题）：多轮历史上下文恢复（12 题）与异常/缺项故障恢复（8 题）
  - `refusal`（20 题）：证据不足拒答、越界拒答、歧义反问澄清与越权操作拦截

## 3. 检索层消融评测（快、零 LLM 费用）

对比 `dense`、`lexical`、`hybrid` 三种检索策略在 **93 道**含 `expected_docs` 检索题上的 `Hit@K`、`Recall@K`、`MRR` 与平均延迟：

```powershell
python -m eval.run_retrieval_eval --strategies dense lexical hybrid --top-k 5
```

## 4. 端到端 Agent 评测（自定义业务规则 + Ragas + Langfuse）

```powershell
# 1. 快速试跑前 5 题（自动拉起本地临时 MCP 服务，无需另开后端，不污染聊天记录）
python -m eval.run_agent_eval --limit 5

# 2. 按分类或模式筛选运行（支持 evidence / live / direct / mock）
python -m eval.run_agent_eval --category ais_tool weather_tool
python -m eval.run_agent_eval --mode mock

# 3. 并发快速跑完整 200 题（支持 --resume 断点续跑）
python -m eval.run_agent_eval --concurrency 4 --resume --run-name v3.5_benchmark_200

# 4. 完整 200 题 + Ragas 指标 + 同步题库与全部评分到 Langfuse 面板
python -m eval.run_agent_eval --concurrency 4 --ragas --langfuse --sync-dataset --run-name v3.5_benchmark_200
```

## 5. 评测结果说明

- 逐题明细保存在 `eval/results/<run_name>.jsonl`
- 汇总指标保存在 `eval/results/<run_name>_summary.json`
- 自定义业务规则位于 `eval/rules.py`：
  - `tool_selection`：是否选中预期工具
  - `tool_args`：关键参数（MMSI、港口名、台风名等）是否正确
  - `efficiency`：执行步数是否超预算、是否存在工具报错
  - `citation_pass`：是否通过三级逐字引文校验
  - `refusal_accuracy` / `no_forbidden`：无证据/陷阱题是否正确拒答且不编造数值
  - `keyword_recall`：关键海事事实词召回率
