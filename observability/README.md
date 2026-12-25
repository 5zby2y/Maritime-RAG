# Maritime-RAG 独立可观测性模块

本目录独立于 `backends/app/` 核心业务代码，通过监听 `AgentRuntime` 已有的 `AgentEvent` 事件流实现 **零业务代码侵入** 的全链路追踪（基于 Langfuse 5.x）。

## 架构特点

- **零侵入解耦**：`backends/app/agent/`（`runtime.py`、`executor.py`）与 `backends/app/client/llm_client.py` 中不包含任何追踪 SDK 代码。
- **外挂事件观察者**：仅在入口边界（`JobService._execute` 与 `eval/run_agent_eval.py`）通过 `trace_agent_run(...)` 挂载 `AgentTraceObserver`，自动捕获：
  - 根 Agent Trace（输入问题、路由、最终状态、引文校验结果、耗时）
  - 阶段子 Span（`planning` / `generating` / `validating` / `compacting`）
  - 工具子 Span（每个工具的入参、产出证据条数与报错信息）
  - Token 与缓存汇总 Generation（供 Langfuse 成本与 Prompt Cache 看板统计）
- **零开销降级**：未在 `backends/.env` 配置 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 时自动退化为空操作。

## 启用方式

在 `backends/.env` 中填入 Langfuse Cloud 或自部署实例密钥即可自动生效：

```env
LANGFUSE_PUBLIC_KEY=pk-lf-xxxx
LANGFUSE_SECRET_KEY=sk-lf-xxxx
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```
