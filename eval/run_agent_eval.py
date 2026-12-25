"""端到端 Agent 评测主入口：批量运行 AgentRuntime -> 海事自定义规则 -> Ragas 指标 -> Langfuse 上报。

用法示例：
  python -m eval.run_agent_eval --limit 5                         # 快速试跑前 5 题（含自动拉起本地 MCP）
  python -m eval.run_agent_eval --ragas --run-name v3.0_hybrid    # 全量评测 + Ragas 指标
  python -m eval.run_agent_eval --ragas --langfuse --sync-dataset # 同步题库与全部评分到 Langfuse
  python -m eval.run_agent_eval --category ais_tool weather_tool  # 仅测 AIS 与气象工具题
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import socket
import statistics
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backends.app.config.logging import configure_logging
from backends.app.config.settings import Settings
from backends.app.main import build_container, create_app
from eval.ragas_scorer import RagasScorer
from eval.rules import evaluate_business_rules
from observability import (
    flush_traces,
    get_langfuse,
    report_scores,
    sync_dataset,
    trace_agent_run,
)

logger = logging.getLogger("maritime_rag.eval")

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "maritime_benchmark_200.jsonl"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
_SKIP_RAGAS_BEHAVIORS = {"insufficient", "out_of_scope", "clarify", "refuse_action", "no_match"}


def load_cases(
    path: Path,
    *,
    categories: set[str] | None = None,
    modes: set[str] | None = None,
    ids: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if categories:
        cases = [c for c in cases if c.get("category") in categories]
    if modes:
        cases = [c for c in cases if c.get("mode") in modes]
    if ids:
        cases = [c for c in cases if c.get("id") in ids]
    return cases[:limit] if limit else cases


@contextmanager
def mock_tool_fixtures(case: dict[str, Any]):
    """对 mode=mock 且带 fixtures 的演练题，在 ToolRegistry 层按工具名队列注入模拟返回/报错。"""
    fixtures = case.get("fixtures") or []
    expected_calls = case.get("expected_calls") or []
    if case.get("mode") != "mock" or not fixtures:
        yield
        return

    from backends.app.tools.registry import ToolRegistry

    queues: dict[str, list[dict[str, Any]]] = {}
    for item in sorted(fixtures, key=lambda x: int(x.get("call_index", 0))):
        idx = int(item.get("call_index", 0))
        if 0 <= idx < len(expected_calls):
            tool_name = str(expected_calls[idx].get("tool") or "")
            if tool_name:
                queues.setdefault(tool_name, []).append(item)

    orig_call = ToolRegistry.call

    async def _patched_call(self, name: str, arguments: dict[str, Any], **kwargs: Any) -> Any:
        if q := queues.get(name):
            fx = q.pop(0)
            if fx.get("error"):
                raise RuntimeError(str(fx["error"]))
            return fx.get("result")
        return await orig_call(self, name, arguments, **kwargs)

    ToolRegistry.call = _patched_call  # type: ignore[method-assign]
    try:
        yield
    finally:
        ToolRegistry.call = orig_call  # type: ignore[method-assign]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def embedded_mcp_server(settings: Settings):
    """在本地临时端口启动内嵌 FastAPI + MCP 服务，免去手动先开后端服务。"""
    import uvicorn

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    eval_settings = Settings.load(mcp_base_url=f"{base_url}/mcp", retrieval_strategy=settings.retrieval_strategy)
    app = create_app(eval_settings)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True, name="eval-mcp-server")
    thread.start()
    deadline = time.monotonic() + 20.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.1)
    if not server.started:
        raise RuntimeError("内嵌 MCP 评测服务启动超时")
    try:
        yield eval_settings
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def aggregate_summary(records: list[dict[str, Any]], *, run_name: str, strategy: str) -> dict[str, Any]:
    metric_buckets: dict[str, list[float]] = {}
    latencies: list[float] = []
    tokens: list[int] = []
    cache_rates: list[float] = []
    passed_count = 0

    for rec in records:
        if rec.get("rule_eval", {}).get("overall_pass"):
            passed_count += 1
        for k, v in (rec.get("scores") or {}).items():
            if isinstance(v, (int, float)):
                metric_buckets.setdefault(k, []).append(float(v))
        stats = rec.get("context_stats") or {}
        if stats.get("total_latency_ms") is not None:
            latencies.append(float(stats["total_latency_ms"]))
        if stats.get("prompt_tokens") is not None:
            tokens.append(int(stats["prompt_tokens"]) + int(stats.get("completion_tokens") or 0))
        if stats.get("cache_hit_rate") is not None:
            cache_rates.append(float(stats["cache_hit_rate"]))

    return {
        "run_name": run_name,
        "retrieval_strategy": strategy,
        "total_cases": len(records),
        "rule_pass_rate": round(passed_count / max(len(records), 1), 4),
        "metrics": {k: round(statistics.mean(vs), 4) for k, vs in sorted(metric_buckets.items())},
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "avg_cache_hit_rate": round(statistics.mean(cache_rates), 4) if cache_rates else 0.0,
    }


async def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    cases = load_cases(
        args.dataset,
        categories=set(args.category) if args.category else None,
        modes=set(args.mode) if args.mode else None,
        ids=set(args.ids) if args.ids else None,
        limit=args.limit,
    )
    if not cases:
        raise SystemExit("没有匹配到任何评测样本，请检查 --dataset / --category / --ids 参数。")

    base_settings = Settings.load(retrieval_strategy=args.strategy)
    lf_client = get_langfuse(base_settings) if args.langfuse else None
    if args.langfuse and lf_client is None:
        logger.warning("未检测到 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，将仅输出本地评测报告。")
    if lf_client is not None and args.sync_dataset:
        sync_dataset(args.dataset_name, cases, settings=base_settings)

    ragas_scorer = (
        RagasScorer(base_settings, judge_model=args.judge_model, enable_relevancy=not args.no_relevancy)
        if args.ragas
        else None
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"agent_{args.strategy}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_jsonl = RESULTS_DIR / f"{run_name}.jsonl"
    out_summary = RESULTS_DIR / f"{run_name}_summary.json"

    async def execute_with(cfg: Settings) -> list[dict[str, Any]]:
        container = build_container(cfg)
        records: list[dict[str, Any]] = []
        done_ids: set[str] = set()
        if args.resume and out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                prev = json.loads(line)
                if prev.get("status") != "failed":
                    records.append(prev)
                    done_ids.add(prev["id"])
            if done_ids:
                logger.info("断点续跑：已跳过 %d 道已完成题目", len(done_ids))
        eval_sid = f"eval_{uuid.uuid4().hex[:8]}"
        sem = asyncio.Semaphore(max(1, int(args.concurrency)))
        write_lock = asyncio.Lock()
        try:
            mode = "a" if (args.resume and done_ids) else "w"
            with out_jsonl.open(mode, encoding="utf-8") as stream:
                async def eval_one(idx: int, case: dict[str, Any]) -> None:
                    logger.info("[%d/%d] %s (%s) | %s", idx, len(cases), case["id"], case.get("category"), case["question"][:45])
                    opts = {"model": args.model, "thinking": args.thinking, "web_search": args.web_search}
                    req_id = f"{run_name}_{case['id']}"
                    try:
                        with (
                            mock_tool_fixtures(case),
                            trace_agent_run(
                                question=case["question"],
                                session_id=eval_sid,
                                request_id=req_id,
                                options=opts,
                                settings=cfg if args.langfuse else None,
                            ) as observer,
                        ):
                            result = await container.agent_runtime.answer(
                                eval_sid,
                                case["question"],
                                options=opts,
                                on_event=observer.wrap_event_sink(),
                                request_id=req_id,
                                persist=False,
                                history=case.get("history"),
                            )
                            observer.finish(result)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("样本 %s 执行失败", case["id"])
                        result = {"answer": "", "status": "failed", "validation": "failed", "error": str(exc), "tool_calls": [], "evidence": [], "citations": [], "context_stats": {}}

                    rule_res = evaluate_business_rules(case, result)
                    scores = rule_res.to_scores()

                    skip_ragas = (
                        case.get("expected_status") == "insufficient"
                        or case.get("expected_behavior") in _SKIP_RAGAS_BEHAVIORS
                    )
                    if ragas_scorer is not None and not skip_ragas:
                        contexts = [str(e.get("text") or "") for e in (result.get("evidence") or ()) if e.get("text")]
                        ragas_scores = await ragas_scorer.score_one(
                            question=case["question"],
                            answer=str(result.get("answer") or ""),
                            contexts=contexts,
                            reference=str(case.get("reference") or ""),
                        )
                        scores.update(ragas_scores)

                    if args.langfuse:
                        trace_id = (result.get("context_stats") or {}).get("trace_id")
                        report_scores(trace_id, scores, comment="; ".join(rule_res.notes), settings=base_settings)

                    record = {
                        "id": case["id"],
                        "category": case.get("category"),
                        "question": case["question"],
                        "answer": result.get("answer", ""),
                        "status": result.get("status"),
                        "validation": result.get("validation"),
                        "validation_errors": result.get("validation_errors"),
                        "route": result.get("route"),
                        "tools_used": [c.get("tool") for c in (result.get("tool_calls") or ()) if c.get("tool")],
                        "rule_eval": {"overall_pass": rule_res.overall_pass, "notes": rule_res.notes},
                        "scores": scores,
                        "context_stats": result.get("context_stats") or {},
                    }
                    async with write_lock:
                        records.append(record)
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                    logger.info("  -> [%s] pass=%s | scores=%s", case["id"], rule_res.overall_pass, scores)

                pending = [(i, c) for i, c in enumerate(cases, 1) if c["id"] not in done_ids]
                # mode=mock 涉及全局工具打桩，始终串行执行；其余模式支持按 --concurrency 并发加速
                live_pending = [(i, c) for i, c in pending if not (c.get("mode") == "mock" and c.get("fixtures"))]
                mock_pending = [(i, c) for i, c in pending if c.get("mode") == "mock" and c.get("fixtures")]

                async def run_limited(i: int, c: dict[str, Any]) -> None:
                    async with sem:
                        await eval_one(i, c)

                if args.concurrency > 1 and live_pending:
                    await asyncio.gather(*(run_limited(i, c) for i, c in live_pending))
                else:
                    for i, c in live_pending:
                        await eval_one(i, c)
                for i, c in mock_pending:
                    await eval_one(i, c)
        finally:
            await container.aclose()
        return records

    try:
        if args.external_server:
            records = await execute_with(base_settings)
        else:
            with embedded_mcp_server(base_settings) as local_cfg:
                records = await execute_with(local_cfg)
    finally:
        if ragas_scorer is not None:
            ragas_scorer.close()

    flush_traces()
    summary = aggregate_summary(records, run_name=run_name, strategy=args.strategy)
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ 评测汇总 ================")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"逐题明细：{out_jsonl}\n汇总报告：{out_summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--category", nargs="+", help="按分类筛选，如 regulation_qa scenario_qa comparison ais_tool weather_tool multi_tool dialogue_recovery refusal")
    parser.add_argument("--mode", nargs="+", choices=["evidence", "live", "direct", "mock"], help="按评测模式筛选")
    parser.add_argument("--ids", nargs="+", help="按题目 ID 筛选，如 reg_01 ais_01")
    parser.add_argument("--limit", type=int, help="仅运行前 N 题")
    parser.add_argument("--strategy", choices=["hybrid", "dense", "lexical"], default="hybrid")
    parser.add_argument("--model", default="", help="指定被测模型（空字符串表示默认模型）")
    parser.add_argument("--thinking", action="store_true", help="启用深度思考模式")
    parser.add_argument("--web-search", action="store_true", help="允许联网搜索（默认离线评测关闭联网）")
    parser.add_argument("--ragas", action="store_true", help="启用 Ragas 0.4 通用 RAG 指标打分")
    parser.add_argument("--judge-model", default="", help="Ragas 裁判模型（默认使用 FAST_MODEL）")
    parser.add_argument("--no-relevancy", action="store_true", help="跳过需要本地 BGE 向量模型的 AnswerRelevancy")
    parser.add_argument("--langfuse", action="store_true", help="将各项评分回传到 Langfuse Trace")
    parser.add_argument("--sync-dataset", action="store_true", help="同时将评测集同步到 Langfuse Dataset")
    parser.add_argument("--dataset-name", default="maritime-rag-eval")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--concurrency", type=int, default=1, help="非 mock 评测题并发数（建议 3~5 可提速 4 倍）")
    parser.add_argument("--resume", action="store_true", help="断点续跑：跳过已有输出文件中已成功完成的题目")
    parser.add_argument("--external-server", action="store_true", help="复用已运行的后端 MCP 服务，不自动启动临时端口")
    args = parser.parse_args()

    configure_logging()
    asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    main()
