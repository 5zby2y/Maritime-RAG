"""Unified command-line entry point for the Maritime-RAG pipeline."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
from typing import Any

COMMANDS = {
    "ingest": (".graphs.ingestion.graph", "解析、切块、向量化；--publish 时入库"),
    "parse": (".domain.ingestion.parser", "解析PDF为Markdown及来源JSON"),
    "chunk": (".domain.ingestion.chunker", "结构化切块"),
    "embed": (".domain.ingestion.embedder", "向量化并发布完整批次"),
    "import": (".domain.ingestion.indexer", "导入已发布的向量批次"),
    "database": (".infra.db", "初始化或检查 V2-Lite 数据库"),
    "catalog-sync": (
        ".services.knowledge_service",
        "更新文档版本、别名与状态（--execute）",
    ),
    "serve": (".main", "启动 FastAPI 后端服务"),
    "eval": (None, "运行离线质量评测套件与门禁校验（--json）"),
}


def _serialize_eval_result(result: Any) -> tuple[dict[str, Any], bool]:
    if hasattr(result, "to_dict") and callable(result.to_dict):
        payload = dict(result.to_dict())
    elif isinstance(result, dict):
        payload = dict(result)
    elif dataclasses.is_dataclass(result) and not isinstance(result, type):
        payload = dataclasses.asdict(result)
    else:
        payload = {"result": str(result)}

    passed: bool
    if hasattr(result, "passed") and isinstance(result.passed, bool):
        passed = result.passed
    elif hasattr(result, "gate_passed") and isinstance(result.gate_passed, bool):
        passed = result.gate_passed
    elif isinstance(payload.get("passed"), bool):
        passed = bool(payload["passed"])
    elif isinstance(payload.get("gate_passed"), bool):
        passed = bool(payload["gate_passed"])
    else:
        passed = True
    return payload, passed


def _run_eval_command(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="maritime-rag eval",
        description="运行离线质量评测套件并输出门禁结果",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出完整评测结果",
    )
    args = parser.parse_args(argv)

    # Lazy import avoids cross-module import contention during parallel builds.
    try:
        from .observability.evaluation import run_evaluation_suite
    except ImportError as exc:
        raise RuntimeError(
            "未找到评测模块 backend.app.observability.evaluation，请确认该模块已就绪"
        ) from exc

    result = run_evaluation_suite()
    payload, passed = _serialize_eval_result(result)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        status_label = "PASSED" if passed else "FAILED"
        print(f"Evaluation Gate: {status_label}")
        summary = payload.get("summary") or payload.get("metrics") or {}
        if isinstance(summary, dict) and summary:
            for key, value in summary.items():
                print(f"  - {key}: {value}")
        else:
            for key, value in payload.items():
                if key not in ("cases", "results", "details"):
                    print(f"  - {key}: {value}")

    if not passed:
        raise SystemExit(1)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Maritime-RAG：解析 → 切块 → 向量化 → 入库 → 检索 → 问答",
        epilog="各命令后加 --help 查看具体参数。",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="；".join(f"{key}: {value[1]}" for key, value in COMMANDS.items()),
    )
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        parser.print_help()
        return
    selected = parser.parse_args([arguments[0]]).command
    if selected == "eval":
        return _run_eval_command(arguments[1:])
    original_argv = sys.argv
    try:
        sys.argv = [f"{original_argv[0]} {selected}", *arguments[1:]]
        module = importlib.import_module(COMMANDS[selected][0], package=__package__)
        handler = "catalog_sync_main" if selected == "catalog-sync" else "main"
        return getattr(module, handler)()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
