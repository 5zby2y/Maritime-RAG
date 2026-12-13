"""Unified command-line entry point for the Maritime-RAG pipeline."""

import argparse
import importlib
import sys

COMMANDS = {
    "ingest": (".ingestion.pipeline", "解析、切块、向量化；--publish 时入库"),
    "parse": (".ingestion.parser", "解析PDF为Markdown及来源JSON"),
    "chunk": (".ingestion.chunker", "结构化切块"),
    "embed": (".ingestion.embedder", "向量化并发布完整批次"),
    "import": (".ingestion.indexer", "导入已发布的向量批次"),
    "database": (".database.postgres", "初始化或检查 V2-Lite 数据库"),
    "catalog-sync": (
        ".database.documents",
        "更新文档版本、别名与状态（--execute）",
    ),
    "serve": (".main", "启动 FastAPI 后端服务"),
}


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
