"""One command entry point for the Maritime-RAG pipeline."""

import argparse
import importlib
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COMMANDS = {
    "parse": ("src.ingestion.pdf_parser", "解析PDF为Markdown及来源JSON"),
    "chunk": ("src.ingestion.document_chunker", "结构化切块"),
    "embed": ("src.ingestion.embeddings", "向量化并发布完整批次"),
    "import": ("src.storage.import_vectors", "导入已发布的向量批次"),
    "database": ("src.storage.database", "初始化或检查 V2-Lite 数据库"),
    "catalog-sync": ("src.storage.catalog_sync", "更新文档版本、别名与状态（--execute）"),
    "search": ("src.rag.search", "返回检索证据"),
    "ask": ("src.cli.ask", "统一知识库、联网与工具问答"),
    "ask-local": ("src.rag.answer_generator", "仅知识库与模型知识问答"),
    "serve": ("src.api.app", "启动 FastAPI 后端服务"),
    "chat": ("src.api.app", "启动 FastAPI 后端（serve 的兼容入口）"),
}
ALIASES = {"agent": "ask"}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Maritime-RAG：解析 → 切块 → 向量化 → 入库 → 检索 → 问答",
        epilog="agent 是 ask 的兼容别名；各命令后加 --help 查看具体参数。",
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
    selected = parser.parse_args([ALIASES.get(arguments[0], arguments[0])]).command
    # The selected module owns its remaining arguments, including --help.
    original_argv = sys.argv
    try:
        sys.argv = [f"{original_argv[0]} {selected}", *arguments[1:]]
        module = importlib.import_module(COMMANDS[selected][0])
        return module.main()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
