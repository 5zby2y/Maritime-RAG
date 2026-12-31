"""Maritime-RAG 统一命令行入口（解析、切块、向量化、入库、目录同步与 Web 服务）。"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from .config.logging import configure_logging
from .config.settings import ENV_FILE

logger = logging.getLogger(__name__)

COMMANDS: dict[str, tuple[str, str, str]] = {
    "ingest": (".ingestion.pipeline", "main", "解析、切块、向量化；--publish 时入库"),
    "parse": (".ingestion.pdf_parser", "main", "解析 PDF 为 Markdown 及来源 JSON"),
    "chunk": (".ingestion.chunker", "main", "结构化切块"),
    "embed": (".ingestion.indexer", "embed_main", "向量化并发布完整批次"),
    "import": (".ingestion.indexer", "import_main", "导入已发布的向量批次"),
    "database": (".repository.postgres_repo", "main", "初始化或检查 PostgreSQL 知识库"),
    "chart": (".repository.chart_repo", "main", "构建或检查 IHO S-100 电子海图空间索引（OpenS100-skia）"),
    "catalog-sync": (
        ".cli",
        "catalog_sync_main",
        "更新文档版本、别名与状态（--execute）",
    ),
    "serve": (".main", "main", "启动 FastAPI 后端服务"),
}


def catalog_sync_main() -> None:
    """CLI 子命令入口：预览或执行文档目录元数据同步。"""
    from .repository.postgres_repo import DatabaseConfig, sync_catalog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    args = parser.parse_args()
    configure_logging()
    logger.info(
        "目录同步：%s",
        sync_catalog(execute=args.execute, config=DatabaseConfig.load(args.env_file)),
    )
    if not args.execute:
        logger.warning("本次仅预览；追加 --execute 才更新")


def main(argv: Sequence[str] | None = None) -> object:
    parser = argparse.ArgumentParser(
        description="Maritime-RAG：解析 -> 切块 -> 向量化 -> 入库 -> 检索 -> 问答",
        epilog="各命令后加 --help 查看具体参数。",
    )
    parser.add_argument(
        "command",
        choices=COMMANDS,
        help="；".join(f"{key}: {desc}" for key, (_, _, desc) in COMMANDS.items()),
    )
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        parser.print_help()
        return None
    selected = parser.parse_args([arguments[0]]).command
    module_name, handler_name, _ = COMMANDS[selected]
    original_argv = sys.argv
    try:
        sys.argv = [f"{original_argv[0]} {selected}", *arguments[1:]]
        module = importlib.import_module(module_name, package=__package__)
        return getattr(module, handler_name)()
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
