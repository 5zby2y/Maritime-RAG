"""PostgreSQL connection, schema inspection, and initialization."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.settings import BACKEND_ROOT, ENV_FILE, read_settings

SCHEMA = "maritime_rag_v2_lite"
SCHEMA_SQL = BACKEND_ROOT / "migrations" / "001_initial.sql"
BUSINESS_TABLES = (
    "documents",
    "document_versions",
    "document_aliases",
    "document_assets",
    "chunks",
    "embedding_models",
    "embedding_runs",
    "chunk_embeddings",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)
    connect_timeout: int = 10

    @classmethod
    def load(cls, env_file: str | Path | None = None) -> DatabaseConfig:
        config = read_settings(Path(env_file) if env_file is not None else ENV_FILE)
        missing = [k for k in ("DB_HOST", "DB_NAME", "DB_USER") if not config.get(k)]
        if missing:
            raise ValueError("数据库配置缺少：" + ", ".join(missing))
        try:
            port = int(config.get("DB_PORT", "5432"))
        except ValueError as exc:
            raise ValueError("DB_PORT 必须是整数") from exc
        if not 1 <= port <= 65535:
            raise ValueError("DB_PORT 超出有效范围")
        return cls(
            config["DB_HOST"],
            port,
            config["DB_NAME"],
            config["DB_USER"],
            config.get("DB_PASSWORD", ""),
        )

    def connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("缺少 psycopg 依赖，请先安装 psycopg") from exc
        return psycopg.connect(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            connect_timeout=self.connect_timeout,
            application_name="maritime-rag",
        )


def inspect_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Inspect tables, pgvector, and retrieval indexes without modifying data."""
    config = config or DatabaseConfig.load()
    with config.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        cursor.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        version = cursor.fetchone()
        cursor.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname=%s ORDER BY tablename",
            (SCHEMA,),
        )
        tables = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname=%s ORDER BY indexname",
            (SCHEMA,),
        )
        indexes = [row[0] for row in cursor.fetchall()]
        cursor.execute(
            """SELECT format_type(a.atttypid,a.atttypmod)
            FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
            JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname=%s AND c.relname='chunk_embeddings'
              AND a.attname='embedding' AND NOT a.attisdropped""",
            (SCHEMA,),
        )
        vector_type = cursor.fetchone()
        cursor.execute(
            """SELECT generation_expression FROM information_schema.columns
            WHERE table_schema=%s AND table_name='chunks' AND column_name='search_tsv'""",
            (SCHEMA,),
        )
        tsv_col = cursor.fetchone()

    has_lexical = tsv_col is not None
    lexical_cjk_ready = bool(tsv_col and tsv_col[0] and "fts_tokenize" in str(tsv_col[0]))
    missing = sorted(set(BUSINESS_TABLES) - set(tables))
    unexpected = sorted(set(tables) - set(BUSINESS_TABLES))
    ready = (
        not missing
        and not unexpected
        and version is not None
        and vector_type is not None
        and vector_type[0] == "vector(1024)"
        and has_lexical
        and "chunks_search_tsv_gin_idx" in indexes
        and "chunk_embeddings_hnsw_idx" in indexes
    )
    return {
        "tables": tables,
        "missing_tables": missing,
        "unexpected_tables": unexpected,
        "indexes": indexes,
        "vector_extension": version[0] if version else None,
        "embedding_type": vector_type[0] if vector_type else None,
        "lexical_ready": has_lexical and "chunks_search_tsv_gin_idx" in indexes,
        "lexical_cjk_ready": lexical_cjk_ready,
        "ready": ready,
    }


def initialize_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Initialize a fresh database schema from migrations/001_initial.sql."""
    config = config or DatabaseConfig.load()
    if not SCHEMA_SQL.is_file():
        raise FileNotFoundError(f"找不到建表 SQL：{SCHEMA_SQL}")
    with config.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT pg_advisory_xact_lock(%s)", (7181945601,))
        cursor.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname=%s", (SCHEMA,)
        )
        existing = {row[0] for row in cursor.fetchall()}
        if existing:
            if existing != set(BUSINESS_TABLES):
                raise RuntimeError(
                    "Schema 已存在旧表或部分表；请使用全新的空数据库，而不是混合初始化"
                )
        else:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(SCHEMA_SQL.read_text(encoding="utf-8"), prepare=False)
            logger.info("已建立 V2-Lite 的 8 张业务表")
    result = inspect_database(config)
    if not result["ready"]:
        raise RuntimeError("V2-Lite 数据库结构检查失败；请运行 database --check")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--init", action="store_true", help="初始化空数据库（默认）")
    action.add_argument("--check", action="store_true", help="仅检查，不创建任何内容")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        config = DatabaseConfig.load(args.env_file)
        result = inspect_database(config) if args.check else initialize_database(config)
        logger.info("表：%s", ", ".join(result["tables"]) or "(空)")
        logger.info(
            "pgvector：%s | 向量列：%s | FTS：%s | ready：%s",
            result["vector_extension"],
            result["embedding_type"],
            result["lexical_ready"],
            result["ready"],
        )
        if not result["ready"]:
            raise RuntimeError(
                f"缺失表：{result['missing_tables']}；意外表：{result['unexpected_tables']}"
            )
    except (ValueError, RuntimeError) as exc:
        logger.error("数据库操作失败：%s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
