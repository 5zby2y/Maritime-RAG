"""Initialize/check the fresh V2-Lite PostgreSQL knowledge base.

python src/run.py database --init    # Create 8 tables, once per new database.
python src/run.py database --check   # Read-only schema verification.

No V1 migration or schema migration history is supported here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.paths import PROJECT_ROOT
from src.core.settings import read_env

SCHEMA = "maritime_rag_v2_lite"
SCHEMA_SQL = PROJECT_ROOT / "sql" / "v2_lite" / "schema.sql"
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
    def load(cls, env_file: str | Path | None = None) -> "DatabaseConfig":
        config = read_env(Path(env_file) if env_file is not None else PROJECT_ROOT / ".env")
        for key in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"):
            if key in os.environ:
                config[key] = os.environ[key]
        missing = [key for key in ("DB_HOST", "DB_NAME", "DB_USER") if not config.get(key)]
        if missing:
            raise ValueError("数据库配置缺少：" + ", ".join(missing))
        try:
            port = int(config.get("DB_PORT", "5432"))
        except ValueError as exc:
            raise ValueError("DB_PORT 必须是整数") from exc
        if not 1 <= port <= 65535:
            raise ValueError("DB_PORT 超出有效范围")
        return cls(
            config["DB_HOST"], port, config["DB_NAME"], config["DB_USER"],
            config.get("DB_PASSWORD", ""),
        )

    def connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("缺少 psycopg：请先安装 requirements.txt") from exc
        return psycopg.connect(
            host=self.host, port=self.port, dbname=self.dbname,
            user=self.user, password=self.password,
            connect_timeout=self.connect_timeout, application_name="maritime-rag",
        )


def inspect_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Inspect tables, pgvector and two retrieval indexes without changing data."""
    config = config or DatabaseConfig.load()
    with config.connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SET TRANSACTION READ ONLY")
            cursor.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            version = cursor.fetchone()
            cursor.execute("SELECT tablename FROM pg_tables WHERE schemaname=%s ORDER BY tablename", (SCHEMA,))
            tables = [row[0] for row in cursor.fetchall()]
            cursor.execute("SELECT indexname FROM pg_indexes WHERE schemaname=%s ORDER BY indexname", (SCHEMA,))
            indexes = [row[0] for row in cursor.fetchall()]
            cursor.execute("""SELECT format_type(a.atttypid,a.atttypmod)
                FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
                JOIN pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname=%s AND c.relname='chunk_embeddings'
                  AND a.attname='embedding' AND NOT a.attisdropped""", (SCHEMA,))
            vector_type = cursor.fetchone()
            cursor.execute("""SELECT 1 FROM information_schema.columns
                WHERE table_schema=%s AND table_name='chunks' AND column_name='search_tsv'""", (SCHEMA,))
            has_lexical_column = cursor.fetchone() is not None
    missing = sorted(set(BUSINESS_TABLES) - set(tables))
    unexpected = sorted(set(tables) - set(BUSINESS_TABLES))
    ready = (
        not missing and not unexpected and version is not None
        and vector_type is not None and vector_type[0] == "vector(1024)"
        and has_lexical_column and "chunks_search_tsv_gin_idx" in indexes
        and "chunk_embeddings_hnsw_idx" in indexes
    )
    return {
        "tables": tables, "missing_tables": missing,
        "unexpected_tables": unexpected, "indexes": indexes,
        "vector_extension": version[0] if version else None,
        "embedding_type": vector_type[0] if vector_type else None,
        "lexical_ready": has_lexical_column and "chunks_search_tsv_gin_idx" in indexes,
        "ready": ready,
    }


def initialize_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """Initialize one fresh database; don't alter partially initialized schemas."""
    config = config or DatabaseConfig.load()
    if not SCHEMA_SQL.is_file():
        raise FileNotFoundError(f"找不到建表 SQL：{SCHEMA_SQL}")
    with config.connect() as connection:
        with connection.cursor() as cursor:
            # Protect against two initializers racing to create the same tables.
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", (7181945601,))
            cursor.execute("SELECT tablename FROM pg_tables WHERE schemaname=%s", (SCHEMA,))
            existing = {row[0] for row in cursor.fetchall()}
            if existing:
                if existing != set(BUSINESS_TABLES):
                    raise RuntimeError("Schema 已存在旧表或部分表；请使用全新的空数据库，而不是混合初始化")
            else:
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cursor.execute(SCHEMA_SQL.read_text(encoding="utf-8"), prepare=False)
                logger.info("已建立 V2-Lite 的 8 张业务表（无迁移记录表）")
    result = inspect_database(config)
    if not result["ready"]:
        raise RuntimeError("V2-Lite 数据库结构检查失败；请运行 database --check")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--init", action="store_true", help="初始化空数据库（默认）")
    action.add_argument("--check", action="store_true", help="仅检查，不创建任何内容")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        config = DatabaseConfig.load(args.env_file)
        result = inspect_database(config) if args.check else initialize_database(config)
        logger.info("表：%s", ", ".join(result["tables"]) or "(空)")
        logger.info("pgvector：%s | 向量列：%s | FTS：%s | ready：%s",
                    result["vector_extension"], result["embedding_type"],
                    result["lexical_ready"], result["ready"])
        if not result["ready"]:
            raise RuntimeError(f"缺失表：{result['missing_tables']}；意外表：{result['unexpected_tables']}")
    except Exception as exc:
        # DB driver errors can contain connection strings; never print raw errors.
        logger.error("数据库操作失败：%s", type(exc).__name__)
        if isinstance(exc, (ValueError, RuntimeError)):
            logger.error("%s", exc)
        else:
            logger.error("检查连接、权限、pgvector 和 sql/v2_lite/schema.sql")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
