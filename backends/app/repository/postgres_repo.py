"""PostgreSQL 连接配置、V2-Lite 8 表检查/初始化与逻辑文档目录仓储。"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from ..config.settings import CONFIG_DIR, ENV_FILE, MIGRATIONS_DIR, Settings

logger = logging.getLogger(__name__)

SCHEMA = "knowledge"
SCHEMA_SQL = MIGRATIONS_DIR / "001_initial.sql"
BUSINESS_TABLES = (
    "documents", "document_versions", "document_aliases", "document_assets",
    "chunks", "embedding_models", "embedding_runs", "chunk_embeddings",
)

ALIAS_TYPES = {"official", "short", "identifier", "translation", "filename", "other"}
PUBLICATION_STATUSES = {"unknown", "current", "superseded", "withdrawn"}
REVIEW_STATUSES = {"approved", "pending", "rejected"}


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL 知识库连接参数。"""

    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)
    connect_timeout: int = 10

    @classmethod
    def from_settings(cls, settings: Settings, *, dbname: str | None = None) -> DatabaseConfig:
        target_db = dbname or settings.db_name
        missing = [k for k, v in (("DB_HOST", settings.db_host), ("DB_NAME", target_db), ("DB_USER", settings.db_user)) if not v]
        if missing:
            raise ValueError("数据库配置缺少：" + ", ".join(missing))
        return cls(
            host=settings.db_host,
            port=settings.db_port,
            dbname=target_db,
            user=settings.db_user,
            password=settings.db_password.get_secret_value(),
            connect_timeout=settings.db_connect_timeout,
        )

    @classmethod
    def load(cls, env_file: str | Path = ENV_FILE) -> DatabaseConfig:
        return cls.from_settings(Settings.load(env_file))

    def connect(self):
        import psycopg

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
    """只读检查 V2-Lite 业务表、pgvector 扩展与混合检索索引状态。"""
    config = config or DatabaseConfig.load()
    with config.connect() as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")
        cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
        version = cur.fetchone()
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname=%s ORDER BY tablename", (SCHEMA,))
        tables = [r[0] for r in cur.fetchall()]
        cur.execute("SELECT indexname FROM pg_indexes WHERE schemaname=%s ORDER BY indexname", (SCHEMA,))
        indexes = [r[0] for r in cur.fetchall()]
        cur.execute(
            "SELECT format_type(a.atttypid,a.atttypmod) FROM pg_attribute a "
            "JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace "
            "WHERE n.nspname=%s AND c.relname='chunk_embeddings' AND a.attname='embedding' AND NOT a.attisdropped",
            (SCHEMA,),
        )
        vector_type = cur.fetchone()
        cur.execute(
            "SELECT generation_expression FROM information_schema.columns "
            "WHERE table_schema=%s AND table_name='chunks' AND column_name='search_tsv'",
            (SCHEMA,),
        )
        tsv_col = cur.fetchone()

    missing = sorted(set(BUSINESS_TABLES) - set(tables))
    unexpected = sorted(set(tables) - set(BUSINESS_TABLES))
    lexical_ready = tsv_col is not None and "chunks_search_tsv_gin_idx" in indexes
    ready = (
        not missing
        and not unexpected
        and version is not None
        and vector_type is not None
        and vector_type[0] == "vector(1024)"
        and lexical_ready
        and "chunk_embeddings_hnsw_idx" in indexes
    )
    return {
        "tables": tables,
        "missing_tables": missing,
        "unexpected_tables": unexpected,
        "indexes": indexes,
        "vector_extension": version[0] if version else None,
        "embedding_type": vector_type[0] if vector_type else None,
        "lexical_ready": lexical_ready,
        "lexical_cjk_ready": bool(tsv_col and tsv_col[0] and "fts_tokenize" in str(tsv_col[0])),
        "ready": ready,
    }


def initialize_database(config: DatabaseConfig | None = None) -> dict[str, Any]:
    """基于 migrations/001_initial.sql 初始化空库 Schema（事务咨询锁防并发建表）。"""
    config = config or DatabaseConfig.load()
    if not SCHEMA_SQL.is_file():
        raise FileNotFoundError(f"找不到建表 SQL：{SCHEMA_SQL}")
    with config.connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (7181945601,))
        cur.execute("SELECT tablename FROM pg_tables WHERE schemaname=%s", (SCHEMA,))
        existing = {r[0] for r in cur.fetchall()}
        if existing:
            if existing != set(BUSINESS_TABLES):
                raise RuntimeError("Schema 已存在旧表或部分表；请使用全新的空数据库，而不是混合初始化")
        else:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(SCHEMA_SQL.read_text(encoding="utf-8"), prepare=False)
            logger.info("已建立 V2-Lite 的 8 张业务表")
    result = inspect_database(config)
    if not result["ready"]:
        raise RuntimeError("V2-Lite 数据库结构检查失败；请运行 database --check")
    return result


def read_catalog(path: str | Path = CONFIG_DIR / "document_catalog.json") -> dict[str, Any]:
    """读取可选的 document_catalog.json 人工覆盖目录。"""
    target = Path(path)
    if not target.is_file():
        return {}
    data = json.loads(target.read_text(encoding="utf-8-sig"))
    versions = data.get("versions", {}) if isinstance(data, dict) else None
    if not isinstance(versions, dict):
        raise ValueError("document_catalog.json 必须是带 versions 对象的 JSON")
    return versions


def _document_details(raw: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    source_file = raw["source_file"]
    key = str(overrides.get("catalog_key") or "source:" + raw["document_id"]).strip()
    title = str(overrides.get("canonical_title") or raw.get("title") or Path(source_file).stem).strip()
    status = overrides.get("publication_status", "unknown")
    if not key or not title:
        raise ValueError("catalog_key 和 canonical_title 不能为空")
    if status not in PUBLICATION_STATUSES:
        raise ValueError("publication_status 非法")
    is_web = bool((raw.get("metadata") or {}).get("source_url"))
    return {
        "document_id": str(uuid5(NAMESPACE_URL, "maritime-rag-document:" + key)),
        "catalog_key": key,
        "canonical_title": title,
        "authority": overrides.get("authority"),
        "source_type": "webpage" if is_web else ("pdf" if source_file.lower().endswith(".pdf") else "text"),
        "publication_status": status,
        "version_label": overrides.get("version_label") or raw.get("document_version"),
        "language": overrides.get("language") or "und",
        "published_on": overrides.get("published_on"),
        "effective_from": overrides.get("effective_from"),
        "effective_until": overrides.get("effective_until"),
        "aliases": overrides.get("aliases") or [],
    }


def _collect_aliases(raw: dict[str, Any], details: dict[str, Any]) -> list[dict[str, str]]:
    from ..rag.query_rewriter import normalize_document_name

    entries: list[dict[str, Any]] = [
        {"alias": details["canonical_title"], "alias_type": "official", "source": "catalog"},
        {"alias": raw["source_file"], "alias_type": "filename", "source": "import"},
        *([{"alias": raw["title"], "alias_type": "other", "source": "import"}] if raw.get("title") else []),
        *({"alias": item} if isinstance(item, str) else item for item in details["aliases"]),
    ]
    seen: set[str] = set()
    result: list[dict[str, str]] = []
    for entry in entries:
        value = entry.get("alias") or ""
        norm = normalize_document_name(value)
        atype = entry.get("alias_type", "other")
        review = entry.get("review_status", "approved")
        if not norm:
            raise ValueError("别名不能为空")
        if atype not in ALIAS_TYPES:
            raise ValueError(f"未知别名类型：{atype}")
        if review not in REVIEW_STATUSES:
            raise ValueError("review_status 非法")
        if norm in seen:
            continue
        seen.add(norm)
        result.append({
            "alias": value,
            "normalized_alias": norm,
            "alias_type": atype,
            "source": entry.get("source", "catalog"),
            "language": entry.get("language", "und"),
            "review_status": review,
        })
    return result


def register_version(
    cursor,
    raw: dict[str, Any],
    catalog: dict[str, Any],
    *,
    allow_relink: bool = False,
) -> dict[str, Any]:
    """幂等注册逻辑文档、版本记录与别名；仅显式 catalog-sync 时允许重挂逻辑文档 ID。"""
    from psycopg.types.json import Jsonb

    version_id = raw["document_id"]
    override = catalog.get(version_id) or {}
    details = _document_details(raw, override)

    cursor.execute(
        f"INSERT INTO {SCHEMA}.documents (document_id,catalog_key,canonical_title,source_type,authority,metadata) "
        "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (catalog_key) DO NOTHING",
        (details["document_id"], details["catalog_key"], details["canonical_title"], details["source_type"], details["authority"], Jsonb({})),
    )
    cursor.execute(
        f"""INSERT INTO {SCHEMA}.document_versions
        (version_id,document_id,source_file,source_pdf,source_json,markdown_path,source_sha256,
         title_snapshot,author,version_label,language,page_count,parser_version,published_on,
         effective_from,effective_until,publication_status,metadata)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (version_id) DO NOTHING""",
        (
            version_id, details["document_id"], raw["source_file"], raw.get("source_pdf"),
            raw.get("source_json"), raw.get("markdown_path"), raw.get("source_sha256"),
            raw.get("title") or "", raw.get("author") or "", details["version_label"],
            details["language"], raw.get("page_count"), raw.get("parser_version"),
            details["published_on"], details["effective_from"], details["effective_until"],
            details["publication_status"], Jsonb(raw.get("metadata") or {}),
        ),
    )
    cursor.execute(
        f"SELECT document_id::text,source_file,source_sha256 FROM {SCHEMA}.document_versions WHERE version_id=%s",
        (version_id,),
    )
    existing = cursor.fetchone()
    if existing != (details["document_id"], raw["source_file"], raw.get("source_sha256")):
        if not allow_relink or existing[1:] != (raw["source_file"], raw.get("source_sha256")):
            raise RuntimeError(f"版本 ID {version_id} 对应不同逻辑文档或文件，导入已回滚")
        cursor.execute(
            f"UPDATE {SCHEMA}.document_versions SET document_id=%s,updated_at=now() WHERE version_id=%s",
            (details["document_id"], version_id),
        )

    if allow_relink:
        cursor.execute(
            f"UPDATE {SCHEMA}.document_versions SET version_label=%s,language=%s,published_on=%s,"
            "effective_from=%s,effective_until=%s,publication_status=%s,updated_at=now() WHERE version_id=%s",
            (details["version_label"], details["language"], details["published_on"],
             details["effective_from"], details["effective_until"], details["publication_status"], version_id),
        )
        doc_cols = [col for col in ("canonical_title", "authority") if col in override]
        if doc_cols:
            set_sql = ", ".join(f"{col}=%s" for col in doc_cols)
            cursor.execute(
                f"UPDATE {SCHEMA}.documents SET {set_sql}, updated_at=now() WHERE document_id=%s",
                (*(details[col] for col in doc_cols), details["document_id"]),
            )

    for alias in _collect_aliases(raw, details):
        cursor.execute(
            f"""INSERT INTO {SCHEMA}.document_aliases
            (document_id,alias,normalized_alias,alias_type,language,source,review_status)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (document_id,normalized_alias) DO UPDATE SET
                alias=EXCLUDED.alias,alias_type=EXCLUDED.alias_type,language=EXCLUDED.language,
                source=EXCLUDED.source,review_status=EXCLUDED.review_status
            WHERE EXCLUDED.source IN ('catalog','manual')""",
            (details["document_id"], alias["alias"], alias["normalized_alias"],
             alias["alias_type"], alias["language"], alias["source"], alias["review_status"]),
        )
    return details


def sync_catalog(*, execute: bool = False, config: DatabaseConfig | None = None) -> dict[str, Any]:
    """根据 config/document_catalog.json 同步已入库文档版本的别名、逻辑归属与效力状态。"""
    cfg = config or DatabaseConfig.load()
    if not inspect_database(cfg)["ready"]:
        raise RuntimeError("请先初始化知识库数据库（knowledge 模式尚未就绪）")
    catalog = read_catalog()
    with cfg.connect() as conn, conn.cursor() as cur:
        if execute:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (7181945602,))
        cur.execute(
            f"""SELECT version_id,source_file,source_sha256,title_snapshot,author,version_label,
                language,page_count,parser_version,source_pdf,source_json,markdown_path,
                published_on,effective_from,effective_until,publication_status,v.metadata,
                d.catalog_key,d.canonical_title,d.authority
            FROM {SCHEMA}.document_versions v JOIN {SCHEMA}.documents d ON d.document_id=v.document_id"""
        )
        names = [d.name for d in cur.description]
        rows = [dict(zip(names, r, strict=True)) for r in cur.fetchall()]
        missing = sorted(set(catalog) - {r["version_id"] for r in rows})
        if missing:
            raise ValueError("目录中存在未入库的版本 ID：" + ", ".join(missing[:5]))
        targeted = [r for r in rows if r["version_id"] in catalog]
        if not execute:
            conn.rollback()
            return {"versions_to_sync": len(targeted), "total_versions": len(rows), "changed": False}
        for item in targeted:
            raw = {**item, "document_id": item["version_id"], "title": item["title_snapshot"], "document_version": item["version_label"]}
            override = dict(catalog[raw["document_id"]])
            for key in ("catalog_key", "publication_status", "language", "version_label", "published_on", "effective_from", "effective_until"):
                override.setdefault(key, item.get(key))
            register_version(cur, raw, {raw["document_id"]: override}, allow_relink=True)
    return {"versions_to_sync": len(targeted), "total_versions": len(rows), "changed": True}


def main() -> None:
    """CLI 入口：初始化或只读检查 PostgreSQL 知识库数据库。"""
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
            result["vector_extension"], result["embedding_type"], result["lexical_ready"], result["ready"],
        )
        if not result["ready"]:
            raise RuntimeError(f"缺失表：{result['missing_tables']}；意外表：{result['unexpected_tables']}")
    except (ValueError, RuntimeError) as exc:
        logger.error("数据库操作失败：%s", exc)
        raise SystemExit(1) from exc
