"""Register document versions and synchronize catalog metadata and aliases."""

from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from psycopg.types.json import Jsonb

from ..core.config import CONFIG_DIR, ENV_FILE
from .postgres import SCHEMA, DatabaseConfig, inspect_database

logger = logging.getLogger(__name__)


ALIAS_TYPES = {"official", "short", "identifier", "translation", "filename", "other"}


STATUSES = {"unknown", "current", "superseded", "withdrawn"}


REVIEWS = {"approved", "pending", "rejected"}


def lock_catalog(cursor) -> None:
    """Serialize catalog sync and vector import for the duration of the transaction."""
    cursor.execute("SELECT pg_advisory_xact_lock(%s)", (7181945602,))


def normalize_alias(value: str) -> str:
    """Same punctuation-agnostic normalization as search.normalize_document_name()."""
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"[\W_]+", "", re.sub(r"\.pdf$", "", normalized, flags=re.IGNORECASE))


def read_catalog(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else CONFIG_DIR / "document_catalog.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    versions = data.get("versions", {}) if isinstance(data, dict) else None
    if versions is None or not isinstance(versions, dict):
        raise ValueError("document_catalog.json 必须是带 versions 对象的 JSON")
    return versions


def _details(raw: dict, overrides: dict) -> dict:
    source_file = raw["source_file"]
    key = str(overrides.get("catalog_key") or "source:" + raw["document_id"]).strip()
    if not key:
        raise ValueError("catalog_key 不能为空")
    canonical_title = str(
        overrides.get("canonical_title") or raw.get("title") or Path(source_file).stem
    ).strip()
    if not canonical_title:
        raise ValueError("canonical_title 不能为空")
    status = overrides.get("publication_status", "unknown")
    if status not in STATUSES:
        raise ValueError("publication_status 非法")
    aliases = overrides.get("aliases") or []
    is_web = bool((raw.get("metadata") or {}).get("source_url"))
    source_type = (
        "webpage"
        if is_web
        else ("pdf" if source_file.lower().endswith(".pdf") else "text")
    )
    return {
        "document_id": str(uuid5(NAMESPACE_URL, "maritime-rag-document:" + key)),
        "catalog_key": key,
        "canonical_title": canonical_title,
        "authority": overrides.get("authority"),
        "source_type": source_type,
        "publication_status": status,
        "version_label": overrides.get("version_label") or raw.get("document_version"),
        "language": overrides.get("language") or "und",
        "published_on": overrides.get("published_on"),
        "effective_from": overrides.get("effective_from"),
        "effective_until": overrides.get("effective_until"),
        "aliases": aliases,
    }


def _aliases(raw: dict, details: dict) -> list[dict]:
    entries = [
        {
            "alias": details["canonical_title"],
            "alias_type": "official",
            "source": "catalog",
        },
        {"alias": raw["source_file"], "alias_type": "filename", "source": "import"},
    ]
    if raw.get("title"):
        entries.append(
            {"alias": raw["title"], "alias_type": "other", "source": "import"}
        )
    for item in details["aliases"]:
        entry = {"alias": item} if isinstance(item, str) else item
        entries.append(
            {
                "alias": entry.get("alias"),
                "alias_type": entry.get("alias_type", "other"),
                "source": entry.get("source", "catalog"),
                "language": entry.get("language", "und"),
                "review_status": entry.get("review_status", "approved"),
            }
        )
    seen = set()
    result = []
    for entry in entries:
        value = entry.get("alias") or ""
        normalized = normalize_alias(value)
        if not normalized:
            raise ValueError("别名不能为空")
        if entry.get("alias_type") not in ALIAS_TYPES:
            raise ValueError(f"未知别名类型：{entry.get('alias_type')}")
        if entry.get("review_status", "approved") not in REVIEWS:
            raise ValueError("review_status 非法")
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append(
            {
                "alias": value,
                "normalized_alias": normalized,
                "alias_type": entry["alias_type"],
                "source": entry.get("source", "catalog"),
                "language": entry.get("language", "und"),
                "review_status": entry.get("review_status", "approved"),
            }
        )
    return result


def _ensure_document(cursor, details: dict) -> None:
    cursor.execute(
        f"""INSERT INTO {SCHEMA}.documents
        (document_id,catalog_key,canonical_title,source_type,authority,metadata)
        VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (catalog_key) DO NOTHING""",
        (
            details["document_id"],
            details["catalog_key"],
            details["canonical_title"],
            details["source_type"],
            details["authority"],
            Jsonb({}),
        ),
    )
    cursor.execute(
        f"SELECT document_id::text FROM {SCHEMA}.documents WHERE catalog_key=%s",
        (details["catalog_key"],),
    )
    found = cursor.fetchone()
    if not found or found[0] != details["document_id"]:
        raise RuntimeError("目录主键身份不一致；没有合并文档")


def _attach_version(cursor, raw: dict, details: dict, *, allow_relink: bool) -> None:
    version_id = raw["document_id"]
    cursor.execute(
        f"""INSERT INTO {SCHEMA}.document_versions
        (version_id,document_id,source_file,source_pdf,source_json,markdown_path,
         source_sha256,title_snapshot,author,version_label,language,page_count,
         parser_version,published_on,effective_from,effective_until,publication_status,metadata)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (version_id) DO NOTHING""",
        (
            version_id,
            details["document_id"],
            raw["source_file"],
            raw.get("source_pdf"),
            raw.get("source_json"),
            raw.get("markdown_path"),
            raw.get("source_sha256"),
            raw.get("title") or "",
            raw.get("author") or "",
            details["version_label"],
            details["language"],
            raw.get("page_count"),
            raw.get("parser_version"),
            details["published_on"],
            details["effective_from"],
            details["effective_until"],
            details["publication_status"],
            Jsonb(raw.get("metadata") or {}),
        ),
    )
    cursor.execute(
        f"SELECT document_id::text,source_file,source_sha256 FROM {SCHEMA}.document_versions WHERE version_id=%s",
        (version_id,),
    )
    existing = cursor.fetchone()
    if existing != (
        details["document_id"],
        raw["source_file"],
        raw.get("source_sha256"),
    ):
        if (
            not existing
            or not allow_relink
            or existing[1:]
            != (
                raw["source_file"],
                raw.get("source_sha256"),
            )
        ):
            raise RuntimeError(
                f"版本 ID {version_id} 对应不同逻辑文档或文件，导入已回滚"
            )
        # Only an explicit catalog-sync action may re-link an existing edition.
        cursor.execute(
            f"UPDATE {SCHEMA}.document_versions SET document_id=%s,updated_at=now() WHERE version_id=%s",
            (details["document_id"], version_id),
        )


def _sync_version(cursor, version_id: str, details: dict, override: dict) -> None:
    cursor.execute(
        f"""UPDATE {SCHEMA}.document_versions
        SET version_label=%s,language=%s,published_on=%s,effective_from=%s,
            effective_until=%s,publication_status=%s,updated_at=now()
        WHERE version_id=%s""",
        (
            details["version_label"],
            details["language"],
            details["published_on"],
            details["effective_from"],
            details["effective_until"],
            details["publication_status"],
            version_id,
        ),
    )
    # Explicit catalog updates may also correct the logical publication title.
    if "canonical_title" in override or "authority" in override:
        cursor.execute(
            f"""UPDATE {SCHEMA}.documents SET canonical_title=%s,authority=%s,updated_at=now()
            WHERE document_id=%s""",
            (
                details["canonical_title"],
                details["authority"],
                details["document_id"],
            ),
        )


def _upsert_aliases(cursor, raw: dict, details: dict) -> None:
    for alias in _aliases(raw, details):
        cursor.execute(
            f"""INSERT INTO {SCHEMA}.document_aliases
            (document_id,alias,normalized_alias,alias_type,language,source,review_status)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (document_id,normalized_alias) DO UPDATE SET
                alias=EXCLUDED.alias,alias_type=EXCLUDED.alias_type,
                language=EXCLUDED.language,source=EXCLUDED.source,
                review_status=EXCLUDED.review_status
            WHERE EXCLUDED.source IN ('catalog','manual')""",
            (
                details["document_id"],
                alias["alias"],
                alias["normalized_alias"],
                alias["alias_type"],
                alias["language"],
                alias["source"],
                alias["review_status"],
            ),
        )


def register_version(
    cursor, raw: dict, catalog: dict, *, allow_relink: bool = False
) -> dict:
    """Idempotently attach a source edition to a logical document, preserving IDs."""
    version_id = raw["document_id"]
    override = catalog.get(version_id) or {}
    details = _details(raw, override)
    _ensure_document(cursor, details)
    _attach_version(cursor, raw, details, allow_relink=allow_relink)
    if allow_relink:
        _sync_version(cursor, version_id, details, override)
    _upsert_aliases(cursor, raw, details)
    return details


def sync(*, execute: bool = False, config: DatabaseConfig | None = None) -> dict:
    config = config or DatabaseConfig.load()
    if not inspect_database(config)["ready"]:
        raise RuntimeError("请先初始化 V2-Lite 数据库")
    catalog = read_catalog()
    with config.connect() as conn, conn.cursor() as cur:
        if execute:
            lock_catalog(cur)
        cur.execute(
            "SELECT version_id,source_file,source_sha256,title_snapshot,author,"
            "version_label,language,page_count,parser_version,source_pdf,"
            "source_json,markdown_path,published_on,effective_from,effective_until,"
            "publication_status,v.metadata,d.catalog_key "
            "FROM maritime_rag_v2_lite.document_versions v "
            "JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id"
        )
        names = [desc.name for desc in cur.description]
        rows = [dict(zip(names, row)) for row in cur.fetchall()]
        known = {row["version_id"] for row in rows}
        missing = sorted(set(catalog) - known)
        if missing:
            raise ValueError("目录中存在未入库的版本 ID：" + ", ".join(missing[:5]))
        targeted = [r for r in rows if r["version_id"] in catalog]
        if not execute:
            conn.rollback()
            return {
                "versions_to_sync": len(targeted),
                "total_versions": len(rows),
                "changed": False,
            }
        for item in targeted:
            raw = {
                **item,
                "document_id": item["version_id"],
                "title": item["title_snapshot"],
                "document_version": item["version_label"],
            }
            override = dict(catalog[raw["document_id"]])
            override.setdefault("catalog_key", item["catalog_key"])
            for field in (
                "publication_status",
                "language",
                "version_label",
                "published_on",
                "effective_from",
                "effective_until",
            ):
                override.setdefault(field, item.get(field))
            register_version(
                cur, raw, {raw["document_id"]: override}, allow_relink=True
            )
    return {
        "versions_to_sync": len(targeted),
        "total_versions": len(rows),
        "changed": True,
    }


def describe_knowledge_base() -> dict:
    return {"id": "default", "name": "Maritime knowledge", **inspect_database()}


def catalog_sync_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger.info(
        "目录同步：%s",
        sync(execute=args.execute, config=DatabaseConfig.load(args.env_file)),
    )
    if not args.execute:
        logger.warning("本次仅预览；追加 --execute 才更新")
