"""V2-Lite logical documents, immutable versions and reviewed aliases.

A new source version gets its OWN logical document unless an operator explicitly
links editions with the same catalog_key in config/document_catalog.json.
This prevents unsafe automatic merging of maritime statutes/regulations.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import unicodedata
from uuid import NAMESPACE_URL, uuid5

from psycopg.types.json import Jsonb
from src.core.paths import PROJECT_ROOT

SCHEMA = "maritime_rag_v2_lite"
ALIAS_TYPES = {"official", "short", "identifier", "translation", "filename", "other"}
STATUSES = {"unknown", "current", "superseded", "withdrawn"}
REVIEWS = {"approved", "pending", "rejected"}


def normalize_alias(value: str) -> str:
    """Same punctuation-agnostic normalization as rag/retrieval_fusion.py."""
    normalized = unicodedata.normalize("NFKC", value).casefold().strip()
    return re.sub(r"[\W_]+", "", re.sub(r"\.pdf$", "", normalized, flags=re.I))


def read_catalog(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else PROJECT_ROOT / "config/document_catalog.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("versions", {}), dict):
        raise ValueError("document_catalog.json 必须是带 versions 对象的 JSON")
    return data["versions"]


def _details(raw: dict, overrides: dict) -> dict:
    source_file = raw["source_file"]
    key = overrides.get("catalog_key") or "source:" + raw["document_id"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("catalog_key 必须是非空字符串")
    canonical_title = overrides.get("canonical_title") or raw.get("title") or Path(source_file).stem
    if not isinstance(canonical_title, str) or not canonical_title.strip():
        raise ValueError("canonical_title 不能为空")
    status = overrides.get("publication_status", "unknown")
    if status not in STATUSES:
        raise ValueError("publication_status 非法")
    aliases = overrides.get("aliases", [])
    if not isinstance(aliases, list):
        raise ValueError("aliases 必须是列表")
    is_web = bool((raw.get("metadata") or {}).get("source_url"))
    source_type = "webpage" if is_web else ("pdf" if source_file.lower().endswith(".pdf") else "text")
    return dict(
        document_id=str(uuid5(NAMESPACE_URL, "maritime-rag-document:" + key)),
        catalog_key=key,
        canonical_title=canonical_title.strip(),
        authority=overrides.get("authority"),
        source_type=source_type,
        publication_status=status,
        version_label=overrides.get("version_label") or raw.get("document_version"),
        language=overrides.get("language") or "und",
        published_on=overrides.get("published_on"),
        effective_from=overrides.get("effective_from"),
        effective_until=overrides.get("effective_until"),
        aliases=aliases,
    )


def _aliases(raw: dict, details: dict) -> list[dict]:
    entries = [
        dict(alias=details["canonical_title"], alias_type="official", source="catalog"),
        dict(alias=raw["source_file"], alias_type="filename", source="import"),
    ]
    if raw.get("title"):
        entries.append(dict(alias=raw["title"], alias_type="other", source="import"))
    for item in details["aliases"]:
        if isinstance(item, str):
            item = dict(alias=item)
        if not isinstance(item, dict):
            raise ValueError("aliases 的元素必须是字符串或对象")
        entries.append({
            "alias": item.get("alias"),
            "alias_type": item.get("alias_type", "other"),
            "source": item.get("source", "catalog"),
            "language": item.get("language", "und"),
            "review_status": item.get("review_status", "approved"),
        })
    seen = set()
    result = []
    for entry in entries:
        value = entry.get("alias")
        if not isinstance(value, str) or not normalize_alias(value):
            raise ValueError("别名不能为空")
        if entry.get("alias_type") not in ALIAS_TYPES:
            raise ValueError(f"未知别名类型：{entry.get('alias_type')}")
        if entry.get("review_status", "approved") not in REVIEWS:
            raise ValueError("review_status 非法")
        normalized = normalize_alias(value)
        if normalized in seen:
            continue
        seen.add(normalized)
        result.append({
            "alias": value,
            "normalized_alias": normalized,
            "alias_type": entry.get("alias_type"),
            "source": entry.get("source", "catalog"),
            "language": entry.get("language", "und"),
            "review_status": entry.get("review_status", "approved"),
        })
    return result


def register_version(cursor, raw: dict, catalog: dict, *, allow_relink: bool = False) -> dict:
    """Idempotently attach a source edition to a logical document, preserving IDs."""
    version_id = raw["document_id"]
    override = catalog.get(version_id, {})
    if not isinstance(override, dict):
        raise ValueError(f"版本 {version_id} 的目录配置必须是对象")
    details = _details(raw, override)
    cursor.execute(
        f"""INSERT INTO {SCHEMA}.documents
        (document_id,catalog_key,canonical_title,source_type,authority,metadata)
        VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (catalog_key) DO NOTHING""",
        (
            details["document_id"], details["catalog_key"], details["canonical_title"],
            details["source_type"], details["authority"], Jsonb({}),
        ),
    )
    cursor.execute(
        f"SELECT document_id::text FROM {SCHEMA}.documents WHERE catalog_key=%s",
        (details["catalog_key"],),
    )
    found = cursor.fetchone()
    if not found or found[0] != details["document_id"]:
        raise RuntimeError("目录主键身份不一致；没有合并文档")
    cursor.execute(
        f"""INSERT INTO {SCHEMA}.document_versions
        (version_id,document_id,source_file,source_pdf,source_json,markdown_path,
         source_sha256,title_snapshot,author,version_label,language,page_count,
         parser_version,published_on,effective_from,effective_until,publication_status,metadata)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (version_id) DO NOTHING""",
        (
            version_id, details["document_id"], raw["source_file"],raw.get("source_pdf"),
            raw.get("source_json"),raw.get("markdown_path"),raw.get("source_sha256"),
            raw.get("title") or "",raw.get("author") or "", details["version_label"],
            details["language"],raw.get("page_count"),raw.get("parser_version"),
            details["published_on"],details["effective_from"],details["effective_until"],
            details["publication_status"],Jsonb(raw.get("metadata") or {}),
        ),
    )
    cursor.execute(
        f"SELECT document_id::text,source_file,source_sha256 FROM {SCHEMA}.document_versions WHERE version_id=%s",
        (version_id,),
    )
    existing = cursor.fetchone()
    if existing != (details["document_id"],raw["source_file"],raw.get("source_sha256")):
        if not allow_relink or existing[1:] != (raw["source_file"],raw.get("source_sha256")):
            raise RuntimeError(f"版本 ID {version_id} 对应不同逻辑文档或文件，导入已回滚")
        # Only an explicit catalog-sync action may re-link an existing edition.
        cursor.execute(
            f"UPDATE {SCHEMA}.document_versions SET document_id=%s,updated_at=now() WHERE version_id=%s",
            (details["document_id"], version_id),
        )
    if allow_relink:
        cursor.execute(
            f"""UPDATE {SCHEMA}.document_versions
            SET version_label=%s,language=%s,published_on=%s,effective_from=%s,
                effective_until=%s,publication_status=%s,updated_at=now()
            WHERE version_id=%s""",
            (details["version_label"],details["language"],details["published_on"],
             details["effective_from"],details["effective_until"],
             details["publication_status"],version_id),
        )
        # Explicit catalog updates may also correct the logical publication title.
        if "canonical_title" in override or "authority" in override:
            cursor.execute(
                f"""UPDATE {SCHEMA}.documents SET canonical_title=%s,authority=%s,updated_at=now()
                WHERE document_id=%s""",
                (details["canonical_title"],details["authority"],details["document_id"]),
            )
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
            (details["document_id"],alias["alias"],alias["normalized_alias"],
             alias["alias_type"],alias["language"],alias["source"],alias["review_status"]),
        )
    return details
