"""Apply reviewed titles, aliases, version labels/statuses without re-embedding.

python src/run.py catalog-sync           # validation/preview, read-only
python src/run.py catalog-sync --execute # explicit update
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.paths import PROJECT_ROOT
from src.storage.database import DatabaseConfig, inspect_database
from src.storage.document_catalog import read_catalog, register_version

logger = logging.getLogger(__name__)


def sync(*, execute: bool = False, config: DatabaseConfig | None = None) -> dict:
    config = config or DatabaseConfig.load()
    if not inspect_database(config)["ready"]:
        raise RuntimeError("请先初始化 V2-Lite 数据库")
    catalog = read_catalog()
    with config.connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version_id,source_file,source_sha256,title_snapshot,author,"
                        "version_label,language,page_count,parser_version,source_pdf,"
                        "source_json,markdown_path,published_on,effective_from,effective_until,"
                        "publication_status,v.metadata,d.catalog_key "
                        "FROM maritime_rag_v2_lite.document_versions v "
                        "JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id")
            names = [desc.name for desc in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
            known = {row["version_id"] for row in rows}
            missing = sorted(set(catalog) - known)
            if missing:
                raise ValueError("目录中存在未入库的版本 ID：" + ", ".join(missing[:5]))
            targeted = [r for r in rows if r["version_id"] in catalog]
            if not execute:
                conn.rollback()
                return {"versions_to_sync": len(targeted), "total_versions":len(rows), "changed":False}
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (7181945602,))
            for item in targeted:
                raw = {
                    **item,
                    "document_id":item["version_id"],
                    "title":item["title_snapshot"],
                    "document_version":item["version_label"],
                }
                # Preserve existing version fields if config does not override them.
                override = dict(catalog[raw["document_id"]])
                override.setdefault("catalog_key",item["catalog_key"])
                for field in ("publication_status","language","version_label",
                              "published_on","effective_from","effective_until"):
                    override.setdefault(field, item.get(field))
                register_version(cur, raw, {raw["document_id"]:override}, allow_relink=True)
    return {"versions_to_sync":len(targeted),"total_versions":len(rows),"changed":True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--env-file",type=Path,default=PROJECT_ROOT/".env")
    args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(levelname)s | %(message)s")
    logger.info("目录同步：%s",sync(execute=args.execute,config=DatabaseConfig.load(args.env_file)))
    if not args.execute:
        logger.warning("本次仅预览；追加 --execute 才更新")

if __name__ == "__main__":
    main()
