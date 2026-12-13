"""Read the active run and its catalog from the same PostgreSQL snapshot."""

from psycopg import sql


def _validate_run(run: dict) -> None:
    manifest = run.get("manifest")
    if not isinstance(manifest, dict) or not manifest.get("config"):
        raise ValueError(
            "当前批次缺少有效 manifest 或查询编码配置，请重新生成并导入向量"
        )
    if run["dimension"] != 1024 or manifest.get("cache_namespace") != run["model_id"]:
        raise ValueError("当前批次与数据库模型身份不一致")


def open_snapshot(cursor) -> tuple[dict, dict]:
    """Use the same ready run for the catalog, both channels and neighbor expansion."""
    cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
    cursor.execute(
        "SELECT n.nspname AS name, e.extversion FROM pg_extension e "
        "JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
    )
    extension = cursor.fetchone()
    if extension is None:
        raise RuntimeError(
            "数据库缺少 pgvector，请先运行 python -m backend.app.cli database --init"
        )
    cursor.execute(
        sql.SQL("SET LOCAL search_path TO maritime_rag_v2_lite, {}, pg_catalog").format(
            sql.Identifier(extension["name"])
        )
    )
    cursor.execute("""SELECT r.run_id, r.model_id, r.expected_rows, r.manifest,
        r.chunks_sha256, r.vectors_sha256, m.model_identity,
        m.dimension, m.normalized, m.metric, m.embedding_version
        FROM maritime_rag_v2_lite.embedding_runs r
        JOIN maritime_rag_v2_lite.embedding_models m ON m.model_id=r.model_id
        WHERE r.is_current AND r.status='ready' AND r.completed_at IS NOT NULL""")
    run = cursor.fetchone()
    if run is None:
        raise RuntimeError(
            "没有可检索的当前 ready 批次，请先运行 python -m backend.app.cli import"
        )
    _validate_run(run)
    return run, extension


def resolve_strategy(cursor, strategy: str) -> str:
    if strategy == "dense":
        return strategy
    cursor.execute("""SELECT 1 FROM information_schema.columns
        WHERE table_schema='maritime_rag_v2_lite' AND table_name='chunks'
          AND column_name='search_tsv' """)
    if cursor.fetchone() is not None:
        return strategy
    if strategy == "lexical":
        raise RuntimeError(
            "数据库尚未建立词法索引；请先运行 python -m backend.app.cli database --init"
        )
    return "dense_fallback_no_lexical_index"


def read_catalog(cursor, run: dict) -> list[dict]:
    """Catalog sync can change titles and aliases without creating a new run."""
    cursor.execute(
        """SELECT v.version_id AS document_id, v.version_id,
            d.document_id::text AS logical_document_id,
            v.source_file, v.title_snapshot AS title,
            d.canonical_title, v.version_label, v.publication_status,
            COALESCE((SELECT array_agg(a.alias ORDER BY a.alias)
              FROM maritime_rag_v2_lite.document_aliases a
              WHERE a.document_id=d.document_id
              AND a.review_status='approved'), ARRAY[]::text[]) AS aliases
        FROM maritime_rag_v2_lite.document_versions v
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
        WHERE EXISTS (
            SELECT 1 FROM maritime_rag_v2_lite.chunks c
            JOIN maritime_rag_v2_lite.chunk_embeddings e USING(chunk_id)
            WHERE c.version_id=v.version_id AND e.run_id=%s)
        ORDER BY v.version_id""",
        (run["run_id"],),
    )
    return cursor.fetchall()
