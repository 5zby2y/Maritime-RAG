"""Hybrid retrieval for the current Maritime-RAG corpus.

Default retrieval is Hybrid: BGE-M3 dense vectors + PostgreSQL full-text
lexical search, fused with Reciprocal Rank Fusion (RRF). Existing exact/HNSW
vector modes are preserved.

Examples:
    python src/run.py search "MSC.1/Circ.1609 是什么？"
    python src/run.py search "船舶防台风要求" --strategy dense
    python src/run.py search "GeoTrackNet" --strategy lexical
    python src/run.py search "AIS异常检测" --mode hnsw --candidate-k 40
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.core.paths import PROJECT_ROOT

import argparse
import hashlib
import json
import logging
import math
from time import perf_counter
from typing import Any

import numpy as np
from psycopg import sql
from psycopg.rows import dict_row

from src.storage.database import DatabaseConfig
from src.ingestion.embeddings import QueryEncoder
from src.common.source_paths import resolve_source
from src.rag.retrieval_fusion import (
    DEFAULT_RRF_K,
    RETRIEVAL_VERSION,
    prepare_lexical_query,
    rrf_fuse,
    match_query_documents,
    has_multiple_document_references,
)
from src.rag.rag_retrieval import is_comparison_question

logger = logging.getLogger(__name__)
CONTENT_TYPES = ("text", "table", "figure")
STRATEGIES = ("hybrid", "dense", "lexical")
VECTOR_MODES = ("exact", "hnsw")


def _validate_query(
    query: str,
    top_k: int,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
    min_score: float | None,
    mode: str,
    strategy: str = "hybrid",
    candidate_k: int | None = None,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
    rrf_k: int = DEFAULT_RRF_K,
) -> None:
    if not isinstance(query, str) or not query.strip() or "\x00" in query:
        raise ValueError("查询必须是非空文本，且不能包含 NUL 字符")
    if type(top_k) is not int or not 1 <= top_k <= 1000:
        raise ValueError("top_k 必须是 1 到 1000 的整数")
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise ValueError("content_type 必须是 text、table 或 figure")
    for name, value in (("document_id", document_id), ("source_file", source_file)):
        if value is not None and (
            not isinstance(value, str) or not value.strip() or "\x00" in value
        ):
            raise ValueError(f"{name} 必须是非空文本，且不能包含 NUL 字符")
    if min_score is not None and (
        isinstance(min_score, bool)
        or not isinstance(min_score, (int, float))
        or not math.isfinite(min_score)
        or not -1 <= min_score <= 1
    ):
        raise ValueError("min_score 必须在 -1 到 1 之间")
    if mode not in VECTOR_MODES:
        raise ValueError("mode 必须是 exact 或 hnsw")
    if strategy not in STRATEGIES:
        raise ValueError("strategy 必须是 hybrid、dense 或 lexical")
    if strategy == "lexical" and min_score is not None:
        raise ValueError("lexical 检索没有 dense 相似度，不能使用 min_score")
    if candidate_k is not None and (
        type(candidate_k) is not int or not top_k <= candidate_k <= 1000
    ):
        raise ValueError("candidate_k 必须是不小于 top_k、且不超过 1000 的整数")
    for name, value in (("dense_weight", dense_weight), ("lexical_weight", lexical_weight)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} 必须是非负有限数")
    if strategy == "hybrid" and dense_weight == 0 and lexical_weight == 0:
        raise ValueError("hybrid 至少一个检索权重必须大于 0")
    if type(rrf_k) is not int or not 1 <= rrf_k <= 10000:
        raise ValueError("rrf_k 必须是 1 到 10000 的整数")


def _vector_literal(value: Any) -> str:
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (1024,) or not np.all(np.isfinite(vector)):
        raise ValueError("查询向量必须是有限数值的 1024 维向量")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not 0.99 <= norm <= 1.01:
        raise ValueError("查询向量未归一化")
    return "[" + ",".join(str(float(item)) for item in vector) + "]"


def _validate_run(run: dict) -> dict:
    manifest = run["manifest"]
    if not isinstance(manifest, dict):
        raise ValueError("当前批次 manifest 无效")
    identity = manifest.get("model_identity")
    model_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if (
        not isinstance(identity, dict)
        or identity != run["model_identity"]
        or model_id != run["model_id"]
        or model_id != manifest.get("cache_namespace")
    ):
        raise ValueError("当前批次与数据库模型身份不一致")
    if (
        manifest.get("rows") != run["expected_rows"]
        or manifest.get("dimension") != 1024
        or manifest.get("dtype") != "float32"
        or manifest.get("normalized") is not True
        or manifest.get("metric") != "inner_product"
        or run["dimension"] != 1024
        or run["normalized"] is not True
        or run["metric"] != "inner_product"
        or run["chunks_sha256"] != manifest.get("chunks_sha256")
        or run["vectors_sha256"] != manifest.get("vectors_sha256")
        or run["embedding_version"] != manifest.get("embedding_version")
    ):
        raise ValueError("当前批次的行数、模型配置或文件校验记录不一致")
    if not isinstance(manifest.get("config"), dict):
        raise ValueError("当前批次缺少查询编码配置，请重新生成并导入向量")
    return manifest


def _filter_parts(
    run: dict, *, content_type: str | None, document_id: str | None, source_file: str | None
) -> tuple[list[str], dict]:
    conditions = ["e.run_id = %(run_id)s", "e.model_id = %(model_id)s"]
    params = {"run_id": run["run_id"], "model_id": run["model_id"]}
    for column, name, value in (
        ("c.content_type", "content_type", content_type),
        ("(v.version_id = %(document_id)s OR d.document_id::text = %(document_id)s)", "document_id", document_id),
        ("v.source_file", "source_file", source_file),
    ):
        if value is not None:
            conditions.append(column if name == "document_id" else f"{column} = %({name})s")
            params[name] = value
    return conditions, params


_RESULT_COLUMNS = """c.chunk_id, v.version_id AS document_id, v.version_id,
    d.document_id::text AS logical_document_id, d.canonical_title,
    v.version_label, v.publication_status, c.chunk_index, c.content_type,
    c.text, c.embedding_text, c.section, c.subsection, c.section_path,
    c.page_start, c.page_end, c.pages, c.image_paths, c.image_files,
    c.table_ids, c.table_headers, c.table_row_start, c.table_row_end,
    c.block_refs, c.metadata AS chunk_metadata, c.formula_group,
    c.split_reason, v.title_snapshot AS title, v.author, v.source_file, v.source_pdf,
    v.source_json, v.markdown_path"""


def _nearest_dense(
    cursor,
    run: dict,
    vector: str,
    top_k: int,
    *,
    mode: str,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
) -> list[dict]:
    conditions, params = _filter_parts(
        run, content_type=content_type, document_id=document_id, source_file=source_file
    )
    params.update(vector=vector, top_k=top_k)
    where = " AND ".join(conditions)
    # Materializing the filtered corpus keeps exact mode exact even when the
    # global HNSW index exists and filters are applied.
    filtered = f"""SELECT e.chunk_id, e.embedding, e.vector_row
        FROM maritime_rag_v2_lite.chunk_embeddings e
        JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id=e.chunk_id
        JOIN maritime_rag_v2_lite.document_versions v ON v.version_id=c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
        WHERE {where}"""
    if mode == "exact":
        nearest = f"""WITH eligible AS MATERIALIZED ({filtered}),
            nearest AS (SELECT chunk_id, vector_row,
                embedding <#> %(vector)s::vector AS distance
                FROM eligible ORDER BY distance, chunk_id LIMIT %(top_k)s)"""
    else:
        nearest = f"""WITH nearest AS MATERIALIZED (
            SELECT e.chunk_id, e.vector_row,
                e.embedding <#> %(vector)s::vector AS distance
            FROM maritime_rag_v2_lite.chunk_embeddings e
            JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id=e.chunk_id
            JOIN maritime_rag_v2_lite.document_versions v ON v.version_id=c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
            WHERE {where}
            ORDER BY e.embedding <#> %(vector)s::vector LIMIT %(top_k)s)"""
    cursor.execute(
        nearest
        + f"""
        SELECT {_RESULT_COLUMNS}, n.vector_row, -n.distance AS score
        FROM nearest n
        JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id=n.chunk_id
        JOIN maritime_rag_v2_lite.document_versions v ON v.version_id=c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
        ORDER BY n.distance, c.chunk_id""",
        params,
    )
    return cursor.fetchall()


def _nearest_lexical(
    cursor,
    run: dict,
    query: str,
    top_k: int,
    *,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
) -> list[dict]:
    """PostgreSQL lexical retrieval over generated search_tsv.

    ``simple`` stemming intentionally keeps domain identifiers and numbers.
    Dense retrieval remains responsible for semantic Chinese matching; lexical
    retrieval mainly raises exact terms, model names, rule numbers and acronyms.
    """
    conditions, params = _filter_parts(
        run, content_type=content_type, document_id=document_id, source_file=source_file
    )
    if not query:
        return []
    params.update(query=query, top_k=top_k)
    where = " AND ".join(conditions)
    cursor.execute(
        f"""
        WITH q AS MATERIALIZED (
            SELECT websearch_to_tsquery('simple', %(query)s) AS tsq
        ), ranked AS MATERIALIZED (
            SELECT c.chunk_id, e.vector_row,
                ts_rank_cd(c.search_tsv, q.tsq, 32) AS lexical_score
            FROM maritime_rag_v2_lite.chunk_embeddings e
            JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id=e.chunk_id
            JOIN maritime_rag_v2_lite.document_versions v ON v.version_id=c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
            CROSS JOIN q
            WHERE {where}
              AND numnode(q.tsq) > 0
              AND c.search_tsv @@ q.tsq
            ORDER BY lexical_score DESC, c.chunk_id
            LIMIT %(top_k)s
        )
        SELECT {_RESULT_COLUMNS}, r.vector_row, r.lexical_score
        FROM ranked r
        JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id=r.chunk_id
        JOIN maritime_rag_v2_lite.document_versions v ON v.version_id=c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id=v.document_id
        ORDER BY r.lexical_score DESC, c.chunk_id
    """,
        params,
    )
    return cursor.fetchall()


def _mark_single_channel(rows: list[dict], channel: str) -> list[dict]:
    results = []
    for rank, original in enumerate(rows, 1):
        row = dict(original)
        if channel == "dense":
            row.update(
                rank=rank,
                dense_rank=rank,
                dense_score=row["score"],
                lexical_rank=None,
                lexical_score=None,
                fusion_score=None,
                retrieval_method="dense",
            )
        else:
            row.update(
                rank=rank,
                dense_rank=None,
                dense_score=None,
                lexical_rank=rank,
                fusion_score=None,
                retrieval_method="lexical",
                score=row["lexical_score"],
            )
        results.append(row)
    return results


def _decorate_results(results: list[dict]) -> None:
    for row in results:
        metadata = row.get("chunk_metadata") or {}
        if metadata.get("source_url"):
            row["source_url"] = metadata["source_url"]
            row["pages"] = []  # Internal synthetic page 1 is not a real PDF page.
        for field in ("source_pdf", "source_json", "markdown_path"):
            resolved = resolve_source(row.get(field))
            row[field] = str(resolved) if resolved else None
        row["image_files"] = [
            str(resolved)
            for path in row.get("image_files", [])
            if (resolved := resolve_source(path)) is not None
        ]


class SearchEngine:
    """Reuse one local query encoder and pin every query to one DB snapshot."""

    def __init__(
        self,
        config: DatabaseConfig | None = None,
        *,
        model_path: str | Path | None = None,
        device: str | None = None,
    ):
        self.config = config or DatabaseConfig.load()
        self.model_path = model_path
        self.device = device
        self._encoder = None
        self._model_id = None
        self._encoding_config = None
        self._closed = False
        self._catalog_run = None
        self._catalog = []
        catalog_path = PROJECT_ROOT / "config/retrieval_documents.json"
        self._document_names = (
            json.loads(catalog_path.read_text(encoding="utf-8")) if catalog_path.is_file() else {}
        )

    def _documents(self, cursor, run: dict) -> list[dict]:
        if self._catalog_run != run["run_id"]:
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
            self._catalog = cursor.fetchall()
            for doc in self._catalog:
                configured = self._document_names.get(doc["document_id"], {})
                doc["aliases"] = list(dict.fromkeys([*doc["aliases"], *configured.get("aliases", [])]))
                # Database canonical title is authoritative; old JSON aliases remain usable.
            self._catalog_run = run["run_id"]
        return self._catalog

    def _ensure_encoder(self, run: dict, manifest: dict) -> None:
        if self._model_id == run["model_id"] and self._encoding_config == manifest["config"]:
            return
        self._release_encoder()
        overrides = {}
        if self.model_path is not None:
            overrides["model_path"] = self.model_path
        if self.device is not None:
            overrides["device"] = self.device
        self._encoder = QueryEncoder(manifest=manifest, **overrides)
        self._model_id = run["model_id"]
        self._encoding_config = dict(manifest["config"])

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        content_type: str | None = None,
        document_id: str | None = None,
        source_file: str | None = None,
        min_score: float | None = None,
        mode: str = "exact",
        strategy: str = "hybrid",
        candidate_k: int | None = None,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        rrf_k: int = DEFAULT_RRF_K,
        auto_scope: bool = True,
        bilingual: bool = True,
    ) -> dict:
        if self._closed:
            raise RuntimeError("检索器已经关闭")
        _validate_query(
            query,
            top_k,
            content_type,
            document_id,
            source_file,
            min_score,
            mode,
            strategy,
            candidate_k,
            dense_weight,
            lexical_weight,
            rrf_k,
        )
        started = perf_counter()
        pool = candidate_k or min(1000, max(20, top_k * 4))
        options = dict(content_type=content_type, document_id=document_id, source_file=source_file)
        actual_strategy = strategy
        actual_mode = mode
        dense_rows: list[dict] = []
        lexical_rows: list[dict] = []
        matched_documents = []
        scope_reason = None

        with self.config.connect() as connection:
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cursor.execute(
                    "SELECT n.nspname AS name, e.extversion FROM pg_extension e "
                    "JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"
                )
                extension = cursor.fetchone()
                if extension is None:
                    raise RuntimeError(
                        "数据库缺少 pgvector，请先运行 python src/run.py database --init"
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
                        "没有可检索的当前 ready 批次，请先运行 python src/run.py import"
                    )
                manifest = _validate_run(run)
                catalog = self._documents(cursor, run)
                if auto_scope and not document_id and not source_file:
                    matched_documents = match_query_documents(query, catalog)
                    # Comparisons must retain other sources; ambiguous names
                    # never silently select a single document/version.
                    if (
                        matched_documents
                        and not is_comparison_question(query)
                        and not has_multiple_document_references(query)
                    ):
                        logical_ids = {doc["logical_document_id"] for doc in matched_documents}
                        if len(logical_ids) == 1:
                            # Prefer an explicitly mentioned version label. Otherwise,
                            # select a uniquely CURRENT version if declared; never
                            # infer legal validity from file upload or publication date.
                            versions = [d for d in catalog if d["logical_document_id"] in logical_ids]
                            labels = [d for d in matched_documents
                                      if d.get("version_label") and
                                      str(d["version_label"]).casefold() in query.casefold()]
                            if len(labels) == 1:
                                options["document_id"] = labels[0]["version_id"]
                                scope_reason = "explicit_version"
                            elif len(versions) == 1:
                                options["document_id"] = versions[0]["version_id"]
                                scope_reason = "explicit_document_name"
                            else:
                                current = [d for d in versions if d["publication_status"] == "current"]
                                if len(current) == 1:
                                    options["document_id"] = current[0]["version_id"]
                                    scope_reason = "verified_current_version"
                                else:
                                    options["document_id"] = next(iter(logical_ids))
                                    scope_reason = "all_versions_status_uncertain"
                lexical_query = (
                    prepare_lexical_query(
                        query,
                        scoped=bool(options["document_id"] or options["source_file"]),
                        bilingual=bilingual,
                    )
                    if strategy in ("hybrid", "lexical")
                    else None
                )
                cursor.execute("""SELECT 1 FROM information_schema.columns
                    WHERE table_schema='maritime_rag_v2_lite' AND table_name='chunks'
                      AND column_name='search_tsv' """)
                lexical_ready = cursor.fetchone() is not None

                # Old databases remain usable; `database` upgrades them to Hybrid.
                if strategy in ("hybrid", "lexical") and not lexical_ready:
                    if strategy == "lexical":
                        raise RuntimeError(
                            "数据库尚未建立词法索引；请先运行 python src/run.py database 升级数据库"
                        )
                    actual_strategy = "dense_fallback_no_lexical_index"

                use_dense = (
                    strategy == "dense"
                    or actual_strategy.startswith("dense_fallback")
                    or (strategy == "hybrid" and dense_weight > 0)
                )
                use_lexical = lexical_ready and (
                    strategy == "lexical" or (strategy == "hybrid" and lexical_weight > 0)
                )

                if use_dense:
                    self._ensure_encoder(run, manifest)
                    vector = _vector_literal(self._encoder.encode(query))
                    if mode == "hnsw":
                        cursor.execute(
                            "SELECT set_config('hnsw.ef_search', %s, true)",
                            (str(max(100, pool)),),
                        )
                        version = tuple(int(x) for x in extension["extversion"].split(".")[:3])
                        if version >= (0, 8, 0):
                            cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
                    dense_rows = _nearest_dense(
                        cursor,
                        run,
                        vector,
                        pool if strategy == "hybrid" else top_k,
                        mode=mode,
                        **options,
                    )
                    if mode == "hnsw" and len(dense_rows) < (
                        pool if strategy == "hybrid" else top_k
                    ):
                        dense_rows = _nearest_dense(
                            cursor,
                            run,
                            vector,
                            pool if strategy == "hybrid" else top_k,
                            mode="exact",
                            **options,
                        )
                        actual_mode = "exact_fallback"

                if use_lexical:
                    lexical_rows = _nearest_lexical(
                        cursor,
                        run,
                        lexical_query,
                        pool if strategy == "hybrid" else top_k,
                        **options,
                    )

        if strategy == "hybrid" and actual_strategy == "hybrid":
            results = rrf_fuse(
                dense_rows,
                lexical_rows,
                top_k=pool,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                lexical_weight=lexical_weight,
            )
            if min_score is not None:
                # min_score retains its historical meaning: dense cosine/IP threshold.
                results = [
                    row
                    for row in results
                    if row.get("dense_score") is not None and row["dense_score"] >= min_score
                ]
            results = results[:top_k]
        elif strategy == "lexical":
            results = _mark_single_channel(lexical_rows[:top_k], "lexical")
        else:
            if min_score is not None:
                dense_rows = [row for row in dense_rows if row["score"] >= min_score]
            results = _mark_single_channel(dense_rows[:top_k], "dense")

        _decorate_results(results)
        names = {doc["document_id"]: doc["canonical_title"] for doc in catalog}
        for row in results:
            row["canonical_title"] = names.get(row["document_id"], row["title"])
        return {
            "retrieval_version": RETRIEVAL_VERSION,
            "query": query,
            "run_id": run["run_id"],
            "model_id": run["model_id"],
            "strategy": actual_strategy,
            "mode": "lexical" if strategy == "lexical" else actual_mode,
            "top_k": top_k,
            "candidate_k": pool if strategy == "hybrid" else top_k,
            "min_score": min_score,
            "filters": options,
            "scope_reason": scope_reason,
            "matched_documents": [
                {key: doc[key] for key in ("document_id", "source_file", "canonical_title")}
                for doc in matched_documents
            ],
            "bilingual": bilingual,
            "lexical_query": lexical_query,
            "channel_counts": {"dense": len(dense_rows), "lexical": len(lexical_rows)},
            "active_channels": [
                name for name, rows in (("dense", dense_rows), ("lexical", lexical_rows)) if rows
            ],
            "fusion": (
                {
                    "method": "rrf",
                    "rrf_k": rrf_k,
                    "dense_weight": dense_weight,
                    "lexical_weight": lexical_weight,
                }
                if strategy == "hybrid" and actual_strategy == "hybrid"
                else None
            ),
            "elapsed_seconds": round(perf_counter() - started, 3),
            "results": results,
        }

    def _release_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
        self._encoder = self._model_id = self._encoding_config = None

    def close(self) -> None:
        self._release_encoder()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("检索器已经关闭")
        return self

    def __exit__(self, *_):
        self.close()


def search(
    query: str,
    *,
    config: DatabaseConfig | None = None,
    model_path: str | Path | None = None,
    device: str | None = None,
    **options,
) -> dict:
    """One-shot search. Reuse SearchEngine for repeated queries to retain BGE."""
    with SearchEngine(config, model_path=model_path, device=device) as engine:
        return engine.search(query, **options)


def _print_response(response: dict, *, as_json: bool, full_text: bool) -> None:
    if as_json:
        print(json.dumps(response, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print(
        f"\n批次：{response['run_id']} | 策略：{response.get('strategy', 'dense')} | "
        f"模式：{response['mode']} | 结果：{len(response['results'])} | "
        f"耗时：{response['elapsed_seconds']}s"
    )
    if not response["results"]:
        print("没有满足筛选条件或分数阈值的结果。")
    for row in response["results"]:
        if row.get("retrieval_method") == "hybrid":
            dense_text = f"{row['dense_score']:.4f}" if row.get("dense_score") is not None else "-"
            lexical_text = (
                f"{row['lexical_score']:.4f}" if row.get("lexical_score") is not None else "-"
            )
            detail = (
                f"fusion={row['fusion_score']:.4f} | dense={dense_text} | lexical={lexical_text}"
            )
        else:
            detail = f"score={row['score']:.4f}"
        print(f"\n[{row['rank']}] {detail} | {row['content_type']} | {row['source_file']}")
        print(f"标题：{row['title']}\n章节：{' > '.join(row['section_path']) or '未标注'}")
        if row.get("source_url"):
            print("网页：" + row["source_url"])
        else:
            print(
                f"页码：{', '.join(map(str, row['pages'])) or str(row['page_start'])} "
                f"| chunk_id：{row['chunk_id']}"
            )
        text = row["text"]
        print(text if full_text or len(text) <= 800 else text[:800] + "…（--full-text 查看全文）")
        if row["source_pdf"]:
            print(f"PDF：{row['source_pdf']}")
        if row["image_files"]:
            print("图片：" + "\n".join(row["image_files"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="查询文本；省略时进入交互查询")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, help="Hybrid 候选池；默认 max(20, top_k*4)")
    parser.add_argument("--content-type", choices=CONTENT_TYPES)
    parser.add_argument("--document-id")
    parser.add_argument("--source-file", help="精确匹配资料文件名")
    parser.add_argument(
        "--min-score", type=float, help="Dense内积分数阈值；Hybrid时按dense_score过滤"
    )
    parser.add_argument(
        "--strategy",
        choices=STRATEGIES,
        default="hybrid",
        help="默认 hybrid；dense=仅BGE，lexical=仅全文索引",
    )
    parser.add_argument(
        "--mode", choices=VECTOR_MODES, default="exact", help="Dense通道：exact精确或hnsw近似"
    )
    parser.add_argument("--dense-weight", type=float, default=1.0)
    parser.add_argument("--lexical-weight", type=float, default=1.0)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env")
    parser.add_argument("--model-path", type=Path, help="搬迁后的本地模型目录")
    parser.add_argument("--device", help="查询推理设备：cpu、cuda 或 cuda:0")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--full-text", action="store_true")
    parser.add_argument("--no-auto-scope", action="store_true", help="禁用显式文档名自动定位")
    parser.add_argument("--no-bilingual", action="store_true", help="禁用内置中英检索词扩展")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    options = dict(
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        content_type=args.content_type,
        document_id=args.document_id,
        source_file=args.source_file,
        min_score=args.min_score,
        mode=args.mode,
        strategy=args.strategy,
        dense_weight=args.dense_weight,
        lexical_weight=args.lexical_weight,
        rrf_k=args.rrf_k,
    )
    try:
        _validate_query(args.query if args.query is not None else "interactive", **options)
        with SearchEngine(
            DatabaseConfig.load(args.env_file), model_path=args.model_path, device=args.device
        ) as engine:
            if args.query is not None:
                _print_response(
                    engine.search(
                        args.query,
                        auto_scope=not args.no_auto_scope,
                        bilingual=not args.no_bilingual,
                        **options,
                    ),
                    as_json=args.json,
                    full_text=args.full_text,
                )
            else:
                while True:
                    try:
                        query = input("查询（输入 /quit 退出）：")
                    except EOFError:
                        break
                    if query.strip().lower() in ("/quit", "/exit"):
                        break
                    if not query.strip():
                        continue
                    try:
                        _print_response(
                            engine.search(
                                query,
                                auto_scope=not args.no_auto_scope,
                                bilingual=not args.no_bilingual,
                                **options,
                            ),
                            as_json=args.json,
                            full_text=args.full_text,
                        )
                    except ValueError as exc:
                        logger.error("%s", exc)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        if isinstance(exc, (ValueError, RuntimeError, OSError)):
            logger.error("检索失败：%s", exc)
        else:
            logger.error("检索失败：%s；请检查数据库连接、表结构和本地模型。", type(exc).__name__)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
