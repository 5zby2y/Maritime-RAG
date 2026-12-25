"""PostgreSQL 混合检索引擎：pgvector 稠密召回 + BM25 词法召回 + RRF 融合 + 邻块扩展。"""

from __future__ import annotations

import logging
import re
import threading
from time import perf_counter
from typing import Any, Self

import numpy as np
from psycopg import sql
from psycopg.rows import dict_row

from ..common.exceptions import AppError, ErrorCode
from ..repository.file_storage import resolve_source
from ..repository.postgres_repo import SCHEMA, DatabaseConfig
from .query_rewriter import (
    LexicalTerm,
    build_lexical_terms,
    has_multiple_document_references,
    is_comparison_question,
    match_query_documents,
    prepare_lexical_query,
)

RETRIEVAL_VERSION = "hybrid-bm25-cjk-3"
CONTENT_TYPES = ("text", "table", "figure")
STRATEGIES = ("hybrid", "dense", "lexical")
VECTOR_MODES = ("exact", "hnsw")

DEFAULT_RRF_K = 60
DEFAULT_NEIGHBOR_WINDOW = 1
MAX_NEIGHBOR_WINDOW = 3
MAX_EXPANDED_CHARS = 4500

logger = logging.getLogger(__name__)

_RESULT_COLUMNS = """c.chunk_id, v.version_id AS document_id, v.version_id,
    d.document_id::text AS logical_document_id, d.canonical_title,
    v.version_label, v.publication_status, c.chunk_index, c.content_type,
    c.text, c.embedding_text, c.section, c.subsection, c.section_path,
    c.page_start, c.page_end, c.pages, c.image_paths, c.image_files,
    c.table_ids, c.table_headers, c.table_row_start, c.table_row_end,
    c.block_refs, c.metadata AS chunk_metadata, c.formula_group,
    c.split_reason, v.title_snapshot AS title, v.author, v.source_file, v.source_pdf,
    v.source_json, v.markdown_path"""

_BASE_JOINS = f"""
    JOIN {SCHEMA}.chunks c ON c.chunk_id = e.chunk_id
    JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
    JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
"""


# ---------------------------------------------------------------------------
# 1. PostgreSQL 向量/词法双路召回与 RRF 融合
# ---------------------------------------------------------------------------


def _filter_parts(
    run: dict[str, Any],
    *,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
) -> tuple[str, dict[str, Any]]:
    conds = ["e.run_id = %(run_id)s", "e.model_id = %(model_id)s"]
    params: dict[str, Any] = {"run_id": run["run_id"], "model_id": run["model_id"]}
    if content_type is not None:
        conds.append("c.content_type = %(content_type)s")
        params["content_type"] = content_type
    if document_id is not None:
        conds.append("(v.version_id = %(document_id)s OR d.document_id::text = %(document_id)s)")
        params["document_id"] = document_id
    if source_file is not None:
        conds.append("v.source_file = %(source_file)s")
        params["source_file"] = source_file
    return " AND ".join(conds), params


def vector_search(
    cursor,
    run: dict[str, Any],
    vector: str,
    top_k: int,
    *,
    mode: str,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
) -> list[dict[str, Any]]:
    """基于 pgvector 负内积算子（<#>）执行 exact 或 hnsw 向量召回。"""
    where, params = _filter_parts(run, content_type=content_type, document_id=document_id, source_file=source_file)
    params.update(vector=vector, top_k=top_k)
    if mode == "exact":
        cte = f"""WITH eligible AS MATERIALIZED (
                SELECT e.chunk_id, e.embedding, e.vector_row FROM {SCHEMA}.chunk_embeddings e {_BASE_JOINS} WHERE {where}
            ), nearest AS (
                SELECT chunk_id, vector_row, embedding <#> %(vector)s::vector AS distance
                FROM eligible ORDER BY distance, chunk_id LIMIT %(top_k)s
            )"""
    else:
        cte = f"""WITH nearest AS MATERIALIZED (
                SELECT e.chunk_id, e.vector_row, e.embedding <#> %(vector)s::vector AS distance
                FROM {SCHEMA}.chunk_embeddings e {_BASE_JOINS} WHERE {where}
                ORDER BY e.embedding <#> %(vector)s::vector LIMIT %(top_k)s
            )"""
    cursor.execute(
        cte
        + f"""
        SELECT {_RESULT_COLUMNS}, n.vector_row, -n.distance AS score
        FROM nearest n
        JOIN {SCHEMA}.chunks c ON c.chunk_id = n.chunk_id
        JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
        JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
        ORDER BY n.distance, c.chunk_id""",
        params,
    )
    return cursor.fetchall()


def keyword_search(
    cursor,
    run: dict[str, Any],
    query: str,
    top_k: int,
    *,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
    terms: list[LexicalTerm] | None = None,
) -> list[dict[str, Any]]:
    """基于 PostgreSQL GIN 索引（search_tsv）执行带实时 IDF 的 BM25 风格词法召回。"""
    where, params = _filter_parts(run, content_type=content_type, document_id=document_id, source_file=source_file)
    if terms:
        params.update(
            ords=list(range(1, len(terms) + 1)),
            tsqs=[t.tsquery for t in terms],
            weights=[float(t.weight) for t in terms],
            top_k=top_k,
        )
        cursor.execute(
            f"""
            WITH q_terms(ord, tsq_text, weight) AS (
                SELECT * FROM unnest(%(ords)s::int[], %(tsqs)s::text[], %(weights)s::float8[])
            ),
            parsed_terms AS MATERIALIZED (
                SELECT ord, to_tsquery('pg_catalog.simple', tsq_text) AS tsq, weight
                FROM q_terms WHERE tsq_text <> ''
            ),
            corpus_stats AS MATERIALIZED (
                SELECT GREATEST(count(*), 1)::float8 AS total_docs, GREATEST(AVG(c.token_count), 1.0)::float8 AS avgdl
                FROM {SCHEMA}.chunk_embeddings e {_BASE_JOINS} WHERE {where}
            ),
            term_matches AS MATERIALIZED (
                SELECT pt.ord, pt.weight, c.chunk_id, e.vector_row, c.token_count::float8 AS dl,
                       GREATEST(ts_rank_cd(c.search_tsv, pt.tsq, 0)::float8, 0.1) AS tf
                FROM parsed_terms pt
                JOIN {SCHEMA}.chunks c ON c.search_tsv @@ pt.tsq
                JOIN {SCHEMA}.chunk_embeddings e ON e.chunk_id = c.chunk_id
                JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
                JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
                WHERE {where}
            ),
            term_df AS (SELECT ord, count(*)::float8 AS df FROM term_matches GROUP BY ord),
            ranked AS MATERIALIZED (
                SELECT tm.chunk_id, tm.vector_row,
                       SUM(tm.weight * LN(((cs.total_docs - td.df + 0.5) / (td.df + 0.5)) + 1.0)
                           * ((tm.tf * 2.2) / (tm.tf + 1.2 * (0.25 + 0.75 * (tm.dl / cs.avgdl))))) AS lexical_score
                FROM term_matches tm
                JOIN term_df td ON td.ord = tm.ord
                CROSS JOIN corpus_stats cs
                GROUP BY tm.chunk_id, tm.vector_row
                ORDER BY lexical_score DESC, tm.chunk_id
                LIMIT %(top_k)s
            )
            SELECT {_RESULT_COLUMNS}, r.vector_row, r.lexical_score
            FROM ranked r
            JOIN {SCHEMA}.chunks c ON c.chunk_id = r.chunk_id
            JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
            JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
            ORDER BY r.lexical_score DESC, c.chunk_id""",
            params,
        )
        return cursor.fetchall()

    if not query:
        return []
    params.update(query=query, top_k=top_k)
    cursor.execute(
        f"""
        WITH q AS MATERIALIZED (SELECT websearch_to_tsquery('simple', %(query)s) AS tsq),
        ranked AS MATERIALIZED (
            SELECT c.chunk_id, e.vector_row, ts_rank_cd(c.search_tsv, q.tsq, 32) AS lexical_score
            FROM {SCHEMA}.chunk_embeddings e {_BASE_JOINS} CROSS JOIN q
            WHERE {where} AND numnode(q.tsq) > 0 AND c.search_tsv @@ q.tsq
            ORDER BY lexical_score DESC, c.chunk_id LIMIT %(top_k)s
        )
        SELECT {_RESULT_COLUMNS}, r.vector_row, r.lexical_score
        FROM ranked r
        JOIN {SCHEMA}.chunks c ON c.chunk_id = r.chunk_id
        JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
        JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
        ORDER BY r.lexical_score DESC, c.chunk_id""",
        params,
    )
    return cursor.fetchall()


def fetch_neighbor_chunks(
    cursor, run: dict[str, Any], pairs: list[tuple[str, int]]
) -> dict[tuple[str, int], dict[str, Any]]:
    """按 (version_id, chunk_index) 批量拉取同一入库批次的相邻文本块。"""
    if not pairs:
        return {}
    cursor.execute(
        f"""
        WITH requested AS (
            SELECT DISTINCT req.version_id, req.chunk_index
            FROM unnest(%(version_ids)s::text[], %(chunk_indices)s::integer[]) AS req(version_id, chunk_index)
        )
        SELECT {_RESULT_COLUMNS}
        FROM requested req
        JOIN {SCHEMA}.chunks c ON c.version_id = req.version_id AND c.chunk_index = req.chunk_index
        JOIN {SCHEMA}.chunk_embeddings e ON e.chunk_id = c.chunk_id AND e.run_id = %(run_id)s AND e.model_id = %(model_id)s
        JOIN {SCHEMA}.document_versions v ON v.version_id = c.version_id
        JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
        ORDER BY c.version_id, c.chunk_index""",
        {
            "run_id": run["run_id"],
            "model_id": run["model_id"],
            "version_ids": [p[0] for p in pairs],
            "chunk_indices": [p[1] for p in pairs],
        },
    )
    return {(r["version_id"], int(r["chunk_index"])): r for r in cursor.fetchall()}


def rrf_fuse(
    dense: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
    *,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict[str, Any]]:
    """倒数排名融合（RRF）合并稠密向量与 BM25 词法结果。"""
    candidates: dict[str, dict[str, Any]] = {}

    def add(rows: list[dict[str, Any]], channel: str, weight: float) -> None:
        if weight <= 0:
            return
        for rank, row in enumerate(rows, 1):
            entry = candidates.setdefault(row["chunk_id"], {"row": dict(row), "rrf_raw": 0.0})
            entry["rrf_raw"] += weight / (rrf_k + rank)
            entry[f"{channel}_rank"] = rank
            entry[f"{channel}_score"] = row.get("score" if channel == "dense" else "lexical_score")

    add(dense, "dense", dense_weight)
    add(lexical, "lexical", lexical_weight)
    active_w = (dense_weight if dense else 0.0) + (lexical_weight if lexical else 0.0)
    denom = active_w / (rrf_k + 1)
    ordered = sorted(
        candidates.values(),
        key=lambda x: (-x["rrf_raw"], x.get("dense_rank", 10**9), x.get("lexical_rank", 10**9), x["row"]["chunk_id"]),
    )
    results: list[dict[str, Any]] = []
    for rank, item in enumerate(ordered[:top_k], 1):
        fusion = item["rrf_raw"] / denom if denom else 0.0
        row = item["row"]
        row.update(
            rank=rank,
            dense_rank=item.get("dense_rank"),
            lexical_rank=item.get("lexical_rank"),
            dense_score=item.get("dense_score"),
            lexical_score=item.get("lexical_score"),
            fusion_score=fusion,
            score=fusion,
            retrieval_method="hybrid",
        )
        results.append(row)
    return results


def _mark_single_channel(rows: list[dict[str, Any]], channel: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for rank, original in enumerate(rows, 1):
        row = dict(original)
        is_dense = channel == "dense"
        row.update(
            rank=rank,
            dense_rank=rank if is_dense else None,
            dense_score=row["score"] if is_dense else None,
            lexical_rank=None if is_dense else rank,
            lexical_score=None if is_dense else row["lexical_score"],
            fusion_score=None,
            retrieval_method=channel,
            score=row["score"] if is_dense else row["lexical_score"],
        )
        results.append(row)
    return results


# ---------------------------------------------------------------------------
# 2. Small-to-Big 相邻分块扩展与重叠边界去重
# ---------------------------------------------------------------------------


def dedupe_join(left: str, right: str) -> str:
    """拼接相邻文本块并去除切块边界重叠。"""
    left_s, right_s = left.rstrip(), right.lstrip()
    if not left_s or not right_s:
        return left_s or right_s
    max_ov = min(len(left_s), len(right_s), 1000)
    if max_ov >= 12:
        anchor = right_s[:12]
        pos = left_s.find(anchor, len(left_s) - max_ov)
        while pos != -1:
            if right_s.startswith(left_s[pos:]):
                return left_s + right_s[len(left_s) - pos :]
            pos = left_s.find(anchor, pos + 1)
    return left_s + "\n\n" + right_s


def neighbor_pairs(results: list[dict[str, Any]], window: int) -> list[tuple[str, int]]:
    if window <= 0 or not results:
        return []
    selected = {(r["version_id"], int(r["chunk_index"])) for r in results if r.get("version_id") and r.get("chunk_index") is not None}
    pairs: list[tuple[str, int]] = []
    seen = set(selected)
    for row in results:
        vid, idx = row.get("version_id"), row.get("chunk_index")
        if not vid or idx is None:
            continue
        for delta in range(-window, window + 1):
            key = (vid, int(idx) + delta)
            if delta and key[1] >= 0 and key not in seen:
                seen.add(key)
                pairs.append(key)
    return pairs


def expand_neighbors(
    results: list[dict[str, Any]],
    neighbors: dict[tuple[str, int], dict[str, Any]],
    window: int,
) -> None:
    """将命中的小块向同章节左右相邻文本块扩展，并同步页码与附件元数据。"""
    if window <= 0 or not results or not neighbors:
        return
    selected = {(r["version_id"], int(r["chunk_index"])) for r in results if r.get("version_id") and r.get("chunk_index") is not None}
    claimed: set[tuple[str, int]] = set()

    for row in results:
        vid, idx = row.get("version_id"), row.get("chunk_index")
        if not vid or idx is None:
            continue
        base, sec_path = int(idx), list(row.get("section_path") or [])
        if row.get("content_type") != "text" and not sec_path:
            continue

        text = row.get("text") or ""

        def collect_side(direction: int) -> list[dict[str, Any]]:
            nonlocal text
            collected: list[dict[str, Any]] = []
            for step in range(1, window + 1):
                key = (vid, base + direction * step)
                cand = neighbors.get(key)
                if (
                    key in selected
                    or key in claimed
                    or cand is None
                    or cand.get("content_type") != "text"
                    or list(cand.get("section_path") or []) != sec_path
                ):
                    break
                proposed = dedupe_join(cand.get("text") or "", text) if direction < 0 else dedupe_join(text, cand.get("text") or "")
                if len(proposed) > MAX_EXPANDED_CHARS:
                    break
                text = proposed
                collected.append(cand)
                claimed.add(key)
            return collected

        left, right = collect_side(-1), collect_side(1)
        if not left and not right:
            continue

        merged = [*reversed(left), row, *right]
        row.setdefault("matched_text", row.get("text") or "")
        row["text"] = text
        if pages := sorted({int(p) for m in merged for p in (m.get("pages") or []) if p is not None}):
            row.update(pages=pages, page_start=pages[0], page_end=pages[-1])
        row["block_refs"] = [ref for m in merged for ref in (m.get("block_refs") or [])]
        row["image_paths"] = list(dict.fromkeys(p for m in merged for p in (m.get("image_paths") or [])))
        row["image_files"] = list(dict.fromkeys(p for m in merged for p in (m.get("image_files") or [])))
        row["formula_group"] = any(bool(m.get("formula_group")) for m in merged)
        row["expanded_chunk_ids"] = [m["chunk_id"] for m in merged]
        row["neighbor_count"] = len(merged) - 1


# ---------------------------------------------------------------------------
# 3. HybridRetriever（主检索引擎）
# ---------------------------------------------------------------------------


def _validate_query(
    query: str, top_k: int, content_type: str | None, min_score: float | None,
    mode: str, strategy: str, candidate_k: int | None,
    dense_weight: float, lexical_weight: float, rrf_k: int, neighbor_window: int,
) -> None:
    if not query or not query.strip():
        raise ValueError("查询不能为空")
    if not 1 <= top_k <= 1000:
        raise ValueError("top_k 必须是 1 到 1000 的整数")
    if content_type is not None and content_type not in CONTENT_TYPES:
        raise ValueError("content_type 必须是 text、table 或 figure")
    if min_score is not None and (strategy == "lexical" or not -1 <= min_score <= 1):
        raise ValueError("min_score 仅适用于含向量通道的检索，且必须在 -1 到 1 之间")
    if mode not in VECTOR_MODES or strategy not in STRATEGIES:
        raise ValueError("mode 或 strategy 参数无效")
    if candidate_k is not None and not top_k <= candidate_k <= 1000:
        raise ValueError("candidate_k 必须是不小于 top_k 且不超过 1000 的整数")
    if dense_weight < 0 or lexical_weight < 0 or (strategy == "hybrid" and dense_weight == lexical_weight == 0):
        raise ValueError("检索权重必须非负，且 hybrid 模式至少一个权重大于 0")
    if not 1 <= rrf_k <= 10000 or not 0 <= neighbor_window <= MAX_NEIGHBOR_WINDOW:
        raise ValueError("rrf_k 或 neighbor_window 超出有效范围")


def _vector_literal(value: Any) -> str:
    vec = np.asarray(value, dtype=np.float32)
    if vec.shape != (1024,) or not np.all(np.isfinite(vec)):
        raise ValueError("查询向量必须是有限数值的 1024 维向量")
    return "[" + ",".join(str(float(x)) for x in vec) + "]"


def _decorate_results(results: list[dict[str, Any]]) -> None:
    for row in results:
        meta = row.get("chunk_metadata") or {}
        if meta.get("source_url"):
            row.update(source_url=meta["source_url"], pages=[])
        for field in ("source_pdf", "source_json", "markdown_path"):
            resolved = resolve_source(row.get(field))
            row[field] = str(resolved) if resolved else None
        row["image_files"] = [str(r) for p in row.get("image_files", []) if (r := resolve_source(p)) is not None]
        row["canonical_title"] = row.get("canonical_title") or row.get("title")


def _fetch_current_run(cursor) -> dict[str, Any] | None:
    cursor.execute(
        f"""SELECT r.run_id, r.model_id, r.expected_rows, r.manifest,
                   r.chunks_sha256, r.vectors_sha256, m.model_identity,
                   m.dimension, m.normalized, m.metric, m.embedding_version
            FROM {SCHEMA}.embedding_runs r
            JOIN {SCHEMA}.embedding_models m ON m.model_id = r.model_id
            WHERE r.is_current AND r.status = 'ready' AND r.completed_at IS NOT NULL"""
    )
    return cursor.fetchone()


class HybridRetriever:
    """本地混合检索引擎（由 AppContainer 托管生命周期）。"""

    def __init__(self, config: DatabaseConfig | None = None) -> None:
        self.config = config or DatabaseConfig.load()
        self._encoder: Any = None
        self._model_id: str | None = None
        self._encoding_config: dict[str, Any] | None = None
        self._closed = False
        self._lock = threading.Lock()
        self._catalog_lock = threading.Lock()
        self._catalog_run: str | None = None
        self._catalog: list[dict[str, Any]] = []

    def _documents(self, cursor, run: dict[str, Any]) -> list[dict[str, Any]]:
        with self._catalog_lock:
            if self._catalog_run == run["run_id"]:
                return list(self._catalog)
        cursor.execute(
            f"""SELECT v.version_id AS document_id, v.version_id,
                       d.document_id::text AS logical_document_id,
                       v.source_file, v.title_snapshot AS title,
                       d.canonical_title, v.version_label, v.publication_status,
                       COALESCE((SELECT array_agg(a.alias ORDER BY a.alias)
                                 FROM {SCHEMA}.document_aliases a
                                 WHERE a.document_id = d.document_id AND a.review_status = 'approved'),
                                ARRAY[]::text[]) AS aliases
                FROM {SCHEMA}.document_versions v
                JOIN {SCHEMA}.documents d ON d.document_id = v.document_id
                WHERE EXISTS (
                    SELECT 1 FROM {SCHEMA}.chunks c
                    JOIN {SCHEMA}.chunk_embeddings e USING(chunk_id)
                    WHERE c.version_id = v.version_id AND e.run_id = %s)
                ORDER BY v.version_id""",
            (run["run_id"],),
        )
        rows = cursor.fetchall()
        with self._catalog_lock:
            self._catalog, self._catalog_run = rows, run["run_id"]
            return list(rows)

    def _encode_query(self, run: dict[str, Any], manifest: dict[str, Any], query: str) -> str:
        with self._lock:
            if self._closed:
                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "检索器已经关闭")
            if self._model_id != run["model_id"] or self._encoding_config != manifest["config"]:
                self._release_encoder()
                overrides: dict[str, Any] = {}
                if str(manifest["config"].get("device", "")).startswith("cuda"):
                    try:
                        import torch

                        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 1800 * 1024 * 1024:
                            logger.info("可用显存不足 1.8 GB，查询编码自动回退到 CPU")
                            overrides["device"] = "cpu"
                    except (ImportError, RuntimeError):
                        overrides["device"] = "cpu"
                from ..client.embedding_client import QueryEncoder

                self._encoder = QueryEncoder(manifest=manifest, **overrides)
                self._model_id, self._encoding_config = run["model_id"], dict(manifest["config"])
            return _vector_literal(self._encoder.encode(query))

    @staticmethod
    def _auto_scope(query: str, catalog: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None, str | None]:
        """问题明确指向单份资料且非对比问题时，自动收窄检索范围。"""
        matched = match_query_documents(query, catalog)
        if not matched or is_comparison_question(query) or has_multiple_document_references(query):
            return matched, None, None
        logical_ids = {d["logical_document_id"] for d in matched}
        if len(logical_ids) != 1:
            return matched, None, None
        versions = [d for d in catalog if d["logical_document_id"] in logical_ids]
        labels = [
            d for d in versions
            if d.get("version_label")
            and re.search(rf"(?<![A-Za-z0-9.]){re.escape(str(d['version_label']).strip())}(?![A-Za-z0-9.])", query, re.IGNORECASE)
        ]
        if len(labels) == 1:
            return matched, labels[0]["version_id"], "explicit_version"
        if len(versions) == 1:
            return matched, versions[0]["version_id"], "explicit_document_name"
        current = [d for d in versions if d["publication_status"] == "current"]
        if len(current) == 1:
            return matched, current[0]["version_id"], "verified_current_version"
        return matched, next(iter(logical_ids)), "all_versions_status_uncertain"

    @staticmethod
    def _ensure_matched_docs(
        cursor,
        run: dict[str, Any],
        results: list[dict[str, Any]],
        matched_docs: list[dict[str, Any]],
        *,
        query: str,
        vector: str | None,
        lexical_terms: list[Any],
        options: dict[str, Any],
        strategy: str,
        mode: str,
        top_k: int,
        rrf_k: int,
        dense_weight: float,
        lexical_weight: float,
        use_dense: bool,
        use_lexical: bool,
    ) -> list[dict[str, Any]]:
        """多文档对比保底：查询明确命中 2..top_k 份不同文档时，确保每份文档至少保留 1 条原文进入 Top-K。"""
        by_lid = {str(d["logical_document_id"]): d for d in matched_docs if d.get("logical_document_id")}
        if not 2 <= len(by_lid) <= top_k:
            return results
        present = {str(r.get("logical_document_id") or "") for r in results}
        missing = [doc for lid, doc in by_lid.items() if lid not in present]
        if not missing:
            return results

        kept = list(results)
        for doc in missing:
            doc_opts = {**options, "document_id": doc["version_id"]}
            doc_dense = vector_search(cursor, run, vector, 1, mode=mode, **doc_opts) if use_dense and vector else []
            doc_lex = keyword_search(cursor, run, "" if lexical_terms else query, 1, terms=lexical_terms, **doc_opts) if use_lexical else []
            if strategy == "hybrid":
                picked = rrf_fuse(doc_dense, doc_lex, top_k=1, rrf_k=rrf_k, dense_weight=dense_weight, lexical_weight=lexical_weight)
            elif strategy == "lexical":
                picked = _mark_single_channel(doc_lex[:1], "lexical")
            else:
                picked = _mark_single_channel(doc_dense[:1], "dense")
            if not picked or any(r["chunk_id"] == picked[0]["chunk_id"] for r in kept):
                continue
            if len(kept) >= top_k:
                counts: dict[str, int] = {}
                for r in kept:
                    lid = str(r.get("logical_document_id") or "")
                    counts[lid] = counts.get(lid, 0) + 1
                drop_idx = next(
                    (i for i in range(len(kept) - 1, -1, -1) if counts.get(str(kept[i].get("logical_document_id") or ""), 0) > 1),
                    len(kept) - 1,
                )
                kept.pop(drop_idx)
            kept.append(picked[0])
        return [{**r, "rank": i} for i, r in enumerate(kept[:top_k], 1)]

    def list_documents(self) -> list[dict[str, str]]:
        """返回当前就绪批次中的去重文档清单。"""
        if self._closed:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "检索器已经关闭")
        with self.config.connect() as conn, conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SET TRANSACTION READ ONLY")
            run = _fetch_current_run(cursor)
            if run is None:
                return []
            catalog = self._documents(cursor, run)

        seen: set[str] = set()
        items: list[dict[str, str]] = []
        for doc in sorted(catalog, key=lambda d: str(d.get("source_file") or "")):
            sf = str(doc.get("source_file") or "").strip()
            if not sf or sf in seen:
                continue
            seen.add(sf)
            items.append({
                "source_file": sf,
                "title": str(doc.get("canonical_title") or doc.get("title") or sf).strip(),
                "version_id": str(doc.get("version_id") or ""),
            })
        return items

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
        strategy: str | None = None,
        candidate_k: int | None = None,
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        rrf_k: int = DEFAULT_RRF_K,
        auto_scope: bool = True,
        bilingual: bool = True,
        neighbor_window: int = DEFAULT_NEIGHBOR_WINDOW,
    ) -> dict[str, Any]:
        """在单个只读 REPEATABLE READ 快照内执行双路召回、RRF 融合与邻块扩展。"""
        if self._closed:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "检索器已经关闭")
        effective_strategy = strategy or "hybrid"
        _validate_query(
            query, top_k, content_type, min_score, mode, effective_strategy,
            candidate_k, dense_weight, lexical_weight, rrf_k, neighbor_window,
        )
        started = perf_counter()
        pool = candidate_k or min(1000, max(20, top_k * 4))
        options = {"content_type": content_type, "document_id": document_id, "source_file": source_file}
        actual_strategy, actual_mode = effective_strategy, mode
        dense_rows: list[dict[str, Any]] = []
        lexical_rows: list[dict[str, Any]] = []
        matched_docs: list[dict[str, Any]] = []
        scope_reason: str | None = None

        with self.config.connect() as conn, conn.cursor(row_factory=dict_row) as cursor:
            cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            cursor.execute(
                "SELECT n.nspname AS name, e.extversion FROM pg_extension e "
                "JOIN pg_namespace n ON n.oid = e.extnamespace WHERE e.extname = 'vector'"
            )
            ext = cursor.fetchone()
            if ext is None:
                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "数据库缺少 pgvector 扩展，请先执行数据库初始化")
            cursor.execute(sql.SQL(f"SET LOCAL search_path TO {SCHEMA}, {{}}, pg_catalog").format(sql.Identifier(ext["name"])))

            run = _fetch_current_run(cursor)
            if run is None:
                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "没有可检索的当前 ready 批次，请先完成知识库向量导入")
            manifest = run.get("manifest")
            if not isinstance(manifest, dict) or not manifest.get("config") or run["dimension"] != 1024 or manifest.get("cache_namespace") != run["model_id"]:
                raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "当前批次 manifest 或模型身份无效")
            catalog = self._documents(cursor, run)

            if auto_scope and not document_id and not source_file:
                matched_docs, scoped_id, scope_reason = self._auto_scope(query, catalog)
                if scoped_id:
                    options["document_id"] = scoped_id

            scoped = bool(options["document_id"] or options["source_file"])
            lexical_terms = build_lexical_terms(query, scoped=scoped, bilingual=bilingual) if effective_strategy in ("hybrid", "lexical") else []
            lexical_query = prepare_lexical_query(query, terms=lexical_terms) if effective_strategy in ("hybrid", "lexical") else None

            cursor.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_schema = %s AND table_name = 'chunks' AND column_name = 'search_tsv'",
                (SCHEMA,),
            )
            lexical_ready = cursor.fetchone() is not None
            if effective_strategy in ("hybrid", "lexical") and not lexical_ready:
                if effective_strategy == "lexical":
                    raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "数据库尚未建立词法索引，请先执行数据库初始化")
                actual_strategy = "dense_fallback_no_lexical_index"

            use_dense = effective_strategy == "dense" or actual_strategy.startswith("dense_fallback") or (effective_strategy == "hybrid" and dense_weight > 0)
            use_lexical = lexical_ready and (effective_strategy == "lexical" or (effective_strategy == "hybrid" and lexical_weight > 0))
            channel_k = pool if effective_strategy == "hybrid" else top_k

            if use_dense:
                vector = self._encode_query(run, manifest, query)
                if mode == "hnsw":
                    cursor.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(100, pool)),))
                    ver = tuple(int(m.group(0)) if (m := re.match(r"\d+", p)) else 0 for p in str(ext["extversion"]).split(".")[:3])
                    if ver >= (0, 8, 0):
                        cursor.execute("SET LOCAL hnsw.iterative_scan = 'strict_order'")
                dense_rows = vector_search(cursor, run, vector, channel_k, mode=mode, **options)
                if mode == "hnsw" and len(dense_rows) < channel_k:
                    dense_rows = vector_search(cursor, run, vector, channel_k, mode="exact", **options)
                    actual_mode = "exact_fallback"

            if use_lexical:
                lexical_rows = keyword_search(cursor, run, "" if lexical_terms else query, channel_k, terms=lexical_terms, **options)

            if effective_strategy == "hybrid" and actual_strategy == "hybrid":
                results = rrf_fuse(dense_rows, lexical_rows, top_k=pool, rrf_k=rrf_k, dense_weight=dense_weight, lexical_weight=lexical_weight)
                if min_score is not None:
                    results = [r for r in results if r.get("dense_score") is not None and r["dense_score"] >= min_score]
                results = [{**r, "rank": i} for i, r in enumerate(results[:top_k], 1)]
            elif effective_strategy == "lexical":
                results = _mark_single_channel(lexical_rows[:top_k], "lexical")
            else:
                if min_score is not None:
                    dense_rows = [r for r in dense_rows if r["score"] >= min_score]
                results = _mark_single_channel(dense_rows[:top_k], "dense")

            if not scoped and top_k >= 2 and matched_docs:
                results = self._ensure_matched_docs(
                    cursor, run, results, matched_docs,
                    query=query, vector=vector if use_dense else None,
                    lexical_terms=lexical_terms, options=options,
                    strategy=actual_strategy if effective_strategy == "hybrid" else effective_strategy,
                    mode=mode, top_k=top_k, rrf_k=rrf_k,
                    dense_weight=dense_weight, lexical_weight=lexical_weight,
                    use_dense=use_dense, use_lexical=use_lexical,
                )

            if neighbor_window > 0 and results:
                if pairs := neighbor_pairs(results, neighbor_window):
                    expand_neighbors(results, fetch_neighbor_chunks(cursor, run, pairs), neighbor_window)

        _decorate_results(results)
        return {
            "retrieval_version": RETRIEVAL_VERSION,
            "query": query,
            "run_id": run["run_id"],
            "model_id": run["model_id"],
            "strategy": actual_strategy,
            "mode": "lexical" if effective_strategy == "lexical" else actual_mode,
            "top_k": top_k,
            "candidate_k": channel_k,
            "neighbor_window": neighbor_window,
            "min_score": min_score,
            "filters": options,
            "scope_reason": scope_reason,
            "matched_documents": [{k: d[k] for k in ("document_id", "source_file", "canonical_title")} for d in matched_docs],
            "bilingual": bilingual,
            "lexical_query": lexical_query,
            "channel_counts": {"dense": len(dense_rows), "lexical": len(lexical_rows)},
            "active_channels": [n for n, rows in (("dense", dense_rows), ("lexical", lexical_rows)) if rows],
            "fusion": (
                {"method": "rrf", "rrf_k": rrf_k, "dense_weight": dense_weight, "lexical_weight": lexical_weight}
                if effective_strategy == "hybrid" and actual_strategy == "hybrid"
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
        with self._lock:
            self._release_encoder()
            self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise AppError(ErrorCode.SERVICE_UNAVAILABLE, "检索器已经关闭")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
