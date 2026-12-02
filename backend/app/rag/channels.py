"""PostgreSQL dense/lexical retrieval channels and Reciprocal Rank Fusion."""

from __future__ import annotations

DEFAULT_RRF_K = 60

_RESULT_COLUMNS = """c.chunk_id, v.version_id AS document_id, v.version_id,
    d.document_id::text AS logical_document_id, d.canonical_title,
    v.version_label, v.publication_status, c.chunk_index, c.content_type,
    c.text, c.embedding_text, c.section, c.subsection, c.section_path,
    c.page_start, c.page_end, c.pages, c.image_paths, c.image_files,
    c.table_ids, c.table_headers, c.table_row_start, c.table_row_end,
    c.block_refs, c.metadata AS chunk_metadata, c.formula_group,
    c.split_reason, v.title_snapshot AS title, v.author, v.source_file, v.source_pdf,
    v.source_json, v.markdown_path"""


def _filter_parts(
    run: dict,
    *,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
) -> tuple[list[str], dict]:
    conditions = ["e.run_id = %(run_id)s", "e.model_id = %(model_id)s"]
    params = {"run_id": run["run_id"], "model_id": run["model_id"]}
    for column, name, value in (
        ("c.content_type", "content_type", content_type),
        (
            "(v.version_id = %(document_id)s OR d.document_id::text = %(document_id)s)",
            "document_id",
            document_id,
        ),
        ("v.source_file", "source_file", source_file),
    ):
        if value is not None:
            conditions.append(
                column if name == "document_id" else f"{column} = %({name})s"
            )
            params[name] = value
    return conditions, params


def vector_search(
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


def keyword_search(
    cursor,
    run: dict,
    query: str,
    top_k: int,
    *,
    content_type: str | None,
    document_id: str | None,
    source_file: str | None,
    terms: list | None = None,
) -> list[dict]:
    """Lexical retrieval with true corpus-IDF Okapi BM25 over PostgreSQL GIN search_tsv.

    When structured ``terms`` (from ``build_lexical_terms``) are provided, computes
    exact Okapi BM25 (k1=1.2, b=0.75) using live corpus document frequencies (IDF)
    and phrase/term weights inside a single GIN-indexed PostgreSQL query.
    """
    conditions, params = _filter_parts(
        run, content_type=content_type, document_id=document_id, source_file=source_file
    )
    where = " AND ".join(conditions)

    if terms:
        ords = list(range(1, len(terms) + 1))
        tsqs = [t.tsquery for t in terms]
        weights = [float(t.weight) for t in terms]
        params.update(ords=ords, tsqs=tsqs, weights=weights, top_k=top_k)
        cursor.execute(
            f"""
            WITH q_terms(ord, tsq_text, weight) AS (
                SELECT * FROM unnest(%(ords)s::int[], %(tsqs)s::text[], %(weights)s::float8[])
            ),
            parsed_terms AS MATERIALIZED (
                SELECT ord, to_tsquery('pg_catalog.simple', tsq_text) AS tsq, weight
                FROM q_terms
                WHERE tsq_text <> ''
            ),
            corpus_stats AS MATERIALIZED (
                SELECT
                    GREATEST(count(*), 1)::float8 AS total_docs,
                    GREATEST(AVG(c.token_count), 1.0)::float8 AS avgdl
                FROM maritime_rag_v2_lite.chunk_embeddings e
                JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id = e.chunk_id
                JOIN maritime_rag_v2_lite.document_versions v ON v.version_id = c.version_id
                JOIN maritime_rag_v2_lite.documents d ON d.document_id = v.document_id
                WHERE {where}
            ),
            term_matches AS MATERIALIZED (
                SELECT
                    pt.ord,
                    pt.weight,
                    c.chunk_id,
                    e.vector_row,
                    c.token_count::float8 AS dl,
                    GREATEST(ts_rank_cd(c.search_tsv, pt.tsq, 0)::float8, 0.1) AS tf
                FROM parsed_terms pt
                JOIN maritime_rag_v2_lite.chunks c ON c.search_tsv @@ pt.tsq
                JOIN maritime_rag_v2_lite.chunk_embeddings e ON e.chunk_id = c.chunk_id
                JOIN maritime_rag_v2_lite.document_versions v ON v.version_id = c.version_id
                JOIN maritime_rag_v2_lite.documents d ON d.document_id = v.document_id
                WHERE {where}
            ),
            term_df AS (
                SELECT ord, count(*)::float8 AS df
                FROM term_matches
                GROUP BY ord
            ),
            ranked AS MATERIALIZED (
                SELECT
                    tm.chunk_id,
                    tm.vector_row,
                    SUM(
                        tm.weight
                        * LN(((cs.total_docs - td.df + 0.5) / (td.df + 0.5)) + 1.0)
                        * ((tm.tf * 2.2) / (tm.tf + 1.2 * (0.25 + 0.75 * (tm.dl / cs.avgdl))))
                    ) AS lexical_score
                FROM term_matches tm
                JOIN term_df td ON td.ord = tm.ord
                CROSS JOIN corpus_stats cs
                GROUP BY tm.chunk_id, tm.vector_row
                ORDER BY lexical_score DESC, tm.chunk_id
                LIMIT %(top_k)s
            )
            SELECT {_RESULT_COLUMNS}, r.vector_row, r.lexical_score
            FROM ranked r
            JOIN maritime_rag_v2_lite.chunks c ON c.chunk_id = r.chunk_id
            JOIN maritime_rag_v2_lite.document_versions v ON v.version_id = c.version_id
            JOIN maritime_rag_v2_lite.documents d ON d.document_id = v.document_id
            ORDER BY r.lexical_score DESC, c.chunk_id
            """,
            params,
        )
        return cursor.fetchall()

    if not query:
        return []
    params.update(query=query, top_k=top_k)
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


def fetch_neighbor_chunks(
    cursor,
    run: dict,
    pairs: list[tuple[str, int]],
) -> dict[tuple[str, int], dict]:
    """Fetch adjacent chunks by (version_id, chunk_index) within the active run."""
    if not pairs:
        return {}
    version_ids = [pair[0] for pair in pairs]
    chunk_indices = [pair[1] for pair in pairs]
    cursor.execute(
        f"""
        WITH requested AS (
            SELECT DISTINCT req.version_id, req.chunk_index
            FROM unnest(%(version_ids)s::text[], %(chunk_indices)s::integer[])
                AS req(version_id, chunk_index)
        )
        SELECT {_RESULT_COLUMNS}
        FROM requested req
        JOIN maritime_rag_v2_lite.chunks c
            ON c.version_id = req.version_id AND c.chunk_index = req.chunk_index
        JOIN maritime_rag_v2_lite.chunk_embeddings e
            ON e.chunk_id = c.chunk_id
           AND e.run_id = %(run_id)s
           AND e.model_id = %(model_id)s
        JOIN maritime_rag_v2_lite.document_versions v ON v.version_id = c.version_id
        JOIN maritime_rag_v2_lite.documents d ON d.document_id = v.document_id
        ORDER BY c.version_id, c.chunk_index
        """,
        {
            "run_id": run["run_id"],
            "model_id": run["model_id"],
            "version_ids": version_ids,
            "chunk_indices": chunk_indices,
        },
    )
    return {
        (row["version_id"], int(row["chunk_index"])): row for row in cursor.fetchall()
    }


def rrf_fuse(
    dense: list[dict],
    lexical: list[dict],
    *,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
    dense_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[dict]:
    """Fuse ranked dense and lexical lists with Reciprocal Rank Fusion (RRF)."""
    candidates: dict[str, dict] = {}

    def add(rows: list[dict], channel: str, weight: float) -> None:
        if weight <= 0:
            return
        for rank, original in enumerate(rows, 1):
            cid = original["chunk_id"]
            if cid not in candidates:
                candidates[cid] = {"row": dict(original), "rrf_raw": 0.0}
            entry = candidates[cid]
            entry["rrf_raw"] += weight / (rrf_k + rank)
            if channel == "dense":
                entry["dense_rank"] = rank
                entry["dense_score"] = original.get("score")
            else:
                entry["lexical_rank"] = rank
                entry["lexical_score"] = original.get("lexical_score")

    add(dense, "dense", dense_weight)
    add(lexical, "lexical", lexical_weight)
    active_weight = (dense_weight if dense else 0.0) + (
        lexical_weight if lexical else 0.0
    )
    denominator = active_weight / (rrf_k + 1)
    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -item["rrf_raw"],
            item.get("dense_rank", 10**9),
            item.get("lexical_rank", 10**9),
            item["row"]["chunk_id"],
        ),
    )
    results = []
    for rank, item in enumerate(ordered[:top_k], 1):
        row = item["row"]
        row.update(
            rank=rank,
            dense_rank=item.get("dense_rank"),
            lexical_rank=item.get("lexical_rank"),
            dense_score=item.get("dense_score"),
            lexical_score=item.get("lexical_score"),
            fusion_score=(item["rrf_raw"] / denominator if denominator else 0.0),
            retrieval_method="hybrid",
        )
        row["score"] = row["fusion_score"]
        results.append(row)
    return results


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
