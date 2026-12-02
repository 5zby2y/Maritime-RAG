-- Maritime-RAG V2-Lite (8 business tables).
-- For a fresh maritime_rag PostgreSQL database with pgvector.
-- Initialized once with: python src/run.py database --init.
-- 8 business tables, no historical migration tables.
CREATE SCHEMA IF NOT EXISTS maritime_rag_v2_lite;
DO $$
DECLARE extension_schema text;
BEGIN
    SELECT n.nspname INTO extension_schema
    FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname='vector';
    IF extension_schema IS NULL THEN
        RAISE EXCEPTION 'pgvector extension is not installed';
    END IF;
    PERFORM set_config('search_path', 'maritime_rag_v2_lite,' || quote_ident(extension_schema) || ',pg_catalog', true);
END $$;

-- 1. Logical document.
CREATE TABLE maritime_rag_v2_lite.documents (
    document_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    catalog_key text UNIQUE CHECK (catalog_key IS NULL OR length(btrim(catalog_key)) > 0),
    canonical_title text NOT NULL CHECK (length(btrim(canonical_title)) > 0),
    source_type text NOT NULL CHECK (source_type IN ('pdf', 'webpage', 'text')),
    authority text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- 2. Source content identity / publication edition.
CREATE TABLE maritime_rag_v2_lite.document_versions (
    version_id text PRIMARY KEY CHECK (length(btrim(version_id)) > 0),
    document_id uuid NOT NULL REFERENCES maritime_rag_v2_lite.documents(document_id) ON DELETE RESTRICT,
    source_file text NOT NULL CHECK (length(btrim(source_file)) > 0),
    source_pdf text,
    source_json text,
    markdown_path text,
    source_sha256 text CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    title_snapshot text NOT NULL DEFAULT '',
    author text NOT NULL DEFAULT '',
    version_label text,
    language text NOT NULL DEFAULT 'und',
    page_count integer CHECK (page_count > 0),
    parser_version text,
    published_on date,
    effective_from date,
    effective_until date,
    publication_status text NOT NULL DEFAULT 'unknown'
       CHECK (publication_status IN ('unknown','current','superseded','withdrawn')),
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK (effective_until IS NULL OR effective_from IS NULL OR effective_until >= effective_from)
);
CREATE INDEX document_versions_document_idx ON maritime_rag_v2_lite.document_versions (document_id);

-- 3. Names and authority identifiers; alias does NOT have global uniqueness.
CREATE TABLE maritime_rag_v2_lite.document_aliases (
    document_id uuid NOT NULL REFERENCES maritime_rag_v2_lite.documents(document_id) ON DELETE CASCADE,
    alias text NOT NULL CHECK (length(btrim(alias)) > 0),
    normalized_alias text NOT NULL CHECK (length(btrim(normalized_alias)) > 0),
    alias_type text NOT NULL DEFAULT 'other'
      CHECK (alias_type IN ('official','short','identifier','translation','filename','other')),
    language text NOT NULL DEFAULT 'und',
    source text NOT NULL DEFAULT 'manual',
    review_status text NOT NULL DEFAULT 'approved'
      CHECK (review_status IN ('pending','approved','rejected')),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, normalized_alias)
);
CREATE INDEX document_aliases_lookup_idx ON maritime_rag_v2_lite.document_aliases (normalized_alias)
    WHERE review_status = 'approved';
COMMENT ON TABLE maritime_rag_v2_lite.document_aliases IS 'App computes normalized_alias (NFKC/casefold/whitespace); multiple matching docs must not be silently disambiguated.';

-- 4-5. Media and searchable chunks; source assets remain on disk.
CREATE TABLE maritime_rag_v2_lite.document_assets (
    asset_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version_id text NOT NULL REFERENCES maritime_rag_v2_lite.document_versions(version_id) ON DELETE CASCADE,
    page_num integer NOT NULL CHECK (page_num > 0),
    image_path text NOT NULL CHECK (length(btrim(image_path)) > 0),
    image_file text,
    kind text NOT NULL DEFAULT 'image',
    caption text NOT NULL DEFAULT '',
    bbox jsonb CHECK (jsonb_typeof(bbox) = 'array' AND jsonb_array_length(bbox) = 4),
    width integer CHECK (width > 0),
    height integer CHECK (height > 0),
    extraction_method text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (version_id, image_path)
);
CREATE INDEX document_assets_page_idx ON maritime_rag_v2_lite.document_assets (version_id, page_num);
COMMENT ON TABLE maritime_rag_v2_lite.document_assets IS '原始图片、合并图、扫描页的文件引用；图片文件继续保存在 assets/。';


CREATE OR REPLACE FUNCTION maritime_rag_v2_lite.fts_tokenize(input_text text)
RETURNS text
LANGUAGE sql
IMMUTABLE
STRICT
PARALLEL SAFE
AS $fn$
    SELECT COALESCE(
        string_agg(
            CASE
                WHEN tok ~ '^[\u4e00-\u9fff]{2,}$' THEN (
                    SELECT string_agg(substr(tok, i, 2), ' ')
                    FROM generate_series(1, char_length(tok) - 1) AS g(i)
                )
                ELSE tok
            END,
            ' '
        ),
        ''
    )
    FROM regexp_matches(
        COALESCE(input_text, ''),
        '[\u4e00-\u9fff]+|[A-Za-z0-9]+(?:[._:/-][A-Za-z0-9]+)*',
        'g'
    ) AS m(arr)
    CROSS JOIN LATERAL (SELECT arr[1] AS tok) AS t;
$fn$;
COMMENT ON FUNCTION maritime_rag_v2_lite.fts_tokenize(text) IS '中英数字边界拆分 + CJK 双字滑窗（bigram），使 PostgreSQL simple 全文索引无需外部插件即可支持中文固定名词与短语检索。';

CREATE TABLE maritime_rag_v2_lite.chunks (
    chunk_id text PRIMARY KEY CHECK (length(btrim(chunk_id)) > 0),
    version_id text NOT NULL REFERENCES maritime_rag_v2_lite.document_versions(version_id) ON DELETE CASCADE,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    chunker_version text NOT NULL,
    content_type text NOT NULL CHECK (content_type IN ('text', 'table', 'figure')),
    text text NOT NULL CHECK (length(btrim(text)) > 0),
    embedding_text text NOT NULL CHECK (length(btrim(embedding_text)) > 0),
    embedding_text_sha256 text NOT NULL CHECK (embedding_text_sha256 ~ '^[0-9a-f]{64}$'),
    section text NOT NULL DEFAULT '',
    subsection text NOT NULL DEFAULT '',
    section_path jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(section_path) = 'array'),
    page_start integer NOT NULL CHECK (page_start > 0),
    page_end integer NOT NULL CHECK (page_end >= page_start),
    pages jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(pages) = 'array'),
    token_count integer NOT NULL CHECK (token_count > 0),
    token_count_mode text NOT NULL,
    tokenizer_model text,
    overlap_tokens integer NOT NULL DEFAULT 0 CHECK (overlap_tokens >= 0),
    short_chunk boolean NOT NULL DEFAULT false,
    formula_group boolean NOT NULL DEFAULT false,
    split_reason text,
    image_paths jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(image_paths) = 'array'),
    image_files jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(image_files) = 'array'),
    table_ids jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(table_ids) = 'array'),
    table_row_start integer CHECK (table_row_start >= 0),
    table_row_end integer CHECK (table_row_end >= table_row_start),
    table_headers jsonb CHECK (jsonb_typeof(table_headers) = 'array'),
    block_refs jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(block_refs) = 'array'),
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    search_tsv tsvector GENERATED ALWAYS AS
        (to_tsvector('pg_catalog.simple'::regconfig, maritime_rag_v2_lite.fts_tokenize(embedding_text))) STORED,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (chunk_id, embedding_text_sha256),
    CHECK ((table_row_start IS NULL) = (table_row_end IS NULL))
);
CREATE INDEX chunks_document_page_idx ON maritime_rag_v2_lite.chunks (version_id, page_start);
CREATE INDEX chunks_content_type_idx ON maritime_rag_v2_lite.chunks (content_type);
COMMENT ON TABLE maritime_rag_v2_lite.chunks IS '结构化文本块，保留页码、表格、图片关联和解析来源。';
COMMENT ON COLUMN maritime_rag_v2_lite.chunks.embedding_text_sha256 IS '对实际向量化的 embedding_text UTF-8 字节计算 SHA-256；防止向量关联到不同文本。';


CREATE INDEX chunks_search_tsv_gin_idx
    ON maritime_rag_v2_lite.chunks USING gin (search_tsv);
CREATE INDEX chunks_version_position_idx
    ON maritime_rag_v2_lite.chunks (version_id, chunker_version, chunk_index);

-- 6-8. Embedding model / publication run / indexed vector entries.
CREATE TABLE maritime_rag_v2_lite.embedding_models (
    model_id text PRIMARY KEY CHECK (model_id ~ '^[0-9a-f]{64}$'),
    model_name text NOT NULL,
    dimension integer NOT NULL DEFAULT 1024 CHECK (dimension = 1024),
    normalized boolean NOT NULL DEFAULT true CHECK (normalized),
    metric text NOT NULL DEFAULT 'inner_product' CHECK (metric = 'inner_product'),
    embedding_version text NOT NULL,
    model_identity jsonb NOT NULL CHECK (jsonb_typeof(model_identity) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE maritime_rag_v2_lite.embedding_models IS '模型身份及推理配置；model_id 对应 manifest.cache_namespace，区分不同版本的向量空间。';


CREATE TABLE maritime_rag_v2_lite.embedding_runs (
    run_id text PRIMARY KEY CHECK (length(btrim(run_id)) > 0),
    model_id text NOT NULL REFERENCES maritime_rag_v2_lite.embedding_models(model_id),
    source_run_path text NOT NULL,
    expected_rows bigint NOT NULL CHECK (expected_rows > 0),
    chunks_sha256 text NOT NULL CHECK (chunks_sha256 ~ '^[0-9a-f]{64}$'),
    vectors_sha256 text NOT NULL CHECK (vectors_sha256 ~ '^[0-9a-f]{64}$'),
    status text NOT NULL DEFAULT 'loading' CHECK (status IN ('loading', 'ready', 'failed')),
    is_current boolean NOT NULL DEFAULT false,
    manifest jsonb NOT NULL CHECK (jsonb_typeof(manifest) = 'object'),
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    UNIQUE (run_id, model_id),
    CHECK (NOT is_current OR (status = 'ready' AND completed_at IS NOT NULL)),
    CHECK (status <> 'ready' OR completed_at IS NOT NULL)
);
CREATE UNIQUE INDEX embedding_runs_one_current_idx ON maritime_rag_v2_lite.embedding_runs (is_current) WHERE is_current;
CREATE INDEX embedding_runs_model_status_idx ON maritime_rag_v2_lite.embedding_runs (model_id, status);
COMMENT ON TABLE maritime_rag_v2_lite.embedding_runs IS '入库批次：数据完整后才标记 ready，并切换 is_current；保留历史批次供回滚。';


CREATE TABLE maritime_rag_v2_lite.chunk_embeddings (
    run_id text NOT NULL,
    model_id text NOT NULL,
    chunk_id text NOT NULL,
    embedding_text_sha256 text NOT NULL,
    vector_row bigint NOT NULL CHECK (vector_row >= 0),
    embedding vector(1024) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, chunk_id),
    UNIQUE (run_id, vector_row),
    FOREIGN KEY (run_id, model_id) REFERENCES maritime_rag_v2_lite.embedding_runs(run_id, model_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id, embedding_text_sha256) REFERENCES maritime_rag_v2_lite.chunks(chunk_id, embedding_text_sha256) ON DELETE CASCADE,
    CHECK (vector_norm(embedding) BETWEEN 0.99 AND 1.01)
);
CREATE INDEX chunk_embeddings_chunk_idx ON maritime_rag_v2_lite.chunk_embeddings (chunk_id);
CREATE INDEX chunk_embeddings_model_idx ON maritime_rag_v2_lite.chunk_embeddings (model_id);
CREATE INDEX chunk_embeddings_hnsw_idx ON maritime_rag_v2_lite.chunk_embeddings USING hnsw (embedding vector_ip_ops);
COMMENT ON TABLE maritime_rag_v2_lite.chunk_embeddings IS '1024 维归一化 BGE-M3 dense 向量；每行与一个文本块和模型批次对应。';
COMMENT ON COLUMN maritime_rag_v2_lite.chunk_embeddings.vector_row IS '对应 vectors.npy 与已发布 chunks.jsonl 的从零开始的行号。';
COMMENT ON INDEX maritime_rag_v2_lite.chunk_embeddings_hnsw_idx IS '内积近似检索索引；检索时必须过滤到指定 ready 批次，避免混用模型或历史向量。';

