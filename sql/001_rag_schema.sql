-- Maritime-RAG schema v1. Run via python -m src.database --init.
-- BGE-M3 uses normalized float32 dense vectors with 1024 dimensions.
-- All identifiers belong to the dedicated maritime_rag schema.

CREATE SCHEMA IF NOT EXISTS maritime_rag;

CREATE TABLE maritime_rag.documents (
    document_id text PRIMARY KEY CHECK (length(btrim(document_id)) > 0),
    source_file text NOT NULL CHECK (length(btrim(source_file)) > 0),
    source_pdf text,
    source_json text,
    markdown_path text,
    title text NOT NULL DEFAULT '',
    author text NOT NULL DEFAULT '',
    source_sha256 text CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    document_version text,
    page_count integer CHECK (page_count > 0),
    parser_version text,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_source_file_idx ON maritime_rag.documents (source_file);
CREATE INDEX documents_sha256_idx ON maritime_rag.documents (source_sha256);
COMMENT ON TABLE maritime_rag.documents IS '文档版本及来源；document_id 对应 chunks.jsonl 的 document_id，不按文件名合并不同版本。';
COMMENT ON COLUMN maritime_rag.documents.updated_at IS '写入程序更新文档时应同时更新此时间。';

CREATE TABLE maritime_rag.document_assets (
    asset_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL REFERENCES maritime_rag.documents(document_id) ON DELETE CASCADE,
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
    UNIQUE (document_id, image_path)
);
CREATE INDEX document_assets_page_idx ON maritime_rag.document_assets (document_id, page_num);
COMMENT ON TABLE maritime_rag.document_assets IS '原始图片、合并图、扫描页的文件引用；图片文件继续保存在 assets/。';

CREATE TABLE maritime_rag.chunks (
    chunk_id text PRIMARY KEY CHECK (length(btrim(chunk_id)) > 0),
    document_id text NOT NULL REFERENCES maritime_rag.documents(document_id) ON DELETE CASCADE,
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
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (chunk_id, embedding_text_sha256),
    UNIQUE (document_id, chunker_version, chunk_index),
    CHECK ((table_row_start IS NULL) = (table_row_end IS NULL))
);
CREATE INDEX chunks_document_page_idx ON maritime_rag.chunks (document_id, page_start);
CREATE INDEX chunks_content_type_idx ON maritime_rag.chunks (content_type);
COMMENT ON TABLE maritime_rag.chunks IS '结构化文本块，保留页码、表格、图片关联和解析来源。';
COMMENT ON COLUMN maritime_rag.chunks.embedding_text_sha256 IS '对实际向量化的 embedding_text UTF-8 字节计算 SHA-256；防止向量关联到不同文本。';

CREATE TABLE maritime_rag.embedding_models (
    model_id text PRIMARY KEY CHECK (model_id ~ '^[0-9a-f]{64}$'),
    model_name text NOT NULL,
    dimension integer NOT NULL DEFAULT 1024 CHECK (dimension = 1024),
    normalized boolean NOT NULL DEFAULT true CHECK (normalized),
    metric text NOT NULL DEFAULT 'inner_product' CHECK (metric = 'inner_product'),
    embedding_version text NOT NULL,
    model_identity jsonb NOT NULL CHECK (jsonb_typeof(model_identity) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now()
);
COMMENT ON TABLE maritime_rag.embedding_models IS '模型身份及推理配置；model_id 对应 manifest.cache_namespace，区分不同版本的向量空间。';

CREATE TABLE maritime_rag.embedding_runs (
    run_id text PRIMARY KEY CHECK (length(btrim(run_id)) > 0),
    model_id text NOT NULL REFERENCES maritime_rag.embedding_models(model_id),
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
CREATE UNIQUE INDEX embedding_runs_one_current_idx ON maritime_rag.embedding_runs (is_current) WHERE is_current;
CREATE INDEX embedding_runs_model_status_idx ON maritime_rag.embedding_runs (model_id, status);
COMMENT ON TABLE maritime_rag.embedding_runs IS '入库批次：数据完整后才标记 ready，并切换 is_current；保留历史批次供回滚。';

CREATE TABLE maritime_rag.chunk_embeddings (
    run_id text NOT NULL,
    model_id text NOT NULL,
    chunk_id text NOT NULL,
    embedding_text_sha256 text NOT NULL,
    vector_row bigint NOT NULL CHECK (vector_row >= 0),
    embedding vector(1024) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, chunk_id),
    UNIQUE (run_id, vector_row),
    FOREIGN KEY (run_id, model_id) REFERENCES maritime_rag.embedding_runs(run_id, model_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id, embedding_text_sha256) REFERENCES maritime_rag.chunks(chunk_id, embedding_text_sha256) ON DELETE CASCADE,
    CHECK (vector_norm(embedding) BETWEEN 0.99 AND 1.01)
);
CREATE INDEX chunk_embeddings_chunk_idx ON maritime_rag.chunk_embeddings (chunk_id);
CREATE INDEX chunk_embeddings_model_idx ON maritime_rag.chunk_embeddings (model_id);
CREATE INDEX chunk_embeddings_hnsw_idx ON maritime_rag.chunk_embeddings USING hnsw (embedding vector_ip_ops);
COMMENT ON TABLE maritime_rag.chunk_embeddings IS '1024 维归一化 BGE-M3 dense 向量；每行与一个文本块和模型批次对应。';
COMMENT ON COLUMN maritime_rag.chunk_embeddings.vector_row IS '对应 vectors.npy 与已发布 chunks.jsonl 的从零开始的行号。';
COMMENT ON INDEX maritime_rag.chunk_embeddings_hnsw_idx IS '内积近似检索索引；检索时必须过滤到指定 ready 批次，避免混用模型或历史向量。';
