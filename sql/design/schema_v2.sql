-- Maritime-RAG 数据库改进方案；PostgreSQL 17 + pgvector 0.8.x。
-- 独立设计，当前运行代码尚未切换；部署前阅读 README.md。
-- 不属于 NNN_*.sql 迁移，不能替代原来的 001～003。
-- 只在不存在 maritime_rag_v2 的数据库中安装；依赖已安装的 vector 扩展。
BEGIN;
CREATE SCHEMA maritime_rag_v2;
COMMENT ON SCHEMA maritime_rag_v2 IS '新表结构设计；历史数据迁移和应用适配另行实施。';
DO $$
DECLARE extension_schema text;
BEGIN
    SELECT n.nspname INTO extension_schema FROM pg_extension e
      JOIN pg_namespace n ON n.oid = e.extnamespace WHERE e.extname = 'vector';
    IF extension_schema IS NULL THEN RAISE EXCEPTION '请先安装 vector 扩展'; END IF;
    PERFORM set_config('search_path', 'maritime_rag_v2,' || quote_ident(extension_schema) || ',pg_catalog', true);
END $$;

-- 资料与检索核心：11 张表。
CREATE TABLE maritime_rag_v2.documents (
    document_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    catalog_key text UNIQUE CHECK (length(btrim(catalog_key)) > 0),
    canonical_title text NOT NULL CHECK (length(btrim(canonical_title)) > 0),
    source_type text NOT NULL CHECK (source_type IN ('pdf', 'webpage', 'text')),
    authority text,
    metadata jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE maritime_rag_v2.document_aliases (
    document_id uuid NOT NULL REFERENCES maritime_rag_v2.documents ON DELETE CASCADE,
    alias text NOT NULL CHECK (length(btrim(alias)) > 0),
    normalized_alias text NOT NULL CHECK (length(btrim(normalized_alias)) > 0),
    PRIMARY KEY (document_id, normalized_alias)
);
CREATE INDEX document_aliases_lookup_idx ON maritime_rag_v2.document_aliases (normalized_alias);
COMMENT ON COLUMN maritime_rag_v2.document_aliases.normalized_alias IS '应用用 NFKC、casefold、空白/标点规则规范化；不同文档允许共享别名，多篇命中不能静默选第一篇。';

CREATE TABLE maritime_rag_v2.document_versions (
    version_id text PRIMARY KEY CHECK (version_id ~ '^[0-9a-f]{64}$'),
    document_id uuid NOT NULL REFERENCES maritime_rag_v2.documents ON DELETE RESTRICT,
    source_uri text NOT NULL CHECK (length(btrim(source_uri)) > 0),
    source_file text NOT NULL CHECK (length(btrim(source_file)) > 0),
    title_snapshot text NOT NULL,
    author text,
    version_label text,
    language text NOT NULL DEFAULT 'und',
    page_count integer CHECK (page_count > 0),
    published_on date,
    effective_from date,
    effective_until date,
    publication_status text NOT NULL DEFAULT 'unknown'
      CHECK (publication_status IN ('unknown', 'current', 'superseded', 'withdrawn')),
    metadata jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (effective_until IS NULL OR effective_from IS NULL OR effective_until >= effective_from)
);
CREATE INDEX document_versions_document_idx ON maritime_rag_v2.document_versions (document_id);
COMMENT ON COLUMN maritime_rag_v2.document_versions.version_id IS '可沿用旧 documents.document_id：PDF 为内容 SHA-256；网页沿用现有 URL+正文摘要算法并在 metadata 记录算法。';
COMMENT ON COLUMN maritime_rag_v2.document_versions.publication_status IS '法规有效性需人工或可信来源确认，不能由文件更新时间推断。';

CREATE TABLE maritime_rag_v2.document_assets (
    asset_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    version_id text NOT NULL REFERENCES maritime_rag_v2.document_versions ON DELETE RESTRICT,
    asset_kind text NOT NULL CHECK (asset_kind IN
      ('original_pdf', 'parsed_json', 'markdown', 'image', 'figure', 'table', 'equation', 'scan', 'other')),
    page_num integer CHECK (page_num > 0),
    storage_backend text NOT NULL CHECK (storage_backend IN ('file', 'object', 'database')),
    storage_uri text CHECK (length(btrim(storage_uri)) > 0),
    content bytea,
    content_sha256 text CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    byte_size bigint CHECK (byte_size >= 0),
    mime_type text,
    caption text,
    bbox jsonb CHECK (jsonb_typeof(bbox) = 'array' AND jsonb_array_length(bbox) = 4),
    metadata jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(metadata) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (asset_id, version_id),
    CHECK ((storage_backend = 'database' AND content IS NOT NULL AND storage_uri IS NULL)
      OR (storage_backend IN ('file', 'object') AND storage_uri IS NOT NULL AND content IS NULL)),
    CHECK (content IS NULL OR byte_size IS NULL OR byte_size = octet_length(content)),
    CHECK (content IS NULL OR content_sha256 IS NULL OR content_sha256 = encode(sha256(content), 'hex'))
);
CREATE INDEX document_assets_version_page_idx ON maritime_rag_v2.document_assets (version_id, page_num);
COMMENT ON TABLE maritime_rag_v2.document_assets IS '默认保留外部文件；URI 不等于文件内容。可选 bytea 存储需配套上传、下载和备份改造。';

CREATE TABLE maritime_rag_v2.chunk_sets (
    chunk_set_id text PRIMARY KEY CHECK (chunk_set_id ~ '^[0-9a-f]{64}$'),
    version_id text NOT NULL REFERENCES maritime_rag_v2.document_versions ON DELETE RESTRICT,
    parser_version text NOT NULL,
    chunker_version text NOT NULL,
    parser_config jsonb NOT NULL CHECK (jsonb_typeof(parser_config) = 'object'),
    chunker_config jsonb NOT NULL CHECK (jsonb_typeof(chunker_config) = 'object'),
    tokenizer_identity jsonb NOT NULL CHECK (jsonb_typeof(tokenizer_identity) = 'object'),
    status text NOT NULL DEFAULT 'loading' CHECK (status IN ('loading', 'ready', 'failed')),
    expected_chunks integer CHECK (expected_chunks > 0),
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    UNIQUE (chunk_set_id, version_id),
    CHECK (status <> 'ready' OR (expected_chunks IS NOT NULL AND completed_at IS NOT NULL))
);
CREATE INDEX chunk_sets_version_idx ON maritime_rag_v2.chunk_sets (version_id);
CREATE TABLE maritime_rag_v2.chunks (
    chunk_id text PRIMARY KEY CHECK (length(btrim(chunk_id)) > 0),
    chunk_set_id text NOT NULL,
    version_id text NOT NULL,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    content_type text NOT NULL CHECK (content_type IN ('text', 'table', 'figure')),
    text text NOT NULL CHECK (length(btrim(text)) > 0),
    embedding_text text NOT NULL CHECK (length(btrim(embedding_text)) > 0),
    embedding_text_sha256 text NOT NULL CHECK (embedding_text_sha256 ~ '^[0-9a-f]{64}$'),
    section_path jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(section_path) = 'array'),
    page_start integer NOT NULL CHECK (page_start > 0),
    page_end integer NOT NULL CHECK (page_end >= page_start),
    pages integer[] NOT NULL,
    token_count integer NOT NULL CHECK (token_count > 0),
    overlap_tokens integer NOT NULL DEFAULT 0 CHECK (overlap_tokens >= 0),
    metadata jsonb NOT NULL DEFAULT '{}' CHECK (jsonb_typeof(metadata) = 'object'),
    search_tsv tsvector GENERATED ALWAYS AS
      (to_tsvector('pg_catalog.simple'::regconfig, embedding_text)) STORED,
    created_at timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (chunk_set_id, version_id) REFERENCES maritime_rag_v2.chunk_sets (chunk_set_id, version_id),
    UNIQUE (chunk_set_id, chunk_index),
    UNIQUE (chunk_id, embedding_text_sha256),
    UNIQUE (chunk_id, version_id),
    CHECK (cardinality(pages) > 0 AND array_position(pages, NULL) IS NULL AND 0 < ALL(pages))
);
CREATE INDEX chunks_search_idx ON maritime_rag_v2.chunks USING gin (search_tsv);
CREATE INDEX chunks_version_page_idx ON maritime_rag_v2.chunks (version_id, page_start);
COMMENT ON TABLE maritime_rag_v2.chunks IS '不可变切块；不同配置属于不同集合。simple 不自动提供中文分词或中英翻译。';
CREATE FUNCTION maritime_rag_v2.fill_chunk_hash() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE actual_hash text;
BEGIN
    actual_hash := encode(sha256(convert_to(NEW.embedding_text, 'UTF8')), 'hex');
    IF NEW.embedding_text_sha256 IS NOT NULL AND NEW.embedding_text_sha256 <> actual_hash THEN
        RAISE EXCEPTION 'embedding_text_sha256 与正文不一致';
    END IF;
    NEW.embedding_text_sha256 := actual_hash;
    RETURN NEW;
END $$;
CREATE TRIGGER chunks_fill_hash BEFORE INSERT ON maritime_rag_v2.chunks
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.fill_chunk_hash();
CREATE FUNCTION maritime_rag_v2.guard_chunk_set_membership() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE set_status text;
BEGIN
    SELECT status INTO set_status FROM maritime_rag_v2.chunk_sets
      WHERE chunk_set_id = CASE WHEN TG_OP = 'DELETE' THEN OLD.chunk_set_id ELSE NEW.chunk_set_id END FOR UPDATE;
    IF set_status IS DISTINCT FROM 'loading' THEN RAISE EXCEPTION '只能增删 loading 切块集合的成员'; END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER chunk_set_membership_guard BEFORE INSERT OR DELETE ON maritime_rag_v2.chunks
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_chunk_set_membership();
CREATE FUNCTION maritime_rag_v2.guard_chunk_set_ready() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE total bigint; first_index integer; last_index integer;
BEGIN
    IF NEW.status = 'ready' THEN
        SELECT count(*), min(chunk_index), max(chunk_index) INTO total, first_index, last_index
          FROM maritime_rag_v2.chunks WHERE chunk_set_id = NEW.chunk_set_id;
        IF NEW.expected_chunks IS NULL OR total <> NEW.expected_chunks OR first_index <> 0 OR last_index <> total - 1 THEN
            RAISE EXCEPTION '切块集合数量或索引不完整';
        END IF;
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER chunk_set_ready_guard BEFORE INSERT OR UPDATE ON maritime_rag_v2.chunk_sets
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_chunk_set_ready();
CREATE TABLE maritime_rag_v2.chunk_assets (
    chunk_id text NOT NULL,
    asset_id bigint NOT NULL,
    version_id text NOT NULL,
    role text NOT NULL DEFAULT 'illustration' CHECK (role IN ('illustration', 'equation', 'table', 'scan')),
    PRIMARY KEY (chunk_id, asset_id),
    FOREIGN KEY (chunk_id, version_id) REFERENCES maritime_rag_v2.chunks (chunk_id, version_id) ON DELETE CASCADE,
    FOREIGN KEY (asset_id, version_id) REFERENCES maritime_rag_v2.document_assets (asset_id, version_id) ON DELETE RESTRICT
);
CREATE INDEX chunk_assets_asset_idx ON maritime_rag_v2.chunk_assets (asset_id);

CREATE TABLE maritime_rag_v2.embedding_models (
    model_id text PRIMARY KEY CHECK (model_id ~ '^[0-9a-f]{64}$'),
    model_name text NOT NULL,
    dimension integer NOT NULL DEFAULT 1024 CHECK (dimension = 1024),
    normalized boolean NOT NULL DEFAULT true CHECK (normalized),
    metric text NOT NULL DEFAULT 'inner_product' CHECK (metric = 'inner_product'),
    embedding_version text NOT NULL,
    model_identity jsonb NOT NULL CHECK (jsonb_typeof(model_identity) = 'object'),
    inference_config jsonb NOT NULL CHECK (jsonb_typeof(inference_config) = 'object'),
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE maritime_rag_v2.embedding_runs (
    run_id text PRIMARY KEY CHECK (length(btrim(run_id)) > 0),
    model_id text NOT NULL REFERENCES maritime_rag_v2.embedding_models ON DELETE RESTRICT,
    status text NOT NULL DEFAULT 'loading' CHECK (status IN ('loading', 'ready', 'failed')),
    is_current boolean NOT NULL DEFAULT false,
    expected_rows bigint NOT NULL CHECK (expected_rows > 0),
    source_run_uri text,
    manifest jsonb NOT NULL CHECK (jsonb_typeof(manifest) = 'object'),
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    UNIQUE (run_id, model_id),
    CHECK (NOT is_current OR status = 'ready'),
    CHECK (status <> 'ready' OR completed_at IS NOT NULL)
);
CREATE UNIQUE INDEX embedding_runs_one_current_idx ON maritime_rag_v2.embedding_runs (is_current) WHERE is_current;
CREATE TABLE maritime_rag_v2.embedding_vectors (
    model_id text NOT NULL REFERENCES maritime_rag_v2.embedding_models ON DELETE RESTRICT,
    embedding_text_sha256 text NOT NULL CHECK (embedding_text_sha256 ~ '^[0-9a-f]{64}$'),
    embedding vector(1024) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_id, embedding_text_sha256),
    CHECK (vector_norm(embedding) BETWEEN 0.99 AND 1.01)
);
CREATE INDEX embedding_vectors_hnsw_idx ON maritime_rag_v2.embedding_vectors USING hnsw (embedding vector_ip_ops);
COMMENT ON TABLE maritime_rag_v2.embedding_vectors IS '按完整向量空间身份+实际输入文本哈希复用向量；不按模型名复用，不覆盖已存在的值。';
CREATE TABLE maritime_rag_v2.run_chunks (
    run_id text NOT NULL,
    model_id text NOT NULL,
    chunk_id text NOT NULL,
    embedding_text_sha256 text NOT NULL,
    vector_row bigint NOT NULL CHECK (vector_row >= 0),
    PRIMARY KEY (run_id, chunk_id),
    UNIQUE (run_id, vector_row),
    FOREIGN KEY (run_id, model_id) REFERENCES maritime_rag_v2.embedding_runs (run_id, model_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id, embedding_text_sha256) REFERENCES maritime_rag_v2.chunks (chunk_id, embedding_text_sha256) ON DELETE RESTRICT,
    FOREIGN KEY (model_id, embedding_text_sha256) REFERENCES maritime_rag_v2.embedding_vectors (model_id, embedding_text_sha256) ON DELETE RESTRICT
);
CREATE INDEX run_chunks_vector_idx ON maritime_rag_v2.run_chunks (model_id, embedding_text_sha256);
CREATE INDEX run_chunks_chunk_idx ON maritime_rag_v2.run_chunks (chunk_id);
CREATE FUNCTION maritime_rag_v2.reject_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '% 为不可变记录，请创建新版本', TG_TABLE_NAME; END $$;
CREATE TRIGGER chunks_immutable BEFORE UPDATE ON maritime_rag_v2.chunks
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.reject_update();
CREATE TRIGGER vectors_immutable BEFORE UPDATE ON maritime_rag_v2.embedding_vectors
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.reject_update();
CREATE TRIGGER models_immutable BEFORE UPDATE ON maritime_rag_v2.embedding_models
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.reject_update();
CREATE TRIGGER ready_chunk_sets_immutable BEFORE UPDATE ON maritime_rag_v2.chunk_sets
  FOR EACH ROW WHEN (OLD.status = 'ready') EXECUTE FUNCTION maritime_rag_v2.reject_update();
CREATE FUNCTION maritime_rag_v2.guard_run_chunks() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE run_status text;
BEGIN
    IF TG_OP = 'UPDATE' THEN RAISE EXCEPTION '批次成员不可更新，loading 时可先删除再插入'; END IF;
    SELECT status INTO run_status FROM maritime_rag_v2.embedding_runs
      WHERE run_id = CASE WHEN TG_OP = 'DELETE' THEN OLD.run_id ELSE NEW.run_id END FOR UPDATE;
    IF NOT FOUND AND TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    IF run_status IS DISTINCT FROM 'loading' THEN RAISE EXCEPTION '只能修改 loading 批次成员'; END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER run_chunks_guard BEFORE INSERT OR UPDATE OR DELETE ON maritime_rag_v2.run_chunks
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_run_chunks();

CREATE FUNCTION maritime_rag_v2.check_complete_run(target_run text, expected bigint) RETURNS void
LANGUAGE plpgsql SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE total bigint; first_row bigint; last_row bigint;
BEGIN
    SELECT count(*), min(vector_row), max(vector_row) INTO total, first_row, last_row
      FROM maritime_rag_v2.run_chunks WHERE run_id = target_run;
    IF total <> expected OR first_row <> 0 OR last_row <> total - 1 THEN
        RAISE EXCEPTION '批次切块和向量不完整，拒绝发布';
    END IF;
    IF EXISTS (SELECT 1 FROM maritime_rag_v2.run_chunks r
      JOIN maritime_rag_v2.chunks c USING (chunk_id) JOIN maritime_rag_v2.chunk_sets s USING (chunk_set_id)
      WHERE r.run_id = target_run AND s.status <> 'ready') THEN
        RAISE EXCEPTION '批次包含未完成的切块集合';
    END IF;
    IF EXISTS (SELECT 1 FROM maritime_rag_v2.run_chunks r JOIN maritime_rag_v2.chunks c USING (chunk_id)
      WHERE r.run_id = target_run GROUP BY c.version_id HAVING count(DISTINCT c.chunk_set_id) > 1) THEN
        RAISE EXCEPTION '同一批次不能混用同一文档版本的多个切块集合';
    END IF;
END $$;
CREATE FUNCTION maritime_rag_v2.guard_ready_run() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        IF OLD.is_current THEN RAISE EXCEPTION '先切换当前批次，再删除旧批次'; END IF;
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.status = 'ready' AND
      ROW(NEW.run_id, NEW.model_id, NEW.status, NEW.expected_rows, NEW.manifest, NEW.source_run_uri, NEW.completed_at)
      IS DISTINCT FROM
      ROW(OLD.run_id, OLD.model_id, OLD.status, OLD.expected_rows, OLD.manifest, OLD.source_run_uri, OLD.completed_at) THEN
        RAISE EXCEPTION 'ready 批次的内容和身份不可修改';
    END IF;
    IF NEW.status = 'ready' THEN PERFORM maritime_rag_v2.check_complete_run(NEW.run_id, NEW.expected_rows); END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER embedding_runs_guard BEFORE INSERT OR UPDATE OR DELETE ON maritime_rag_v2.embedding_runs
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_ready_run();
CREATE FUNCTION maritime_rag_v2.publish_run(target_run text) RETURNS void LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE target maritime_rag_v2.embedding_runs%ROWTYPE;
BEGIN
    PERFORM pg_advisory_xact_lock(7181945610);
    SELECT * INTO STRICT target FROM maritime_rag_v2.embedding_runs WHERE run_id = target_run FOR UPDATE;
    IF target.status NOT IN ('loading', 'ready') THEN RAISE EXCEPTION '无法发布 failed 批次'; END IF;
    PERFORM maritime_rag_v2.check_complete_run(target_run, target.expected_rows);
    UPDATE maritime_rag_v2.embedding_runs SET is_current = false WHERE is_current AND run_id <> target_run;
    UPDATE maritime_rag_v2.embedding_runs SET status = 'ready', is_current = true,
      completed_at = coalesce(completed_at, now()) WHERE run_id = target_run;
END $$;
COMMENT ON FUNCTION maritime_rag_v2.publish_run(text) IS '应用发布入口；事务内验证并切换，使用全局事务锁串行化发布。文件及模型身份校验仍由入库代码负责。';

-- 聊天、任务和引用：4 张表，一次请求对应一个可恢复的 turn。
CREATE TABLE maritime_rag_v2.chat_sessions (
    session_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    title text NOT NULL DEFAULT '新会话' CHECK (length(btrim(title)) > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX chat_sessions_recent_idx ON maritime_rag_v2.chat_sessions (updated_at DESC, session_id);
CREATE TABLE maritime_rag_v2.chat_turns (
    turn_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid NOT NULL REFERENCES maritime_rag_v2.chat_sessions ON DELETE CASCADE,
    turn_no bigint NOT NULL CHECK (turn_no > 0),
    request_id text NOT NULL CHECK (length(btrim(request_id)) BETWEEN 1 AND 128),
    question text NOT NULL CHECK (length(btrim(question)) BETWEEN 1 AND 2000),
    task_state text NOT NULL DEFAULT 'queued'
      CHECK (task_state IN ('queued', 'running', 'cancelling', 'complete', 'failed', 'cancelled', 'interrupted')),
    answer_status text CHECK (answer_status IN
      ('answered', 'partial', 'insufficient', 'general', 'general_knowledge', 'invalid', 'error')),
    answer_text text,
    validation_state text NOT NULL DEFAULT 'pending' CHECK (validation_state IN ('pending', 'passed', 'failed', 'skipped')),
    generation_model text,
    generation_version text,
    result_payload jsonb CHECK (jsonb_typeof(result_payload) = 'object'),
    worker_id text,
    lease_expires_at timestamptz,
    cancel_requested_at timestamptz,
    error_message text,
    created_at timestamptz NOT NULL DEFAULT now(),
    started_at timestamptz,
    finished_at timestamptz,
    UNIQUE (session_id, request_id),
    UNIQUE (session_id, turn_no),
    CHECK ((task_state IN ('complete', 'failed', 'cancelled', 'interrupted')) = (finished_at IS NOT NULL)),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
);
CREATE UNIQUE INDEX chat_turns_one_active_idx ON maritime_rag_v2.chat_turns (session_id)
  WHERE task_state IN ('queued', 'running', 'cancelling');
CREATE INDEX chat_turns_recovery_idx ON maritime_rag_v2.chat_turns (lease_expires_at)
  WHERE task_state IN ('running', 'cancelling');
CREATE FUNCTION maritime_rag_v2.guard_active_turn_delete() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.task_state IN ('queued', 'running', 'cancelling') THEN
        RAISE EXCEPTION '会话任务尚未结束，请先取消并等待确认';
    END IF;
    RETURN OLD;
END $$;
CREATE TRIGGER chat_turns_delete_guard BEFORE DELETE ON maritime_rag_v2.chat_turns
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_active_turn_delete();
CREATE TABLE maritime_rag_v2.tool_calls (
    tool_call_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    turn_id uuid NOT NULL REFERENCES maritime_rag_v2.chat_turns ON DELETE CASCADE,
    call_no integer NOT NULL CHECK (call_no > 0),
    server_name text NOT NULL,
    tool_name text NOT NULL,
    arguments jsonb NOT NULL CHECK (jsonb_typeof(arguments) = 'object'),
    state text NOT NULL CHECK (state IN ('running', 'complete', 'failed', 'cancelled', 'interrupted')),
    result_payload jsonb,
    error_message text,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (turn_id, call_no),
    UNIQUE (tool_call_id, turn_id),
    CHECK ((state <> 'running') = (finished_at IS NOT NULL)),
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);
CREATE TABLE maritime_rag_v2.turn_citations (
    turn_id uuid NOT NULL REFERENCES maritime_rag_v2.chat_turns ON DELETE CASCADE,
    source_label text NOT NULL CHECK (length(btrim(source_label)) > 0),
    citation_no integer NOT NULL CHECK (citation_no > 0),
    source_kind text NOT NULL CHECK (source_kind IN ('chunk', 'webpage', 'tool')),
    run_id text,
    chunk_id text,
    tool_call_id uuid,
    source_url text,
    quote text NOT NULL CHECK (length(btrim(quote)) > 0),
    source_snapshot jsonb NOT NULL CHECK (jsonb_typeof(source_snapshot) = 'object'),
    validation_state text NOT NULL CHECK (validation_state IN ('passed', 'failed', 'unverified')),
    PRIMARY KEY (turn_id, source_label),
    UNIQUE (turn_id, citation_no),
    FOREIGN KEY (run_id, chunk_id) REFERENCES maritime_rag_v2.run_chunks (run_id, chunk_id) ON DELETE RESTRICT,
    FOREIGN KEY (tool_call_id, turn_id) REFERENCES maritime_rag_v2.tool_calls (tool_call_id, turn_id) ON DELETE CASCADE,
    CHECK ((run_id IS NULL) = (chunk_id IS NULL)),
    CHECK ((source_kind = 'chunk' AND run_id IS NOT NULL)
      OR (source_kind = 'webpage' AND source_url IS NOT NULL AND run_id IS NULL)
      OR (source_kind = 'tool' AND tool_call_id IS NOT NULL AND run_id IS NULL))
);
CREATE INDEX turn_citations_chunk_idx ON maritime_rag_v2.turn_citations (run_id, chunk_id) WHERE chunk_id IS NOT NULL;
CREATE INDEX turn_citations_tool_idx ON maritime_rag_v2.turn_citations (tool_call_id) WHERE tool_call_id IS NOT NULL;

-- 评测：4 张表，具体检索结果复用下面的 2 张表。
CREATE TABLE maritime_rag_v2.evaluation_sets (
    dataset_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_key text NOT NULL,
    version text NOT NULL,
    content_sha256 text NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    description text,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (dataset_key, version)
);
CREATE TABLE maritime_rag_v2.evaluation_questions (
    question_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id uuid NOT NULL REFERENCES maritime_rag_v2.evaluation_sets ON DELETE RESTRICT,
    external_id text NOT NULL,
    question text NOT NULL CHECK (length(btrim(question)) > 0),
    category text NOT NULL,
    expected_status text,
    expected_answer text,
    annotation_state text NOT NULL DEFAULT 'unlabeled'
      CHECK (annotation_state IN ('unlabeled', 'partial', 'complete', 'negative')),
    source_hints jsonb NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(source_hints) = 'array'),
    UNIQUE (dataset_id, external_id),
    UNIQUE (dataset_id, question_id)
);
COMMENT ON COLUMN maritime_rag_v2.evaluation_questions.annotation_state IS 'negative 是人工确认的无证据样本，不能因为当前没检索到而自动标记。';
CREATE TABLE maritime_rag_v2.evaluation_evidence (
    question_id uuid NOT NULL REFERENCES maritime_rag_v2.evaluation_questions ON DELETE CASCADE,
    evidence_no integer NOT NULL CHECK (evidence_no > 0),
    version_id text NOT NULL REFERENCES maritime_rag_v2.document_versions ON DELETE RESTRICT,
    chunk_id text,
    page_start integer NOT NULL CHECK (page_start > 0),
    page_end integer NOT NULL CHECK (page_end >= page_start),
    quote text NOT NULL CHECK (length(btrim(quote)) > 0),
    annotated_by text NOT NULL,
    annotated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (question_id, evidence_no),
    FOREIGN KEY (chunk_id, version_id) REFERENCES maritime_rag_v2.chunks (chunk_id, version_id) ON DELETE RESTRICT
);
CREATE INDEX evaluation_evidence_version_idx ON maritime_rag_v2.evaluation_evidence (version_id);
CREATE TABLE maritime_rag_v2.evaluation_runs (
    evaluation_run_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id uuid NOT NULL REFERENCES maritime_rag_v2.evaluation_sets ON DELETE RESTRICT,
    run_id text NOT NULL REFERENCES maritime_rag_v2.embedding_runs ON DELETE RESTRICT,
    config jsonb NOT NULL CHECK (jsonb_typeof(config) = 'object'),
    code_version text NOT NULL,
    state text NOT NULL DEFAULT 'running' CHECK (state IN ('running', 'complete', 'failed', 'interrupted')),
    summary jsonb CHECK (jsonb_typeof(summary) = 'object'),
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (evaluation_run_id, dataset_id, run_id),
    CHECK ((state <> 'running') = (finished_at IS NOT NULL)),
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX evaluation_runs_dataset_idx ON maritime_rag_v2.evaluation_runs (dataset_id, started_at DESC);
CREATE INDEX evaluation_runs_snapshot_idx ON maritime_rag_v2.evaluation_runs (run_id);

-- 检索可追溯性：2 张表，聊天和评测共用。
CREATE TABLE maritime_rag_v2.retrieval_queries (
    query_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id text NOT NULL REFERENCES maritime_rag_v2.embedding_runs ON DELETE RESTRICT,
    turn_id uuid REFERENCES maritime_rag_v2.chat_turns ON DELETE CASCADE,
    evaluation_run_id uuid,
    dataset_id uuid,
    question_id uuid,
    repeat_no integer NOT NULL DEFAULT 1 CHECK (repeat_no > 0),
    query_text text NOT NULL CHECK (length(btrim(query_text)) > 0),
    lexical_query text,
    requested_strategy text NOT NULL CHECK (requested_strategy IN ('dense', 'lexical', 'hybrid')),
    actual_strategy text,
    retrieval_mode text,
    top_k integer NOT NULL CHECK (top_k BETWEEN 1 AND 100),
    candidate_k integer NOT NULL CHECK (candidate_k >= top_k),
    parameters jsonb NOT NULL CHECK (jsonb_typeof(parameters) = 'object'),
    dense_candidates integer CHECK (dense_candidates >= 0),
    lexical_candidates integer CHECK (lexical_candidates >= 0),
    state text NOT NULL DEFAULT 'running' CHECK (state IN ('running', 'complete', 'failed', 'interrupted')),
    elapsed_ms bigint CHECK (elapsed_ms >= 0),
    error_message text,
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    UNIQUE (query_id, run_id),
    UNIQUE (evaluation_run_id, question_id, requested_strategy, repeat_no),
    FOREIGN KEY (evaluation_run_id, dataset_id, run_id)
      REFERENCES maritime_rag_v2.evaluation_runs (evaluation_run_id, dataset_id, run_id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id, question_id)
      REFERENCES maritime_rag_v2.evaluation_questions (dataset_id, question_id) ON DELETE RESTRICT,
    CHECK ((evaluation_run_id IS NULL AND dataset_id IS NULL AND question_id IS NULL)
      OR (evaluation_run_id IS NOT NULL AND dataset_id IS NOT NULL AND question_id IS NOT NULL)),
    CHECK (turn_id IS NULL OR evaluation_run_id IS NULL),
    CHECK ((state <> 'running') = (finished_at IS NOT NULL)),
    CHECK (state <> 'complete' OR (elapsed_ms IS NOT NULL AND actual_strategy IS NOT NULL)),
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX retrieval_queries_turn_idx ON maritime_rag_v2.retrieval_queries (turn_id) WHERE turn_id IS NOT NULL;
CREATE INDEX retrieval_queries_question_idx ON maritime_rag_v2.retrieval_queries (dataset_id, question_id) WHERE question_id IS NOT NULL;
CREATE INDEX retrieval_queries_snapshot_idx ON maritime_rag_v2.retrieval_queries (run_id, started_at DESC);
COMMENT ON TABLE maritime_rag_v2.retrieval_queries IS '一次实际检索一行，包括零命中和失败；耗时不能对 Top-5 的五行重复求平均。';
CREATE TABLE maritime_rag_v2.retrieval_hits (
    query_id uuid NOT NULL,
    run_id text NOT NULL,
    rank integer NOT NULL CHECK (rank > 0),
    chunk_id text NOT NULL,
    dense_rank integer CHECK (dense_rank > 0),
    lexical_rank integer CHECK (lexical_rank > 0),
    dense_score double precision,
    lexical_score double precision,
    fusion_score double precision,
    rerank_score double precision,
    manual_relevant boolean,
    annotated_by text,
    annotated_at timestamptz,
    PRIMARY KEY (query_id, rank),
    UNIQUE (query_id, chunk_id),
    FOREIGN KEY (query_id, run_id) REFERENCES maritime_rag_v2.retrieval_queries (query_id, run_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, chunk_id) REFERENCES maritime_rag_v2.run_chunks (run_id, chunk_id) ON DELETE RESTRICT,
    CHECK ((manual_relevant IS NULL AND annotated_by IS NULL AND annotated_at IS NULL)
      OR (manual_relevant IS NOT NULL AND annotated_by IS NOT NULL AND annotated_at IS NOT NULL)),
    CHECK (dense_score IS NULL OR dense_score > '-Infinity'::float8 AND dense_score < 'Infinity'::float8),
    CHECK (lexical_score IS NULL OR lexical_score > '-Infinity'::float8 AND lexical_score < 'Infinity'::float8),
    CHECK (fusion_score IS NULL OR fusion_score > '-Infinity'::float8 AND fusion_score < 'Infinity'::float8),
    CHECK (rerank_score IS NULL OR rerank_score > '-Infinity'::float8 AND rerank_score < 'Infinity'::float8)
);
CREATE INDEX retrieval_hits_chunk_idx ON maritime_rag_v2.retrieval_hits (run_id, chunk_id);
COMMENT ON COLUMN maritime_rag_v2.retrieval_hits.manual_relevant IS 'NULL=未标注，false=人工确认不相关；二者不能混淆。';
CREATE FUNCTION maritime_rag_v2.guard_hit_rank() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, maritime_rag_v2 AS $$
DECLARE requested_top_k integer;
BEGIN
    SELECT top_k INTO requested_top_k FROM maritime_rag_v2.retrieval_queries WHERE query_id = NEW.query_id;
    IF NEW.rank > requested_top_k THEN
        RAISE EXCEPTION '命中排名超过请求的 top_k' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER retrieval_hits_rank_guard BEFORE INSERT OR UPDATE ON maritime_rag_v2.retrieval_hits
  FOR EACH ROW EXECUTE FUNCTION maritime_rag_v2.guard_hit_rank();

COMMENT ON TABLE maritime_rag_v2.documents IS '逻辑资料，标题和身份不随文件修订变化。';
COMMENT ON TABLE maritime_rag_v2.document_aliases IS '资料别名；保留一词多义，不作全局唯一。';
COMMENT ON TABLE maritime_rag_v2.document_versions IS '具体来源内容版本；保存来源、生效日期和版本属性。';
COMMENT ON TABLE maritime_rag_v2.chunk_sets IS '完整解析/切块配置对应的不可变切块集合。';
COMMENT ON TABLE maritime_rag_v2.chunk_assets IS '切块与同一来源版本内的文件资源关联。';
COMMENT ON TABLE maritime_rag_v2.embedding_models IS '完整模型及推理身份，对应一个兼容的向量空间。';
COMMENT ON TABLE maritime_rag_v2.embedding_runs IS '知识库快照，完整验证后才可发布，单一当前批次。';
COMMENT ON TABLE maritime_rag_v2.run_chunks IS '知识库快照成员；模型、输入摘要和向量值由复合外键绑定。';
COMMENT ON TABLE maritime_rag_v2.chat_sessions IS '会话，不与知识库资料的生命周期绑定。';
COMMENT ON TABLE maritime_rag_v2.chat_turns IS '一次可幂等重试、可识别中断状态的问答任务。';
COMMENT ON TABLE maritime_rag_v2.tool_calls IS 'MCP 调用的参数、执行结果、状态和时间。';
COMMENT ON TABLE maritime_rag_v2.turn_citations IS '回答引用及原文快照；知识库引用固定到具体入库批次。';
COMMENT ON TABLE maritime_rag_v2.evaluation_sets IS '题库版本及内容摘要，发布后由应用冻结。';
COMMENT ON TABLE maritime_rag_v2.evaluation_questions IS '题目、预期回答和人工标注完整性。';
COMMENT ON TABLE maritime_rag_v2.evaluation_evidence IS '人工核实的来源版本、页码和原文证据。';
COMMENT ON TABLE maritime_rag_v2.evaluation_runs IS '固定题库和知识库批次的一轮评测实验。';
COMMENT ON TABLE maritime_rag_v2.retrieval_hits IS '一次检索的最终 Top-K 命中及人工标注。';

COMMIT;
