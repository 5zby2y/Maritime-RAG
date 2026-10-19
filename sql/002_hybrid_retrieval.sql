-- Maritime-RAG schema v2: lexical index for Hybrid Retrieval.
-- This migration does NOT change existing vectors or embedding runs.
-- PostgreSQL built-in full-text search with the "simple" dictionary is used so
-- identifiers such as MMSI, SOLAS, MSC.1/Circ.1609 and model names are retained.

ALTER TABLE maritime_rag.chunks
    ADD COLUMN IF NOT EXISTS search_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('simple', embedding_text)) STORED;

CREATE INDEX IF NOT EXISTS chunks_search_tsv_gin_idx
    ON maritime_rag.chunks USING gin (search_tsv);

COMMENT ON COLUMN maritime_rag.chunks.search_tsv IS
    '由 embedding_text 自动生成的 simple 全文索引；与 dense pgvector 结果通过 RRF 融合。';
COMMENT ON INDEX maritime_rag.chunks_search_tsv_gin_idx IS
    'Hybrid Retrieval 的词法检索 GIN 索引；无需重新生成 BGE 向量。';
