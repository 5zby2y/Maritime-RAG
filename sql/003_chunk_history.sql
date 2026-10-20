-- Different chunking configurations can produce different text at the same
-- document/version/index. Preserve both, since historical embedding runs still
-- reference their immutable chunk IDs. validated_generation enforces unique
-- document positions within each incoming run before any database writes.
ALTER TABLE maritime_rag.chunks
    DROP CONSTRAINT chunks_document_id_chunker_version_chunk_index_key;

CREATE INDEX chunks_document_version_position_idx
    ON maritime_rag.chunks (document_id, chunker_version, chunk_index);
