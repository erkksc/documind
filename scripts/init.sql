CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    path         TEXT NOT NULL,
    title        TEXT NOT NULL,
    team         TEXT NOT NULL,
    acl          TEXT[] NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  TEXT PRIMARY KEY,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section   TEXT NOT NULL DEFAULT '',
    position  INT NOT NULL,
    text      TEXT NOT NULL,
    embedding vector(768),
    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    acl       TEXT[] NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_acl_gin ON chunks USING gin (acl);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);

CREATE TABLE IF NOT EXISTS feedback (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    trace_id   TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    rating     INT NOT NULL CHECK (rating IN (1, -1)),
    comment    TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
