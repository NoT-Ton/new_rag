-- Local database: raglab. Compatible with PostgreSQL/pgvector (including Supabase).
-- Apply only to the explicitly selected project database. No DROP/DELETE or grants.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS raglab;
SET search_path TO raglab, public, extensions;

CREATE TABLE IF NOT EXISTS raglab.preparation_versions (
    source_hash text PRIMARY KEY,
    manifest jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.prepared_pages (
    source_hash text NOT NULL REFERENCES raglab.preparation_versions(source_hash),
    page_id text NOT NULL,
    raw_text text NOT NULL,
    normalized_text text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (source_hash, page_id)
);

CREATE TABLE IF NOT EXISTS raglab.cache (
    key text PRIMARY KEY,
    response jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.calls (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    batch text NOT NULL,
    phase text NOT NULL,
    cache_key text NOT NULL,
    model text NOT NULL,
    provider text,
    cost double precision NOT NULL CHECK (cost >= 0),
    estimated integer NOT NULL,
    status text NOT NULL,
    input_tokens integer,
    output_tokens integer,
    latency double precision,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS calls_batch_idx ON raglab.calls(batch);

CREATE TABLE IF NOT EXISTS raglab.corpus_versions (
    corpus_hash text PRIMARY KEY,
    source_hash text NOT NULL,
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.pages (
    corpus_hash text NOT NULL REFERENCES raglab.corpus_versions(corpus_hash),
    page_id text NOT NULL,
    document_id text NOT NULL,
    filename text NOT NULL,
    pdf_page integer NOT NULL CHECK (pdf_page > 0),
    payload jsonb NOT NULL,
    PRIMARY KEY (corpus_hash, page_id)
);
CREATE TABLE IF NOT EXISTS raglab.chunks (
    corpus_hash text NOT NULL REFERENCES raglab.corpus_versions(corpus_hash),
    chunk_id text NOT NULL,
    unit_id text NOT NULL,
    document_id text NOT NULL,
    filename text NOT NULL,
    pdf_page integer NOT NULL,
    kind text NOT NULL,
    body text NOT NULL,
    metadata jsonb NOT NULL,
    embedding vector(4096) NOT NULL,
    PRIMARY KEY (corpus_hash, chunk_id)
);
CREATE INDEX IF NOT EXISTS chunks_unit_idx ON raglab.chunks(corpus_hash, unit_id);
-- Intentionally exact cosine search: no ANN approximation and no 4096-D HNSW index.
CREATE OR REPLACE FUNCTION raglab.match_chunks(
    corpus_key text, query_embedding vector, match_count integer DEFAULT 50
) RETURNS TABLE(chunk_id text, similarity double precision)
LANGUAGE sql STABLE SET search_path = raglab, public, extensions AS $$
    SELECT c.chunk_id, 1 - (c.embedding <=> query_embedding)
    FROM raglab.chunks c
    WHERE c.corpus_hash = corpus_key
    ORDER BY c.embedding <=> query_embedding, c.chunk_id COLLATE "C"
    LIMIT greatest(0, least(match_count, 1000));
$$;

CREATE TABLE IF NOT EXISTS raglab.gold_versions (
    gold_hash text PRIMARY KEY,
    corpus_hash text NOT NULL REFERENCES raglab.corpus_versions(corpus_hash),
    payload jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.experiment_runs (
    run_id text PRIMARY KEY,
    manifest jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS raglab.experiment_results (
    run_id text NOT NULL REFERENCES raglab.experiment_runs(run_id),
    question_id text NOT NULL,
    method text NOT NULL,
    status text NOT NULL,
    payload jsonb NOT NULL,
    PRIMARY KEY (run_id, question_id, method)
);
