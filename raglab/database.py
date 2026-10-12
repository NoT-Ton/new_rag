from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .api import BudgetExceeded, Store
from .core import read_json, read_jsonl


def database_url():
    url = os.environ.get("DATABASE_URL", "")
    if not url or "CHANGE_ME" in url or "<" in url:
        raise RuntimeError("Set DATABASE_URL in .env for the separate raglab PostgreSQL database. Do not put passwords in notebooks.")
    return url


@contextmanager
def connect():
    import psycopg
    connection = psycopg.connect(database_url(), connect_timeout=5)
    try:
        with connection:
            connection.execute("SET search_path TO raglab, public, extensions")
            yield connection
    finally:
        connection.close()


def inspect_database():
    with connect() as db:
        row = db.execute("SELECT current_database(), version(), (SELECT extversion FROM pg_extension WHERE extname='vector')").fetchone()
        ready = db.execute("SELECT to_regclass('raglab.chunks') IS NOT NULL").fetchone()[0]
    return {"database": row[0], "postgres_version": row[1], "pgvector_version": row[2], "schema_ready": ready}


def initialize(root: Path):
    """Create only the separate local raglab database and its additive schema."""
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from psycopg import sql
    params = conninfo_to_dict(database_url())
    if params.get("host") not in {"127.0.0.1", "localhost", "::1"} or params.get("dbname") != "raglab":
        raise ValueError("Automatic bootstrap is restricted to the local database named raglab. Remote/Supabase schema application is a separate step.")
    admin_params = {**params, "dbname": "postgres"}
    with psycopg.connect(make_conninfo(**admin_params), autocommit=True, connect_timeout=5) as db:
        exists = db.execute("SELECT EXISTS(SELECT 1 FROM pg_database WHERE datname=%s)", ("raglab",)).fetchone()[0]
        if not exists:
            db.execute(sql.SQL("CREATE DATABASE {} ENCODING 'UTF8'").format(sql.Identifier("raglab")))
    with connect() as db:
        available = db.execute("SELECT EXISTS(SELECT 1 FROM pg_available_extensions WHERE name='vector')").fetchone()[0]
        if not available:
            raise RuntimeError("pgvector is not installed for this PostgreSQL server. Install matching pgvector binaries first, then rerun db-init.")
        db.execute((root / "sql/001_raglab.sql").read_text(encoding="utf-8"))
    return inspect_database()


class _Adapter:
    def __init__(self, connection):
        self.connection = connection
    def execute(self, statement, params=()):
        return self.connection.execute(statement.replace("?", "%s"), params)


class PostgresStore(Store):
    """Same cache/ledger contract as the isolated SQLite unit-test fixture."""
    def __init__(self, root: Path):
        self.root = root
        with connect() as db:
            if db.execute("SELECT to_regclass('raglab.calls')").fetchone()[0] is None:
                raise RuntimeError("Database schema not initialized; run raglab db-init")

    @contextmanager
    def connect(self):
        with connect() as db:
            yield _Adapter(db)

    def cached(self, key):
        with connect() as db:
            row = db.execute("SELECT response FROM raglab.cache WHERE key=%s", (key,)).fetchone()
        return row[0] if row else None

    def reserve(self, batch, phase, key, model, cost, limit):
        if not math.isfinite(cost) or cost < 0 or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Reservation and cap must be finite and nonnegative")
        with connect() as db:
            # Serialize all reservations for this batch across notebooks/processes.
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ("raglab-budget:" + batch,))
            used = db.execute("SELECT coalesce(sum(cost),0) FROM raglab.calls WHERE batch=%s", (batch,)).fetchone()[0]
            if used + cost > limit:
                raise BudgetExceeded(f"Batch {batch}: used/reserved ${used:.4f}; next call up to ${cost:.4f}; cap ${limit:.2f}")
            return db.execute("INSERT INTO raglab.calls(batch,phase,cache_key,model,cost,estimated,status) VALUES(%s,%s,%s,%s,%s,1,'reserved') RETURNING id",
                (batch, phase, key, model, cost)).fetchone()[0]

    def complete(self, call_id, key, response, meta):
        from psycopg.types.json import Jsonb
        with connect() as db:
            db.execute("UPDATE raglab.calls SET provider=%s,cost=%s,estimated=%s,status='ok',input_tokens=%s,output_tokens=%s,latency=%s WHERE id=%s",
                (meta.get("provider"), meta["cost_usd"], int(meta["cost_estimated"]), meta.get("input_tokens"),
                 meta.get("output_tokens"), meta["latency_seconds"], call_id))
            db.execute("INSERT INTO raglab.cache(key,response) VALUES(%s,%s) ON CONFLICT(key) DO UPDATE SET response=EXCLUDED.response",
                       (key, Jsonb(response)))

    def ledger(self, batch=None):
        from psycopg.rows import dict_row
        with connect() as db:
            with db.cursor(row_factory=dict_row) as cur:
                if batch:
                    cur.execute("SELECT * FROM raglab.calls WHERE batch=%s ORDER BY id", (batch,))
                else:
                    cur.execute("SELECT * FROM raglab.calls ORDER BY id")
                rows = cur.fetchall()
        for r in rows:
            r["created_at"] = r["created_at"].isoformat()
        return rows


def open_store(root: Path):
    return PostgresStore(root)


def sync_prepared(root: Path, page_ids=None):
    """Editable ingestion metadata is separate from immutable experimental corpus snapshots."""
    from psycopg.types.json import Jsonb
    manifest = read_json(root / "data/prepared/manifest.json")
    pages = read_jsonl(root / "data/prepared/pages.jsonl")
    with connect() as db:
        db.execute("INSERT INTO raglab.preparation_versions(source_hash,manifest) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                   (manifest["source_hash"], Jsonb(manifest)))
        count = 0
        for p in pages:
            if page_ids is not None and p["page_id"] not in page_ids:
                continue
            db.execute("""INSERT INTO raglab.prepared_pages(source_hash,page_id,raw_text,normalized_text,payload)
                VALUES(%s,%s,%s,%s,%s) ON CONFLICT(source_hash,page_id) DO UPDATE SET
                raw_text=EXCLUDED.raw_text,normalized_text=EXCLUDED.normalized_text,payload=EXCLUDED.payload""",
                (manifest["source_hash"], p["page_id"], (root / p["raw_path"]).read_text(encoding="utf-8"),
                 (root / p["normalized_path"]).read_text(encoding="utf-8"), Jsonb(p)))
            count += 1
    return {"source_hash": manifest["source_hash"], "synced_pages": count}


def publish_corpus(root: Path, corpus, vectors):
    from psycopg.types.json import Jsonb
    if vectors.shape != (len(corpus["chunks"]), 4096):
        raise ValueError("PostgreSQL vector publish count/dimensions mismatch")
    with connect() as db:
        db.execute("INSERT INTO raglab.corpus_versions(corpus_hash,source_hash,payload) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                   (corpus["corpus_hash"], corpus["source_hash"], Jsonb(corpus)))
        for p in corpus.get("pages", read_jsonl(root / "data/prepared/pages.jsonl")):
            db.execute("INSERT INTO raglab.pages(corpus_hash,page_id,document_id,filename,pdf_page,payload) VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (corpus["corpus_hash"], p["page_id"], p["document_id"], p["filename"], p["pdf_page"], Jsonb(p)))
        for c, v in zip(corpus["chunks"], vectors):
            db.execute("""INSERT INTO raglab.chunks(corpus_hash,chunk_id,unit_id,document_id,filename,pdf_page,kind,body,metadata,embedding)
                VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) ON CONFLICT(corpus_hash,chunk_id) DO NOTHING""",
                (corpus["corpus_hash"], c["chunk_id"], c["unit_id"], c["document_id"], c["filename"], c["pdf_page"],
                 c["kind"], c["text"], Jsonb(c), json.dumps(v.tolist())))
        existing = db.execute("SELECT chunk_id,embedding::text FROM raglab.chunks WHERE corpus_hash=%s", (corpus["corpus_hash"],)).fetchall()
        stored = {cid: np.asarray(json.loads(v), dtype=np.float32) for cid, v in existing}
        if len(stored) != len(corpus["chunks"]) or any(not np.array_equal(stored[c["chunk_id"]], v) for c, v in zip(corpus["chunks"], vectors)):
            raise ValueError("Another embedding version exists for this corpus; preserve the old study and create a new version")


def read_vectors(corpus_hash, chunk_ids):
    with connect() as db:
        rows = db.execute("SELECT chunk_id,embedding::text FROM raglab.chunks WHERE corpus_hash=%s", (corpus_hash,)).fetchall()
    mapping = {cid: json.loads(vector) for cid, vector in rows}
    if set(mapping) != set(chunk_ids):
        raise ValueError("PostgreSQL corpus/chunk set does not match the frozen index")
    return np.asarray([mapping[cid] for cid in chunk_ids], dtype=np.float32)


def dense_scores(corpus_hash, vector, k):
    with connect() as db:
        rows = db.execute("SELECT chunk_id,similarity FROM raglab.match_chunks(%s,%s::vector,%s)",
                          (corpus_hash, json.dumps(np.asarray(vector).tolist()), k)).fetchall()
    return dict(rows)


def publish_gold(gold):
    from psycopg.types.json import Jsonb
    # Corpus is published with the vector index before running the study.
    with connect() as db:
        db.execute("INSERT INTO raglab.gold_versions(gold_hash,corpus_hash,payload) VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                   (gold["gold_hash"], gold["corpus_hash"], Jsonb(gold)))


def publish_run(manifest, row=None):
    from psycopg.types.json import Jsonb
    with connect() as db:
        db.execute("INSERT INTO raglab.experiment_runs(run_id,manifest) VALUES(%s,%s) ON CONFLICT DO NOTHING",
                   (manifest["run_id"], Jsonb(manifest)))
        if row is not None:
            db.execute("INSERT INTO raglab.experiment_results(run_id,question_id,method,status,payload) VALUES(%s,%s,%s,%s,%s) "
                       "ON CONFLICT(run_id,question_id,method) DO UPDATE SET status=EXCLUDED.status,payload=EXCLUDED.payload",
                       (manifest["run_id"], row["question_id"], row["method"], row["status"], Jsonb(row)))
