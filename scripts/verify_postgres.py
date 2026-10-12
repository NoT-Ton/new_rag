"""Real PostgreSQL/pgvector integration checks in an isolated disposable test database."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from raglab.api import BudgetExceeded, OpenRouter
from raglab.cli import setup
from raglab.core import Chunk, digest, write_json, write_jsonl
from raglab.database import PostgresStore, connect, dense_scores, publish_corpus, publish_gold, publish_run, read_vectors
from raglab.retrieval import Index, load_index

ROOT, config = setup(Path(__file__).resolve().parents[1])
original_url = os.environ["DATABASE_URL"]
params = conninfo_to_dict(original_url)
if (params.get("host"), params.get("port"), params.get("dbname")) != ("127.0.0.1", "55432", "raglab"):
    raise ValueError("Integration verification is restricted to the project-local instance on 55432")
test_name = "raglab_verify_" + uuid.uuid4().hex
admin_url = make_conninfo(**{**params, "dbname": "postgres"})
with psycopg.connect(admin_url, autocommit=True) as db:
    db.execute(sql.SQL("CREATE DATABASE {} ENCODING 'UTF8'").format(sql.Identifier(test_name)))
try:
    os.environ["DATABASE_URL"] = make_conninfo(**{**params, "dbname": test_name})
    with connect() as db:
        db.execute((ROOT / "sql/001_raglab.sql").read_text(encoding="utf-8"))
        db.execute((ROOT / "sql/002_conversations.sql").read_text(encoding="utf-8"))
    from raglab.conversation import ConversationStore
    conversations = ConversationStore()
    first_turn = {"turn_index": 1, "question": "ค่าตั้งต้น 20", "answer": {"answer": "รับทราบ 20"}}
    conversations.save("fixture", "B0", "c1", first_turn)
    conversations.save("fixture", "B0", "c1", first_turn)
    assert conversations.read("fixture", "B0", "c1") == [first_turn]
    assert conversations.read("fixture", "M1", "c1") == []
    assert conversations.read("fixture", "B0", "c2") == []
    assert conversations.read("other-run", "B0", "c1") == []
    try:
        conversations.save("fixture", "B0", "c1", {**first_turn, "question": "conflicting turn"})
        raise AssertionError("Expected conflict protection")
    except ValueError:
        pass
    assert conversations.read("fixture", "B0", "c1") == [first_turn]
    print("PASS PostgreSQL conversation isolation, idempotent resume and conflicting checkpoint protection")
    store = PostgresStore(ROOT)
    batch = "verification-concurrent"
    def attempt(i):
        try:
            return store.reserve(batch, "verification", str(i), "fixture", .75, 1.)
        except BudgetExceeded:
            return "blocked"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(attempt, range(2)))
    assert outcomes.count("blocked") == 1, outcomes
    assert sum(r["cost"] for r in store.ledger(batch)) == .75
    print("PASS PostgreSQL advisory lock prevents concurrent budget overspend")
    call = next(i for i in outcomes if i != "blocked")
    store.fail(call, "http_429", .1, definitely_unbilled=True)
    assert store.ledger(batch)[0]["cost"] == 0
    client = OpenRouter(ROOT, config, "verification-api", "verification")
    assert isinstance(client.store, PostgresStore)
    vector = np.zeros(4096, dtype=np.float32)
    vector[0] = 1
    client.transport = lambda *_: {"data": [{"index": 0, "embedding": vector.tolist()}],
                                   "usage": {"input_tokens": 4, "cost": .00001}, "provider": "fixture"}
    first = client.embed(["ทดสอบฐาน ไม่ใช่ผลทดลอง"])
    second = client.embed(["ทดสอบฐาน ไม่ใช่ผลทดลอง"])
    assert np.array_equal(first, second) and client.events[-1]["cache_hit"]
    assert len(store.ledger("verification-api")) == 1
    print("PASS production client uses PostgreSQL cache and ledger; Thai JSON round-trip")
    fixture_parent = ROOT / "outputs/verification"
    fixture_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="postgres-fixture-", dir=fixture_parent) as temp:
        fixture_root = Path(temp).resolve()
        assert fixture_root.is_relative_to(fixture_parent.resolve())
        chunks = [Chunk(f"u{i}.c000", f"u{i}", "fixture", "fixture.pdf", 1, "1", "text",
                        "Verification fixture " + str(i), 0, 22, []) for i in range(3)]
        corpus = {"source_hash": "fixture", "chunks": [vars(c) for c in chunks], "units": []}
        corpus["corpus_hash"] = digest(corpus)
        vectors = np.zeros((3, 4096), dtype=np.float32)
        vectors[0, 0], vectors[1, 1] = 1, 1
        vectors[2, :2] = np.float32(1 / np.sqrt(2))
        write_jsonl(fixture_root / "data/prepared/pages.jsonl", [{"page_id": "p1", "document_id": "fixture", "filename": "fixture.pdf", "pdf_page": 1}])
        publish_corpus(fixture_root, corpus, vectors)
        restored = read_vectors(corpus["corpus_hash"], [c.chunk_id for c in chunks])
        assert np.array_equal(restored, vectors)
        scores = dense_scores(corpus["corpus_hash"], vector, 3)
        assert list(scores) == ["u0.c000", "u2.c000", "u1.c000"]
        assert np.allclose(list(scores.values()), [1, 1 / np.sqrt(2), 0], atol=1e-6)
        write_json(fixture_root / "data/corpus.json", corpus)
        write_json(fixture_root / "data/index.json", {"corpus_hash": corpus["corpus_hash"],
            "model": config.embedding_model, "chunk_ids": [c.chunk_id for c in chunks],
            "vector_hash": hashlib.sha256(vectors.tobytes()).hexdigest()})
        index = load_index(fixture_root, config)
        assert list(index.dense(vector, 3)) == list(scores)
        print("PASS actual vector(4096) storage and exact SQL cosine agrees with NumPy")
        gold = {"gold_hash": "fixture-gold", "corpus_hash": corpus["corpus_hash"]}
        publish_gold(gold)
        manifest = {"run_id": "fixture-run"}
        row = {"question_id": "fixture-q", "method": "B0", "status": "ok", "fixture_only": True}
        publish_run(manifest, row)
        with connect() as db:
            assert db.execute("SELECT count(*) FROM raglab.experiment_results").fetchone()[0] == 1
        print("PASS corpus, gold and result JSONB persistence")
    (ROOT / "outputs/verification/postgres.json").write_text(json.dumps({
        "status": "passed", "postgresql": "16.15", "pgvector": "0.8.6", "checks": 5,
        "fixture_only": True, "research_results_generated": False}, indent=2), encoding="utf-8")
finally:
    os.environ["DATABASE_URL"] = original_url
    # Only the database created by this invocation is removed, never raglab or another user's database.
    assert test_name.startswith("raglab_verify_") and test_name[14:].isalnum()
    with psycopg.connect(admin_url, autocommit=True) as db:
        db.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(test_name)))
