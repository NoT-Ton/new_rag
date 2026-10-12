"""Verify the published corpus/index using local files and PostgreSQL only.

This deliberately never creates an API client, embeds a query, changes approval,
or modifies database rows. Stored document vectors are used as five test queries.
The only output mutation is the verification JSON report.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from raglab.cli import setup
from raglab.core import digest, read_json, read_jsonl, write_json
from raglab.database import connect, open_store
from raglab.retrieval import load_index


SCORE_TOLERANCE = 2e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, config):
    corpus = read_json(root / "data/corpus.json")
    metadata = read_json(root / "data/index.json")
    manifest = read_json(root / "data/prepared/manifest.json")
    pages = corpus["pages"]
    chunks = corpus["chunks"]
    corpus_hash = corpus["corpus_hash"]
    chunk_ids = [c["chunk_id"] for c in chunks]
    page_ids = [p["page_id"] for p in pages]
    expected_pages = {f"{d['document_id']}.p{i:04d}"
                      for d in manifest["documents"] for i in range(1, d["pages"] + 1)}
    require(digest({k: v for k, v in corpus.items() if k != "corpus_hash"}) == corpus_hash,
            "Frozen corpus integrity hash mismatch")
    require(digest(manifest["documents"]) == manifest["source_hash"] == corpus["source_hash"],
            "Source manifest integrity/version mismatch")
    require(len(expected_pages) == len(pages) == 294 and set(page_ids) == expected_pages,
            "Expected all 294 unique source pages in the frozen corpus")
    require(all(p.get("reviewed") and p.get("vision") is not None for p in pages),
            "Frozen corpus contains an unaccepted or unread page")
    require(all(not p["vision"].get("issues") and
                all(not b.get("uncertain") and not b.get("issue") for b in p["vision"]["blocks"])
                for p in pages), "Frozen corpus contains an unresolved active extraction flag")
    require(len(chunk_ids) == len(set(chunk_ids)) and bool(chunk_ids), "Duplicate/empty chunk set")
    require(metadata["corpus_hash"] == corpus_hash and metadata["chunk_ids"] == chunk_ids,
            "Published index corpus/order mismatch")
    require(metadata["model"] == config.embedding_model and
            metadata["dimensions"] == config.embedding_dimensions == 4096,
            "Published index embedding model/dimensions mismatch")
    require(metadata["backend"] == "postgresql-pgvector-exact-cosine", "Unexpected retrieval backend")
    for doc in manifest["documents"]:
        require(sha256_file(root / "book" / doc["filename"]) == doc["sha256"],
                f"Source PDF hash mismatch: {doc['document_id']}")
    local_pages = read_jsonl(root / "data/prepared/pages.jsonl")
    require({p["page_id"]: p for p in local_pages} == {p["page_id"]: p for p in pages},
            "Prepared pages differ from the accepted frozen snapshot")

    vector_path = (root / metadata["path"]).resolve()
    require(vector_path.is_relative_to((root / "data/embeddings").resolve()),
            "Vector file is outside the local embedding directory")
    vectors = np.load(vector_path, allow_pickle=False)
    require(vectors.dtype == np.float32 and vectors.shape == (len(chunks), 4096),
            "NumPy vector dtype/shape mismatch")
    require(np.isfinite(vectors).all(), "Nonfinite NumPy vector")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    require(np.all(np.abs(norms - 1.0) <= SCORE_TOLERANCE), "Vectors are not normalized")
    vector_hash = hashlib.sha256(vectors.tobytes()).hexdigest()
    require(vector_hash == metadata["vector_hash"], "NumPy vector integrity hash mismatch")

    # The production loader independently checks the PG vector hash, chunk order,
    # corpus digest, dependency graph, glossary acceptance and valid vector norms.
    index = load_index(root, config)
    require([c.chunk_id for c in index.chunks] == chunk_ids, "Loader changed the chunk order")
    expected_loaded = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    require(np.array_equal(index.vectors, expected_loaded), "Loader vector normalization mismatch")

    with connect() as db:
        db.execute("SET TRANSACTION READ ONLY")
        version = db.execute("SELECT current_database(), current_setting('server_version'), "
                             "(SELECT extversion FROM pg_extension WHERE extname='vector')").fetchone()
        require(version[0] == "raglab" and bool(version[2]), "Wrong database or missing pgvector extension")
        embedding_type = db.execute("SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                                    "WHERE attrelid='raglab.chunks'::regclass AND attname='embedding'").fetchone()[0]
        count, min_dim, max_dim = db.execute("SELECT count(*), min(vector_dims(embedding)), "
                                           "max(vector_dims(embedding)) FROM raglab.chunks WHERE corpus_hash=%s",
                                           (corpus_hash,)).fetchone()
        require(embedding_type == "vector(4096)" and count == len(chunks) and min_dim == max_dim == 4096,
                "PG vector schema/count/dimension mismatch")
        published_corpus = db.execute("SELECT payload FROM raglab.corpus_versions WHERE corpus_hash=%s",
                                      (corpus_hash,)).fetchone()
        require(published_corpus is not None and published_corpus[0] == corpus,
                "PG frozen corpus payload mismatch")
        published_pages = dict(db.execute("SELECT page_id,payload FROM raglab.pages WHERE corpus_hash=%s",
                                         (corpus_hash,)).fetchall())
        require(published_pages == {p["page_id"]: p for p in pages},
                "PG frozen pages differ from the accepted 294-page snapshot")
        prepared_pages = dict(db.execute("SELECT page_id,payload FROM raglab.prepared_pages WHERE source_hash=%s",
                                        (corpus["source_hash"],)).fetchall())
        require(prepared_pages == {p["page_id"]: p for p in pages},
                "PG editable pages differ from accepted frozen pages")
        rows = db.execute("SELECT chunk_id,embedding::text,metadata,body FROM raglab.chunks "
                          "WHERE corpus_hash=%s", (corpus_hash,)).fetchall()
        stored = {cid: (v, payload, text) for cid, v, payload, text in rows}
        require(set(stored) == set(chunk_ids), "PG chunk ID set mismatch")
        pg_vectors = np.asarray([json.loads(stored[cid][0]) for cid in chunk_ids], dtype=np.float32)
        require(np.array_equal(pg_vectors, vectors), "PG/NumPy vectors differ in corpus chunk order")
        require(hashlib.sha256(pg_vectors.tobytes()).hexdigest() == vector_hash,
                "PG/NumPy vector byte hashes differ")
        require(all(stored[c["chunk_id"]][1] == c and stored[c["chunk_id"]][2] == c["text"] for c in chunks),
                "PG chunk metadata/text payload mismatch")

        # Compute independent cosine in float64, without using Index.dense or
        # cached API queries. A stored vector is a realistic dimension/norm test
        # while remaining entirely offline. Near-equal scores may exchange rank
        # within 2*tolerance; clearly better items must occur above worse items.
        matrix64 = vectors.astype(np.float64)
        position = {cid: i for i, cid in enumerate(chunk_ids)}
        query_positions = np.unique(np.linspace(0, len(chunks) - 1, min(5, len(chunks)), dtype=int))
        k = min(50, len(chunks))
        queries = []
        for query_position in query_positions:
            query = vectors[query_position]
            query64 = query.astype(np.float64)
            similarities = (matrix64 @ query64) / (norms * np.linalg.norm(query64))
            expected_order = sorted(range(len(chunks)), key=lambda i: (-float(similarities[i]), chunk_ids[i]))
            returned = db.execute("SELECT chunk_id,similarity FROM raglab.match_chunks(%s,%s::vector,%s)",
                                  (corpus_hash, json.dumps(query.tolist()), k)).fetchall()
            returned_ids = [cid for cid, _ in returned]
            require(len(returned_ids) == len(set(returned_ids)) == k and set(returned_ids) <= set(chunk_ids),
                    "Cosine search omitted/duplicated/introduced chunks")
            expected_returned_scores = np.asarray([similarities[position[cid]] for cid in returned_ids])
            returned_scores = np.asarray([score for _, score in returned], dtype=float)
            max_error = float(np.max(np.abs(returned_scores - expected_returned_scores)))
            require(np.isfinite(returned_scores).all() and max_error <= SCORE_TOLERANCE,
                    "PG cosine scores differ from independent NumPy cosine")
            boundary = float(similarities[expected_order[k - 1]])
            tie_band = 2 * SCORE_TOLERANCE
            mandatory = {chunk_ids[i] for i in expected_order if similarities[i] > boundary + tie_band}
            require(mandatory <= set(returned_ids) and np.min(expected_returned_scores) >= boundary - tie_band,
                    "PG top-k excludes a clearly higher-scoring item")
            # Any later item beating an earlier item beyond the tie band fails.
            smallest_earlier_score = float("inf")
            for score in expected_returned_scores:
                require(score <= smallest_earlier_score + tie_band,
                        "PG cosine rank reverses a non-tied pair")
                smallest_earlier_score = min(smallest_earlier_score, float(score))
            require(float(np.max(expected_returned_scores)) >= 1.0 - SCORE_TOLERANCE,
                    "Stored-vector cosine query did not return its own/duplicate vector")
            queries.append({"query_chunk_id": chunk_ids[query_position], "returned": k,
                            "max_cosine_error": max_error, "ranking_matches_with_ties": True,
                            "strict_top_k_ids_match": returned_ids == [chunk_ids[i] for i in expected_order[:k]],
                            "top_5": [{"chunk_id": cid, "similarity": float(score)}
                                      for cid, score in returned[:5]]})

    return {"status": "passed", "corpus_hash": corpus_hash, "vector_hash": vector_hash,
            "model": config.embedding_model, "backend": metadata["backend"],
            "pages": len(pages), "accepted_pages": sum(bool(p["reviewed"]) for p in pages),
            "documents": len(manifest["documents"]), "chunks": len(chunks), "dimensions": 4096,
            "vector_dtype": str(vectors.dtype), "vector_norm_min": float(norms.min()),
            "vector_norm_max": float(norms.max()), "postgres_version": version[1],
            "pgvector_version": version[2], "embedding_column_type": embedding_type,
            "source_pdf_hashes_match": True, "corpus_hash_matches": True,
            "accepted_page_payloads_match": True, "chunk_payloads_match": True,
            "numpy_pg_vector_bytes_match": True, "loader_integrity_checks_pass": True,
            "score_tolerance": SCORE_TOLERANCE, "rank_tie_band": 2 * SCORE_TOLERANCE,
            "cosine_queries": queries, "external_api_calls": 0}


def main():
    root, config = setup(Path(__file__).resolve().parents[1])
    output = root / "outputs/preparation/embedding_verification.json"
    started = time.perf_counter()
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "external_api_calls": 0}
    ledger_before = digest(open_store(root).ledger())
    try:
        report.update(verify(root, config))
        require(digest(open_store(root).ledger()) == ledger_before,
                "API ledger changed during offline verification")
        report["api_ledger_unchanged"] = True
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      elapsed_seconds=time.perf_counter() - started)
        write_json(output, report)
        raise
    report.update(completed_at=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.perf_counter() - started)
    write_json(output, report)
    print(json.dumps({key: report[key] for key in ("status", "pages", "chunks", "dimensions",
                                                  "numpy_pg_vector_bytes_match", "external_api_calls")}
                     | {"cosine_queries": len(report["cosine_queries"]),
                        "max_cosine_error": max(q["max_cosine_error"] for q in report["cosine_queries"])},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
