"""Embed the accepted, frozen corpus under the existing preparation budget."""
from datetime import datetime, timezone
from pathlib import Path
import time

from raglab.api import OpenRouter
from raglab.cli import setup
from raglab.core import digest, read_json, write_json
from raglab.retrieval import build_vector_index


def main():
    root, config = setup(Path(__file__).resolve().parents[1])
    corpus = read_json(root / "data/corpus.json")
    if digest({k: v for k, v in corpus.items() if k != "corpus_hash"}) != corpus["corpus_hash"]:
        raise ValueError("Frozen corpus integrity check failed before embedding")
    if not all(p["reviewed"] for p in corpus["pages"]):
        raise ValueError("Embedding requires the accepted corpus snapshot")
    estimate = read_json(root / "outputs/preparation/embedding_estimate.json")
    if estimate["corpus_hash"] != corpus["corpus_hash"] or not estimate.get("model_available"):
        raise ValueError("Recompute embedding estimate for this corpus")
    started = time.perf_counter()
    path = root / "outputs/preparation/embedding_run.json"
    client = OpenRouter(root, config, "preparation-v1", "embed", corpus["corpus_hash"])
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
        "corpus_hash": corpus["corpus_hash"], "model": config.embedding_model,
        "dimensions": config.embedding_dimensions, "chunks": len(corpus["chunks"]),
        "batch": "preparation-v1", "batch_cap_usd": config.max_batch_usd,
        "estimated_current_cost_usd": estimate["estimated_current_cost_usd"]}
    write_json(path, report)
    try:
        metadata = build_vector_index(root, client, config, batch_size=16)
    except Exception as exc:
        report.update(status="interrupted", elapsed_seconds=time.perf_counter() - started,
            error_type=type(exc).__name__, error=str(exc), api_summary=client.summary())
        write_json(path, report)
        raise
    report.update(status="complete", completed_at=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter() - started, vector_hash=metadata["vector_hash"],
        vector_path=metadata["path"], backend=metadata["backend"], api_summary=client.summary())
    write_json(path, report)
    print({"status": "complete", "chunks": report["chunks"], "dimensions": report["dimensions"],
        "api_calls": report["api_summary"]["api_calls"], "cache_hits": report["api_summary"]["cache_hits"],
        "paid_cost_usd": report["api_summary"]["paid_cost_usd"], "elapsed_seconds": report["elapsed_seconds"]}, flush=True)


if __name__ == "__main__":
    main()
