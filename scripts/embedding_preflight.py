"""Estimate embedding cost and verify current OpenRouter credits/model rates."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import urllib.request

from raglab.cli import setup
from raglab.core import TokenCounter, digest, read_json, write_json
from raglab.database import open_store


def main():
    root, config = setup(Path(__file__).resolve().parents[1])
    corpus = read_json(root / "data/corpus.json")
    assert digest({k: v for k, v in corpus.items() if k != "corpus_hash"}) == corpus["corpus_hash"]
    counter = TokenCounter(config.embedding_model, root / "data/tokenizers")
    tokens = sum(counter.count(c["text"]) for c in corpus["chunks"])
    estimate = tokens * config.rates_usd_per_million["embedding"]["input"] / 1_000_000
    ledger = open_store(root).ledger("preparation-v1")
    used = sum(r["cost"] for r in ledger)
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "corpus_hash": corpus["corpus_hash"],
        "model": config.embedding_model, "dimensions": config.embedding_dimensions,
        "chunks": len(corpus["chunks"]), "embedding_input_tokens": tokens,
        "estimated_cost_at_configured_ceiling_usd": estimate, "batch_size": 16,
        "expected_calls": math.ceil(len(corpus["chunks"]) / 16), "batch": "preparation-v1",
        "batch_cap_usd": config.max_batch_usd, "previous_spend_and_reservations_usd": used}
    write_json(root / "outputs/preparation/embedding_estimate.json", result)
    print(result, flush=True)
    with urllib.request.urlopen("https://openrouter.ai/api/v1/embeddings/models", timeout=30) as response:
        models = json.load(response)["data"]
    model = next(m for m in models if m["id"] == config.embedding_model)
    price = float(model["pricing"]["prompt"]) * 1_000_000
    if not math.isfinite(price) or price < 0 or price > config.rates_usd_per_million["embedding"]["input"]:
        raise ValueError("Current model rate exceeds the configured conservative ceiling")
    request = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={
        "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        credits = json.load(response)["data"]
    remaining = credits["total_credits"] - credits["total_usage"]
    result.update(current_model_input_usd_per_million=price, estimated_current_cost_usd=tokens * price / 1_000_000,
        remaining_credits_usd=remaining, budget_available_usd=config.max_batch_usd - used,
        model_available=True, corpus_hash_verified=True)
    if estimate > min(remaining, config.max_batch_usd - used):
        raise ValueError("Estimated embedding spend exceeds remaining credits or batch budget")
    write_json(root / "outputs/preparation/embedding_estimate.json", result)
    write_json(root / "outputs/preparation/embedding_model_status.json",
        {k: model.get(k) for k in ("id", "name", "context_length", "pricing", "architecture", "supported_parameters")})
    print({"model_available": True, "estimated_current_cost_usd": result["estimated_current_cost_usd"],
        "remaining_credits_usd": remaining, "budget_available_usd": result["budget_available_usd"]}, flush=True)


if __name__ == "__main__":
    main()
