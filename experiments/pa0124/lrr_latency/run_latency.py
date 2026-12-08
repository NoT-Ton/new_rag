"""Isolated held-out LRR8 latency run using the frozen study-v2 implementation."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from threading import Lock, local
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from filelock import FileLock
from raglab.api import APIError, BudgetExceeded, OpenRouter, Store
from raglab.cli import setup
from raglab.core import Chunk, TokenCounter, digest, read_json, read_jsonl
from raglab.retrieval import Index
from raglab.study import credits
from raglab.study_v2.base import ResearchClient, VERSION
from raglab.study_v2.execution import bounded_parallel
from raglab.study_v2.runner import Runner
from run_fresh_baselines_v2 import validate_parent

OUT = ROOT / "outputs/lrr_latency_8w_20261115"
CAP_USD = 3.0

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temporary, path)

class CappedStore(Store):
    def reserve(self, batch, phase, key, model, cost, limit):
        return super().reserve(batch, phase, key, model, cost, min(limit, CAP_USD))

class IsolatedClient:
    """Retain the original HTTP, schema and retry methods with a local store."""
    def __init__(self, root, config, phase, namespace, store):
        self.root, self.config = root, config
        self.batch, self.phase = "lrr8-latency-20261115", phase
        self.namespace = VERSION + ":" + namespace
        self.store, self.transport = store, None
        self.events = []
        self._decode_state = local()

class AnswerClient(IsolatedClient, OpenRouter):
    pass

class RankClient(IsolatedClient, ResearchClient):
    pass

class FileConversationStore:
    def __init__(self, directory):
        self.directory = directory

    def path(self, run_id, method, conversation_id):
        return self.directory / (digest([run_id, method, conversation_id]) + ".json")

    def read(self, run_id, method, conversation_id):
        path = self.path(run_id, method, conversation_id)
        rows = read_json(path) if path.exists() else []
        if [r["turn_index"] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError("Conversation checkpoint has a missing turn")
        return rows

    def save(self, run_id, method, conversation_id, row):
        rows = self.read(run_id, method, conversation_id)
        n = row["turn_index"]
        if n <= len(rows):
            if rows[n - 1] != row:
                raise ValueError("Conflicting conversation checkpoint")
            return
        if n != len(rows) + 1:
            raise ValueError("Conversation turns must remain sequential")
        save(self.path(run_id, method, conversation_id), rows + [row])

def csv_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def historical_rows():
    source = ROOT / "outputs/study_v2/final_projection/results.jsonl"
    rows = {}
    with source.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["method"] == "M3" and row["split"] == "test":
                if row["question_id"] in rows:
                    raise ValueError("Duplicate historical LRR result")
                rows[row["question_id"]] = row
    if len(rows) != 120:
        raise ValueError("Historical held-out result count changed")
    return rows

def summarize(heldout, store, manifest, outdir):
    historical = historical_rows()
    records, paired = [], []
    for case in heldout:
        file = outdir / "answers" / (case["question_id"] + ".json")
        if not file.exists():
            continue
        row = read_json(file)
        records.append(row)
        old = historical[case["question_id"]]
        new_seconds = row["latency_including_failed_attempts_seconds"]
        old_seconds = old["elapsed_seconds"]
        paired.append({
            "question_id": case["question_id"], "conversation_id": case["conversation_id"],
            "historical_workers": 4, "new_workers": 8,
            "historical_elapsed_seconds": old_seconds, "new_elapsed_seconds": new_seconds,
            "difference_seconds_new_minus_historical": new_seconds - old_seconds,
            "difference_percent": (new_seconds / old_seconds - 1) * 100,
            "historical_cache_hits": old["usage"]["cache_hits"],
            "new_cache_hits": row["usage"]["cache_hits"],
            "new_api_calls": row["usage"]["api_calls"],
            "new_paid_cost_usd": row["usage"]["paid_cost_usd"],
            "new_failed_attempts": row["failed_attempts"],
            "new_retrieval_backend": "numpy-exact-cosine",
        })
    ledger = store.ledger("lrr8-latency-20261115")
    summary = {
        "updated_at": now(), "run_id": manifest["run_id"], "completed": len(records),
        "expected": len(heldout), "complete": len(records) == len(heldout),
        "historical_n": len(historical), "new_workers": 8, "historical_workers": 4,
        "paid_and_reserved_usd": sum(r["cost"] for r in ledger),
        "confirmed_paid_usd": sum(r["cost"] for r in ledger if r["status"] == "ok"),
        "http_error_counts": dict((status, sum(r["status"] == status for r in ledger))
                                  for status in sorted({r["status"] for r in ledger if r["status"] != "ok"})),
        "cache_hits_completed_answers": sum(r["usage"]["cache_hits"] for r in records),
        "failed_attempts_completed_answers": sum(r["failed_attempts"] for r in records),
        "comparison_conditions": manifest["comparison_conditions"],
    }
    if paired:
        old = np.asarray([r["historical_elapsed_seconds"] for r in paired])
        new = np.asarray([r["new_elapsed_seconds"] for r in paired])
        summary["matched_completed"] = {
            "n": len(paired),
            "historical_p50_seconds": float(np.quantile(old, .5)),
            "historical_p95_seconds": float(np.quantile(old, .95)),
            "new_p50_seconds": float(np.quantile(new, .5)),
            "new_p95_seconds": float(np.quantile(new, .95)),
            "historical_mean_seconds": float(old.mean()), "new_mean_seconds": float(new.mean()),
            "paired_median_difference_seconds": float(np.median(new - old)),
            "new_faster_questions": int(sum(new < old)),
            "new_slower_questions": int(sum(new > old)),
        }
        csv_file(outdir / "per_question_latency.csv", paired)
    save(outdir / "summary.json", summary)
    return summary

def run(outdir, prepare_only):
    root, config = setup(ROOT)
    lock, snapshot = validate_parent(root, config)
    heldout = [q for q in snapshot["questions"] if q["split"] == "test"]
    assert len(heldout) == 120
    corpus, metadata = read_json(root / "data/corpus.json"), read_json(root / "data/index.json")
    vectors = np.load(root / metadata["path"])
    assert hashlib.sha256(vectors.tobytes()).hexdigest() == metadata["vector_hash"]
    assert metadata["chunk_ids"] == [c["chunk_id"] for c in corpus["chunks"]]
    assert digest({k: v for k, v in corpus.items() if k != "corpus_hash"}) == corpus["corpus_hash"]
    assert metadata["corpus_hash"] == corpus["corpus_hash"]
    manifest = {
        "version": "isolated-lrr8-latency-v1", "workers": 8, "questions": 120,
        "parent_run_id": lock["run_id"], "parent_lock_hash": digest(lock),
        "question_ids": [q["question_id"] for q in heldout], "question_hash": digest(heldout),
        "config": asdict(config), "providers": lock["providers"],
        "m3_candidates": 50, "m3_batch_size": 5, "m3_rerank_workers_per_question": 2,
        "controller_hash": digest(Path(__file__).read_text(encoding="utf8")),
        "vector_hash": metadata["vector_hash"], "task_cost_cap_usd": CAP_USD,
        "source_code_and_parent_locks_unchanged": True, "grading": False,
        "comparison_conditions": {
            "historical": "October 2026 saved LRR4 results, PostgreSQL exact cosine, existing cache conditions and interleaved grading",
            "new": "November 2026 LRR8, identical vector snapshot with supported NumPy exact cosine, isolated cold application cache, no grading",
            "fallback_reason": "Organizational Device Guard blocks the project PostgreSQL executable",
            "interpretation": "Observed latency comparison across runs. Worker count, date, backend, grading load and cache conditions differ",
        },
    }
    manifest["run_id"] = digest(manifest)[:20]
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "manifest.json").exists():
        assert read_json(outdir / "manifest.json") == manifest, "A prior run uses different settings"
    else:
        save(outdir / "manifest.json", manifest)
    store = CappedStore(outdir / "api/cache.sqlite")
    grouped = defaultdict(list)
    for case in heldout:
        grouped[case["conversation_id"] or case["question_id"]].append(case)
    jobs = [{"job_id": key, "cases": sorted(cases, key=lambda q: q["turn_index"])}
            for key, cases in sorted(grouped.items())]
    assert len(jobs) == 88
    print(json.dumps({"prepared": True, "run_id": manifest["run_id"], "questions": 120, "jobs": 88,
                      "workers": 8, "cap_usd": CAP_USD, "backend": "numpy-exact-cosine"}), flush=True)
    if prepare_only:
        return
    balance = credits()
    save(outdir / "credit_before.json", balance)
    if balance["remaining_credits_usd"] < CAP_USD:
        raise BudgetExceeded("Available API credit is below the isolated experiment cap")
    index = Index([Chunk(**c) for c in corpus["chunks"]], vectors,
                  read_jsonl(root / "data/study_v1/glossary.jsonl"), allow_ai_verified=True)
    counter = TokenCounter(config.answer_model, root / "data/tokenizers")
    history = FileConversationStore(outdir / "history")
    progress_lock = Lock()
    save(outdir / "execution.json", {"started_at": now(), "workers": 8, "status": "running"})
    started = time.perf_counter()

    def work(job):
        for case in job["cases"]:
            target = outdir / "answers" / (case["question_id"] + ".json")
            if target.exists():
                continue
            checkpoint = history.read(manifest["run_id"], "M3", job["job_id"])
            recovered = next((r for r in checkpoint if r["turn_index"] == case["turn_index"]), None)
            if recovered is not None:
                row = recovered
                failed_attempts, prior_seconds = 0, 0
            else:
                prior_seconds = 0.0
                for failed_attempts in range(2):
                    attempt = uuid4().hex
                    namespace = manifest["run_id"] + ":" + case["question_id"] + ":" + attempt
                    client = AnswerClient(root, config, "lrr8_answer", namespace + ":answer", store)
                    ranker = RankClient(root, config, "lrr8_rerank", namespace + ":rerank", store)
                    runner = Runner(index, client, counter, config, manifest["run_id"], store=history, rerank_client=ranker)
                    attempt_start = time.perf_counter()
                    try:
                        row = runner.ask(job["job_id"], case["question"], "M3", turn_index=case["turn_index"])
                        break
                    except (BudgetExceeded, APIError):
                        raise
                    except ValueError as error:
                        prior_seconds += time.perf_counter() - attempt_start
                        save(outdir / "failed_attempts" / (case["question_id"] + "-" + attempt + ".json"),
                             {"question_id": case["question_id"], "error_type": type(error).__name__,
                              "error": str(error), "elapsed_seconds": prior_seconds, "namespace": namespace})
                        if failed_attempts:
                            raise
            row = {**row, "question_id": case["question_id"], "conversation_id": case["conversation_id"],
                   "case_hash": digest(case), "run_id": manifest["run_id"], "workers": 8,
                   "completed_at": now(), "failed_attempts": failed_attempts,
                   "latency_including_failed_attempts_seconds": row["elapsed_seconds"] + prior_seconds}
            save(target, row)
            with progress_lock:
                summary = summarize(heldout, store, manifest, outdir)
                print(json.dumps({"completed": summary["completed"], "question": case["question_id"],
                                  "seconds": round(row["latency_including_failed_attempts_seconds"], 2),
                                  "paid_reserved_usd": round(summary["paid_and_reserved_usd"], 4)}), flush=True)

    error = None
    try:
        bounded_parallel(jobs, work, workers=8)
    except BaseException as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        with progress_lock:
            summary = summarize(heldout, store, manifest, outdir)
        validate_parent(root, config)
        save(outdir / "execution.json", {"finished_at": now(), "workers": 8,
             "status": "complete" if summary["complete"] else "interrupted",
             "wall_clock_seconds": time.perf_counter() - started, "error": error})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--outdir", type=Path, default=OUT)
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    if not outdir.is_relative_to((ROOT / "outputs").resolve()):
        parser.error("--outdir must be under the project outputs directory")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(outdir) + ".controller.lock", timeout=0):
        run(outdir, args.prepare_only)


if __name__ == "__main__":
    main()
