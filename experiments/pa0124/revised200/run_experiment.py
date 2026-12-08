"""Isolated revised-200 DR/LAHR/LRR generation and offline retrieval evaluation.

--prepare-only performs local validation and creates only this run's files.
--run explicitly enables OpenRouter requests under one aggregate US$3 cap.
No original snapshots, PostgreSQL tables, or application caches are written.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
from threading import Event, Lock, local
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
# Pin local numerical work and tokenizers before importing their libraries.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from filelock import FileLock
from raglab.api import APIError, BudgetExceeded, OpenRouter, Store
from raglab.cli import setup
from raglab.core import Chunk, TokenCounter, digest, read_json, read_jsonl
from raglab.retrieval import Index
from raglab.study import credits
from raglab.study_v2.base import ResearchClient, VERSION
from raglab.study_v2.runner import Runner
from run_fresh_baselines_v2 import validate_parent


PROTOCOL = "isolated-revised200-three-methods-8w-v1"
OUT = ROOT / "outputs/pa0124_hard_rerun_20261115"
METHODS = ("B0", "M1", "M3")
METHOD_LABELS = {"B0": "DR", "M1": "LAHR", "M3": "LRR"}
WORKERS = 8
CAP_USD = 3.0
BATCH = "pa0124-hard-revised200-20261115"
EXPECTED_SPLITS = {"dev": 30, "test": 120, "new50": 50}
EXPECTED_ELIGIBLE = {"dev": 27, "test": 108, "new50": 45}
METRIC_SCRIPT = Path(__file__).resolve().parents[1] / 'retrieval' / 'recompute_retrieval.py'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


class CappedStore(Store):
    """All three methods share this atomic ledger and the same batch cap."""
    def reserve(self, batch, phase, key, model, cost, limit):
        if batch != BATCH:
            raise ValueError("The isolated experiment must use its one aggregate batch")
        return super().reserve(batch, phase, key, model, cost, min(limit, CAP_USD))


class IsolatedClient:
    """Use frozen HTTP/schema/retry logic with this run's SQLite store only."""
    def __init__(self, root, config, phase, namespace, store):
        self.root, self.config = root, config
        self.batch, self.phase = BATCH, phase
        self.namespace = VERSION + ":" + namespace
        self.store, self.transport = store, None
        self.events = []
        self._decode_state = local()


class AnswerClient(IsolatedClient, OpenRouter):
    pass


class RankClient(IsolatedClient, ResearchClient):
    pass


class FileConversationStore:
    """Method-specific sequential histories, without the default SQL store."""
    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, run_id, method, conversation_id):
        return self.directory / (digest([run_id, method, conversation_id]) + ".json")

    def read(self, run_id, method, conversation_id):
        path = self.path(run_id, method, conversation_id)
        rows = read_json(path) if path.exists() else []
        if [r["turn_index"] for r in rows] != list(range(1, len(rows) + 1)):
            raise ValueError("Conversation checkpoint has a missing or repeated turn")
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


def eligible(case):
    return (case.get("grounding") in {"corpus", "mixed"}
            and bool(case.get("facets"))
            and not bool((case.get("reference_audit") or {}).get("needs_review")))


def load_metric_module():
    spec = importlib.util.spec_from_file_location("revised200_literal_metrics", METRIC_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases_from(path):
    value = read_json(path)
    cases = value.get("questions") if isinstance(value, dict) else None
    if not isinstance(cases, list):
        raise ValueError(f"Snapshot needs a questions list: {path.name}")
    if len(cases) != 200 or len({q["question_id"] for q in cases}) != 200:
        raise ValueError("This run requires exactly 200 unique questions")
    if Counter(q["split"] for q in cases) != EXPECTED_SPLITS:
        raise ValueError("Revised snapshot split counts differ")
    if Counter(q["split"] for q in cases if eligible(q)) != EXPECTED_ELIGIBLE:
        raise ValueError("Revised snapshot retrieval denominators differ")
    return value, cases


def jobs_for(cases, seed):
    grouped = defaultdict(list)
    for case in cases:
        grouped[case.get("conversation_id") or case["question_id"]].append(case)
    jobs = []
    for key, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda q: q["turn_index"])
        if [q["turn_index"] for q in ordered] != list(range(1, len(ordered) + 1)):
            raise ValueError("Question groups need contiguous sequential turns")
        if any(q.get("conversation_id") for q in ordered):
            if len(ordered) != 3 or len({q["conversation_id"] for q in ordered}) != 1:
                raise ValueError("Every conversational job must contain its three turns")
        elif len(ordered) != 1:
            raise ValueError("A standalone job must contain one question")
        jobs.append({"job_id": key, "cases": ordered})
    if len(jobs) != 150 or Counter(len(j["cases"]) for j in jobs) != {1: 125, 3: 25}:
        raise ValueError("Revised benchmark must retain 125 singles and 25 three-turn chats")
    random.Random(seed).shuffle(jobs)
    return jobs


def budget_summary(store):
    ledger = store.ledger(BATCH)
    used = math.fsum(float(row["cost"]) for row in ledger)
    if used > CAP_USD + 1e-9:
        raise BudgetExceeded("Aggregate paid/retained spend exceeds the isolated cap")
    return {"cap_usd": CAP_USD, "paid_and_reserved_usd": used,
            "confirmed_paid_usd": math.fsum(float(r["cost"]) for r in ledger if r["status"] == "ok"),
            "remaining_cap_usd": max(0.0, CAP_USD - used),
            "api_calls": len(ledger), "api_status_counts": dict(Counter(r["status"] for r in ledger))}


def prepare(root, config, outdir):
    """Only local validation/read/write operations; no credits or API requests."""
    parent_lock, parent_snapshot = validate_parent(root, config)
    snapshot_path = outdir / "snapshot.json"
    evaluation_path = outdir / "evaluation_questions.json"
    overlay_path = outdir / "gold_quote_format_overlay.json"
    if not all(p.is_file() for p in (snapshot_path, evaluation_path, overlay_path)):
        raise ValueError("Freeze reviewed cases and evaluation quote-format overlay before preparing the run")
    snapshot, cases = cases_from(snapshot_path)
    evaluation, evaluation_cases = cases_from(evaluation_path)
    evaluations = {q["question_id"]: q for q in evaluation_cases}
    if set(evaluations) != {q["question_id"] for q in cases}:
        raise ValueError("Raw and evaluation snapshots have different question IDs")
    changed_proof_ids = []
    for case in cases:
        evaluation_case = evaluations[case["question_id"]]
        if {k: v for k, v in case.items() if k != "facets"} != {k: v for k, v in evaluation_case.items() if k != "facets"}:
            raise ValueError("Evaluation overlay may change literal facets only, never question or answer content")
        if digest(case["facets"]) != digest(evaluation_case["facets"]):
            changed_proof_ids.append(case["question_id"])
    if len(changed_proof_ids) != 8:
        raise ValueError("Expected the declared eight old proof-format repairs")
    corpus, metadata = read_json(root / "data/corpus.json"), read_json(root / "data/index.json")
    if digest({k: v for k, v in corpus.items() if k != "corpus_hash"}) != corpus["corpus_hash"]:
        raise ValueError("Frozen corpus hash changed")
    if metadata["corpus_hash"] != corpus["corpus_hash"]:
        raise ValueError("Vector index belongs to another corpus")
    vector_path = (root / metadata["path"]).resolve()
    vectors = np.load(vector_path, allow_pickle=False)
    if hashlib.sha256(vectors.tobytes()).hexdigest() != metadata["vector_hash"]:
        raise ValueError("Frozen vector contents changed")
    if metadata["chunk_ids"] != [c["chunk_id"] for c in corpus["chunks"]]:
        raise ValueError("Vector chunk order differs")
    if config.answer_model != "qwen/qwen3-30b-a3b-instruct-2507" or config.embedding_model != "qwen/qwen3-embedding-8b":
        raise ValueError("Use the frozen Qwen answer and embedding models")
    if config.temperature != 0.0 or config.context_tokens != 4096 or config.embedding_dimensions != 4096:
        raise ValueError("Shared model/context configuration differs")
    glossary_path = root / "data/study_v1/glossary.jsonl"
    glossary = read_jsonl(glossary_path)
    if len(glossary) != 134:
        raise ValueError("The frozen LAHR glossary must contain 134 entries")
    # corpus_hash=None deliberately keeps dense retrieval on NumPy, not SQL.
    index = Index([Chunk(**c) for c in corpus["chunks"]], vectors, glossary, allow_ai_verified=True)
    counter = TokenCounter(config.answer_model, root / "data/tokenizers")
    jobs = jobs_for(cases, config.seed)
    manifest = {
        "version": PROTOCOL, "output_label": outdir.name,
        "methods": list(METHODS), "method_labels": METHOD_LABELS,
        "phase_order": list(METHODS), "workers_per_method": WORKERS,
        "question_count_per_method": 200, "expected_answers": 600,
        "question_splits": EXPECTED_SPLITS, "retrieval_eligible_splits": EXPECTED_ELIGIBLE,
        "retrieval_eligible_overall": 180,
        "parent_run_id": parent_lock["run_id"], "parent_lock_hash": digest(parent_lock),
        "parent_snapshot_hash": digest(parent_snapshot),
        "snapshot_sha256": sha256(snapshot_path), "question_hash": digest(cases),
        "evaluation_questions_sha256": sha256(evaluation_path),
        "gold_quote_format_overlay_sha256": sha256(overlay_path),
        "proof_format_repair_question_ids": sorted(changed_proof_ids),
        "case_hashes": {q["question_id"]: digest(q) for q in cases},
        "evaluation_case_hashes": {q["question_id"]: digest(q) for q in evaluation_cases},
        "controller_sha256": sha256(Path(__file__)), "metric_script_sha256": sha256(METRIC_SCRIPT),
        "config": asdict(config), "providers": parent_lock["providers"],
        "backend": "numpy-exact-cosine", "vector_hash": metadata["vector_hash"],
        "index_metadata_sha256": sha256(root / "data/index.json"),
        "glossary_sha256": sha256(glossary_path), "glossary_entries": 134,
        "tokenizer_fingerprint": counter.fingerprint,
        "m3_candidates": 50, "m3_batch_size": 5, "m3_rerank_workers_per_question": 2,
        "context_tokens": 4096, "history_tokens": 2048,
        "job_count_per_method": len(jobs), "job_seed": config.seed,
        "job_order": [j["job_id"] for j in jobs],
        "budget_batch": BATCH, "aggregate_task_cost_cap_usd": CAP_USD,
        "cache_policy": "Isolated SQLite; fresh method/question/attempt answer and rerank namespaces; resume only this run",
        "history_policy": "Fresh own method-specific actual history; sequential complete conversation chains; no gold or competitor output supplied",
        "timing_policy": "Runner elapsed generation duration plus recorded failed-attempt durations; metric evaluation occurs after timing stops",
        "grading": False, "all_answers_fresh": True,
        "source_code_and_parent_locks_unchanged": True,
        "evaluation_policy": "Primary quote-format-corrected metrics and strict raw-gold metrics from the same saved rankings; no extra API calls",
    }
    manifest["run_id"] = digest(manifest)[:20]
    outdir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError("Prepared controller/snapshot/evaluation/settings changed; retain that run and explicitly version it")
    else:
        save(manifest_path, manifest)
        save(outdir / "case_hashes.json", manifest["case_hashes"])
    store = CappedStore(outdir / "api/cache.sqlite")
    metrics_module = load_metric_module()
    return {"manifest": manifest, "cases": cases, "evaluations": evaluations,
            "index": index, "counter": counter, "store": store, "jobs": jobs,
            "metrics_module": metrics_module}


def validate_answer(row, case, evaluation_case, method, manifest):
    expected = {"run_id": manifest["run_id"], "method": method,
                "question_id": case["question_id"], "question": case["question"],
                "case_hash": digest(case), "evaluation_case_hash": digest(evaluation_case),
                "snapshot_sha256": manifest["snapshot_sha256"],
                "evaluation_questions_sha256": manifest["evaluation_questions_sha256"],
                "workers": WORKERS, "status": "ok", "split": case["split"]}
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("Answer checkpoint belongs to different inputs or another run")
    if row.get("answer_hash") != digest(row.get("answer")):
        raise ValueError("Answer checkpoint content hash changed")
    if row.get("retrieval_applicable") != eligible(evaluation_case):
        raise ValueError("Checkpoint retrieval eligibility differs")
    seconds = row.get("latency_including_failed_attempts_seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Checkpoint has an invalid response duration")
    return row


def parallel_jobs(jobs, worker, stop):
    """At most eight active jobs; stop scheduling after the first failure."""
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    iterator = iter(jobs)
    pending = set()
    def submit_next():
        if stop.is_set():
            return
        try:
            job = next(iterator)
        except StopIteration:
            return
        pending.add(pool.submit(worker, job))
    try:
        for _ in range(WORKERS):
            submit_next()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            for _ in done:
                submit_next()
    except BaseException:
        stop.set()
        for future in pending:
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def run(root, config, outdir, prepared):
    manifest = prepared["manifest"]
    cases, evaluations = prepared["cases"], prepared["evaluations"]
    case_map = {q["question_id"]: q for q in cases}
    index, counter, store = (prepared[k] for k in ("index", "counter", "store"))
    history = FileConversationStore(outdir / "history")
    metrics_module = prepared["metrics_module"]
    chunk_map = {c["chunk_id"]: c for c in read_json(root / "data/corpus.json")["chunks"]}
    records = {}
    for method in METHODS:
        for path in sorted((outdir / "answers" / method).glob("*.json")):
            row = read_json(path)
            qid = row.get("question_id")
            if qid not in case_map or path.stem != qid:
                raise ValueError("Unexpected answer file in the isolated run")
            records[(method, qid)] = validate_answer(row, case_map[qid], evaluations[qid], method, manifest)
    results_path = outdir / "results.jsonl"
    ordered = lambda: [records[key] for key in sorted(records, key=lambda k: (METHODS.index(k[0]), k[1]))]
    write_jsonl(results_path, ordered())
    progress_lock = Lock()
    stop = Event()
    current_method = None
    phase_times = {}
    started = time.perf_counter()
    started_at = now()

    def progress(status, *, question=None):
        counts = {m: sum(key[0] == m for key in records) for m in METHODS}
        value = {"updated_at": now(), "run_id": manifest["run_id"], "status": status,
                 "current_method": current_method, "completed": len(records), "expected": 600,
                 "method_completed": counts, "method_expected": {m: 200 for m in METHODS},
                 "split_completed": {m: dict(Counter(r["split"] for (m0, _), r in records.items() if m0 == m)) for m in METHODS},
                 "workers_per_method": WORKERS, "question": question,
                 "budget": budget_summary(store), "phase_wall_clock_seconds": phase_times,
                 "this_session_wall_clock_seconds": time.perf_counter() - started}
        save(outdir / "progress.json", value)
        return value

    def failure_rows(method, qid):
        folder = outdir / "failed_attempts" / method / qid
        return [read_json(p) for p in sorted(folder.glob("*.json"))]

    def record_failure(method, case, attempt, namespace, seconds, error):
        value = {"run_id": manifest["run_id"], "method": method,
                 "question_id": case["question_id"], "case_hash": digest(case),
                 "failed_at": now(), "attempt": attempt, "namespace": namespace,
                 "elapsed_seconds": seconds, "error_type": type(error).__name__,
                 "error": str(error)[:1200], "retry_kind": "value_error" if isinstance(error, ValueError) else "fatal"}
        save(outdir / "failed_attempts" / method / case["question_id"] / (attempt + ".json"), value)

    def work(method, job):
        for case in job["cases"]:
            if stop.is_set():
                return
            qid = case["question_id"]
            target = outdir / "answers" / method / (qid + ".json")
            if target.exists():
                validate_answer(read_json(target), case, evaluations[qid], method, manifest)
                continue
            checkpoint = history.read(manifest["run_id"], method, job["job_id"])
            recovered = next((r for r in checkpoint if r["turn_index"] == case["turn_index"]), None)
            recovered_from_history = recovered is not None
            if recovered is not None:
                if recovered["question"] != case["question"]:
                    raise ValueError("Recovered history question differs from the reviewed case")
                raw = recovered
            else:
                while True:
                    previous_failures = failure_rows(method, qid)
                    if sum(r["retry_kind"] == "value_error" for r in previous_failures) >= 2:
                        raise ValueError(f"Two malformed-answer attempts already retained for {method}/{qid}")
                    attempt = uuid4().hex
                    namespace = f"{manifest['run_id']}:{method}:{qid}:{attempt}"
                    client = AnswerClient(root, config, "revised200_answer", namespace + ":answer", store)
                    ranker = RankClient(root, config, "revised200_rerank", namespace + ":rerank", store)
                    runner = Runner(index, client, counter, config, manifest["run_id"], store=history, rerank_client=ranker)
                    attempt_start = time.perf_counter()
                    try:
                        # This is the only call to the generation/reranking
                        # pipeline. Gold cases are not supplied to Runner.
                        raw = runner.ask(job["job_id"], case["question"], method, turn_index=case["turn_index"])
                        break
                    except (BudgetExceeded, APIError) as error:
                        record_failure(method, case, attempt, namespace, time.perf_counter() - attempt_start, error)
                        stop.set()
                        raise
                    except ValueError as error:
                        record_failure(method, case, attempt, namespace, time.perf_counter() - attempt_start, error)
                        if sum(r["retry_kind"] == "value_error" for r in previous_failures) + 1 >= 2:
                            stop.set()
                            raise
                    except BaseException as error:
                        record_failure(method, case, attempt, namespace, time.perf_counter() - attempt_start, error)
                        stop.set()
                        raise
            # Runner's elapsed_seconds stopped before this offline evaluation.
            failures = failure_rows(method, qid)
            prior_seconds = math.fsum(float(r["elapsed_seconds"]) for r in failures)
            evaluation_case = evaluations[qid]
            applicable = eligible(evaluation_case)
            primary = metrics_module.calculate_metrics(raw, evaluation_case, chunk_map) if applicable else {name: None for name in ("recall@5", "recall@10", "ndcg@5", "ndcg@10", "evidence_qualified_mrr@10")}
            strict = metrics_module.calculate_metrics(raw, case, chunk_map) if eligible(case) else {name: None for name in primary}
            row = {**raw, "question_id": qid, "method": method, "split": case["split"],
                   "conversation_id": case.get("conversation_id"), "group_id": case.get("group_id") or qid,
                   "category": case["category"], "grounding": case["grounding"],
                   "case_hash": digest(case), "evaluation_case_hash": digest(evaluation_case),
                   "snapshot_sha256": manifest["snapshot_sha256"],
                   "evaluation_questions_sha256": manifest["evaluation_questions_sha256"],
                   "run_id": manifest["run_id"], "workers": WORKERS, "status": "ok",
                   "completed_at": now(), "generation_source": "fresh_revised200_8w",
                   "retrieval_applicable": applicable, "metrics": primary, "metrics_raw_gold": strict,
                   "evaluation_proof_format_repaired": qid in manifest["proof_format_repair_question_ids"],
                   "answer_hash": digest(raw["answer"]), "failed_attempts": len(failures),
                   "failed_attempt_seconds": prior_seconds,
                   "latency_including_failed_attempts_seconds": float(raw["elapsed_seconds"]) + prior_seconds,
                   "recovered_from_own_history_checkpoint": recovered_from_history}
            validate_answer(row, case, evaluation_case, method, manifest)
            save(target, row)
            with progress_lock:
                records[(method, qid)] = row
                with results_path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                if len(records) % 10 == 0 or sum(k[0] == method for k in records) == 200:
                    value = progress("running", question=qid)
                    print(json.dumps({"event": "progress", "completed": value["completed"],
                          "expected": 600, "method_completed": value["method_completed"],
                          "current_method": method, "question": qid,
                          "paid_and_reserved_usd": round(value["budget"]["paid_and_reserved_usd"], 6)}), flush=True)

    if len(records) == 600:
        value = progress("complete")
        validate_parent(root, config)
        print(json.dumps({"event": "already_complete", "completed": 600, "run_id": manifest["run_id"]}), flush=True)
        return value
    balance = credits()
    if not (outdir / "credit_before.json").exists():
        save(outdir / "credit_before.json", balance)
    save(outdir / "credit_checks" / (uuid4().hex + ".json"), balance)
    if balance["remaining_credits_usd"] < CAP_USD:
        raise BudgetExceeded("Available OpenRouter credit is below the isolated US$3 cap")
    if budget_summary(store)["remaining_cap_usd"] <= 0:
        raise BudgetExceeded("The isolated aggregate batch cap is exhausted")
    save(outdir / "execution.json", {"started_at": started_at, "run_id": manifest["run_id"],
         "status": "running", "workers_per_method": WORKERS, "phase_order": list(METHODS)})
    with progress_lock:
        initial = progress("running")
    print(json.dumps({"event": "run_started", "run_id": manifest["run_id"],
          "completed": initial["completed"], "expected": 600, "cap_usd": CAP_USD}), flush=True)
    error = None
    try:
        for method in METHODS:
            current_method = method
            if sum(k[0] == method for k in records) == 200:
                continue
            phase_started = time.perf_counter()
            print(json.dumps({"event": "phase_started", "method": method,
                             "label": METHOD_LABELS[method], "workers": WORKERS}), flush=True)
            parallel_jobs(prepared["jobs"], lambda job: work(method, job), stop)
            phase_times[method] = time.perf_counter() - phase_started
            if sum(k[0] == method for k in records) != 200:
                raise RuntimeError("Method phase ended without its 200 complete answers")
            validate_parent(root, config)
            with progress_lock:
                progress("running")
            print(json.dumps({"event": "phase_complete", "method": method,
                             "completed": 200, "wall_clock_seconds": phase_times[method]}), flush=True)
    except BaseException as exc:
        stop.set()
        error = {"type": type(exc).__name__, "message": str(exc)[:1200]}
        raise
    finally:
        with progress_lock:
            write_jsonl(results_path, ordered())
            final = progress("complete" if len(records) == 600 else "interrupted")
        validate_parent(root, config)
        save(outdir / "execution.json", {"started_at": started_at, "finished_at": now(),
             "run_id": manifest["run_id"], "workers_per_method": WORKERS,
             "phase_order": list(METHODS), "status": final["status"],
             "completed": len(records), "expected": 600,
             "this_session_wall_clock_seconds": time.perf_counter() - started,
             "phase_wall_clock_seconds": phase_times, "error": error,
             "source_integrity_revalidated": True, "budget": final["budget"]})
    return final


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--outdir", type=Path, default=OUT)
    args = parser.parse_args()
    outdir = args.outdir.resolve()
    if not outdir.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Isolated output must remain under this workspace's outputs directory")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(outdir) + ".controller.lock", timeout=0):
        root, config = setup(ROOT)
        prepared = prepare(root, config, outdir)
        print(json.dumps({"event": "prepared", "run_id": prepared["manifest"]["run_id"],
              "questions": 200, "methods": list(METHODS), "expected_answers": 600,
              "workers_per_method": WORKERS, "cap_usd": CAP_USD,
              "retrieval_eligible": 180, "jobs_per_method": 150,
              "mode": "offline_prepare" if args.prepare_only else "run"}), flush=True)
        if args.prepare_only:
            validate_parent(root, config)
            return
        run(root, config, outdir, prepared)


if __name__ == "__main__":
    main()
