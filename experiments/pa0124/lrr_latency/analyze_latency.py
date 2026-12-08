import argparse
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lrr8_controller", HERE / "run_latency.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
parser = argparse.ArgumentParser(description="Analyze a completed LRR8 timing run.")
parser.add_argument("--run-dir", type=Path, default=controller.OUT)
parser.add_argument("--output-dir", type=Path, help="Defaults to the run directory")
args = parser.parse_args()
output_dir = args.output_dir or args.run_dir
root, config = controller.setup(controller.ROOT)
lock, snapshot = controller.validate_parent(root, config)
heldout = {q["question_id"]: q for q in snapshot["questions"] if q["split"] == "test"}
manifest = controller.read_json(args.run_dir / "manifest.json")
execution = controller.read_json(args.run_dir / "execution.json")
records = [controller.read_json(path) for path in sorted((args.run_dir / "answers").glob("*.json"))]
assert execution["status"] == "complete"
assert len(records) == len(heldout) == 120
assert {r["question_id"] for r in records} == set(heldout)
assert all(r["workers"] == 8 and r["run_id"] == manifest["run_id"] for r in records)
assert all(r["case_hash"] == controller.digest(heldout[r["question_id"]]) for r in records)
assert all("grade" not in r and "ai_grade" not in r for r in records)
old = controller.historical_rows()
old_times = np.asarray([old[r["question_id"]]["elapsed_seconds"] for r in records])
new_times = np.asarray([r["latency_including_failed_attempts_seconds"] for r in records])
assert np.isfinite(new_times).all() and (new_times > 0).all()
comparison = []
for metric, old_value, new_value in [
    ("p50_seconds", np.quantile(old_times, .5), np.quantile(new_times, .5)),
    ("p95_seconds", np.quantile(old_times, .95), np.quantile(new_times, .95)),
    ("mean_seconds", old_times.mean(), new_times.mean()),
]:
    comparison.append({
        "metric": metric, "historical_LRR4": float(old_value), "new_LRR8": float(new_value),
        "difference_seconds": float(new_value - old_value),
        "change_percent": float((new_value / old_value - 1) * 100),
    })
events = [event for row in records for event in row["usage"]["events"]]
chat_events = [e for e in events if e["model"] == config.answer_model]
store = controller.CappedStore(args.run_dir / "api/cache.sqlite")
ledger = store.ledger("lrr8-latency-20261115")
assert all(row["status"] != "reserved" for row in ledger), "Pending API reservation"
report = {
    "questions_per_run": 120, "new_workers": 8, "historical_workers": 4,
    "new_4_worker_run": False,
    "comparison": comparison,
    "new_wall_clock_seconds": execution["wall_clock_seconds"],
    "new_confirmed_paid_usd": sum(r["cost"] for r in ledger if r["status"] == "ok"),
    "new_paid_and_retained_usd": sum(r["cost"] for r in ledger),
    "new_api_status_counts": dict(Counter(r["status"] for r in ledger)),
    "new_application_cache_hits": sum(r["usage"]["cache_hits"] for r in records),
    "historical_application_cache_hits": sum(old[r["question_id"]]["usage"]["cache_hits"] for r in records),
    "new_failed_question_attempts": sum(r["failed_attempts"] for r in records),
    "new_api_calls": len(ledger),
    "new_chat_provider_counts": dict(Counter(e["provider"] for e in chat_events)),
    "new_chat_served_model_counts": dict(Counter(e["served_model"] for e in chat_events)),
    "new_embedding_provider_counts": dict(Counter(e["provider"] for e in events if e["model"] == config.embedding_model)),
    "new_faster_questions": int(sum(new_times < old_times)),
    "new_slower_questions": int(sum(new_times > old_times)),
    "source_integrity_revalidated": True,
    "run_id": manifest["run_id"],
    "conditions": manifest["comparison_conditions"],
}
assert report["new_paid_and_retained_usd"] <= controller.CAP_USD
output_dir.mkdir(parents=True, exist_ok=True)
controller.csv_file(output_dir / "latency_comparison.csv", comparison)
controller.save(output_dir / "comparison.json", report)
print(json.dumps(report, ensure_ascii=False, indent=2))
