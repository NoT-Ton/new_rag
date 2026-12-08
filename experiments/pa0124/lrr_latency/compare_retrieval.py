import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def usage_summary(records):
    usage = [record["usage"] for record in records]
    events = [event for totals in usage for event in totals["events"]]
    return {
        "source_paid_usd": round(sum(totals["paid_cost_usd"] for totals in usage), 8),
        "logical_cost_usd": round(sum(totals["logical_cost_usd"] for totals in usage), 8),
        "api_calls": sum(totals["api_calls"] for totals in usage),
        "cache_hits": sum(totals["cache_hits"] for totals in usage),
        "logical_input_tokens": sum(event["input_tokens"] or 0 for event in events),
        "logical_output_tokens": sum(event["output_tokens"] or 0 for event in events),
        "citation_validation_error_answers": sum(bool(record["citation_validation_errors"]) for record in records),
        "insufficient_evidence_flag_answers": sum(record["answer"]["insufficient_evidence"] for record in records),
        "clarification_flag_answers": sum(record["answer"]["needs_clarification"] for record in records),
    }


controller = module("lrr8_controller", HERE / "run_latency.py")
analysis = module("verified_retrieval", HERE.parent / "retrieval" / "recompute_retrieval.py")
from raglab.core import Chunk, GoldFacet
from raglab.evaluation import retrieval_metrics

parser = argparse.ArgumentParser(description="Compare retrieval from saved LRR4 and LRR8 rankings.")
parser.add_argument("--run-dir", type=Path, default=controller.OUT)
parser.add_argument("--output-dir", type=Path, help="Defaults to the run directory")
args = parser.parse_args()
output_dir = args.output_dir or args.run_dir
root, config = controller.setup(controller.ROOT)
_, snapshot = controller.validate_parent(root, config)
cases = {q["question_id"]: q for q in snapshot["questions"] if q["split"] == "test"}
old = controller.historical_rows()
new = {p.stem: controller.read_json(p) for p in (args.run_dir / "answers").glob("*.json")}
assert set(new) == set(old) == set(cases) and len(new) == 120
corpus = controller.read_json(root / "data/corpus.json")
chunks = {c["chunk_id"]: c for c in corpus["chunks"]}
by_id = {key: Chunk(**value) for key, value in chunks.items()}
eligible = {qid: q for qid, q in cases.items() if analysis.eligible(q)}
assert len(eligible) == 96
metrics = ("recall@10", "ndcg@10", "evidence_qualified_mrr@10")
context_metrics = ("context_evidence_recall", "context_facet_coverage", "context_complete_evidence")
rows = []
for qid, case in sorted(eligible.items()):
    row = {"question_id": qid, "group_id": case["group_id"]}
    gold = SimpleNamespace(answerable=True, facets=[GoldFacet.model_validate(f) for f in case["facets"]])
    for label, record in [("old", old[qid]), ("new", new[qid])]:
        retrieval = analysis.calculate_metrics(record, case, chunks)
        context = retrieval_metrics(record["ranking"], by_id, [by_id[cid] for cid in record["context_ids"]], gold)
        row.update({label + "_" + k: retrieval[k] for k in metrics})
        row.update({label + "_" + k: context[k] for k in context_metrics})
    rows.append(row)

comparison = []
for metric in metrics + context_metrics:
    before = np.asarray([r["old_" + metric] for r in rows])
    after = np.asarray([r["new_" + metric] for r in rows])
    comparison.append({
        "metric": metric, "questions": len(rows),
        "historical_LRR4": float(before.mean()), "new_LRR8": float(after.mean()),
        "difference": float((after - before).mean()),
        "improved_questions": int(sum(after - before > 1e-12)),
        "tied_questions": int(sum(np.abs(after - before) <= 1e-12)),
        "worse_questions": int(sum(after - before < -1e-12)),
    })
expected = {"recall@10": 0.7098710317460317, "ndcg@10": 0.5965426422819134,
            "evidence_qualified_mrr@10": 0.5997395833333333}
assert all(abs(r["historical_LRR4"] - expected[r["metric"]]) < 1e-12 for r in comparison[:3])
report = {
    "retrieval_eligible_questions": 96, "all_answers_per_run": 120,
    "metrics": comparison,
    "context_complete_counts": {
        "historical_LRR4": int(sum(row["old_context_complete_evidence"] for row in rows)),
        "new_LRR8": int(sum(row["new_context_complete_evidence"] for row in rows)),
        "eligible_questions": len(rows),
    },
    "cost_and_usage_120_answers": {
        "historical_LRR4": usage_summary(old.values()),
        "new_LRR8": usage_summary(new.values()),
    },
    "answer_text_identical": sum(old[qid]["answer"]["answer"] == new[qid]["answer"]["answer"] for qid in cases),
    "selected_context_ids_identical": sum(old[qid]["context_ids"] == new[qid]["context_ids"] for qid in cases),
    "top10_ranking_ids_identical": sum(
        [r["chunk_id"] for r in old[qid]["ranking"][:10]] ==
        [r["chunk_id"] for r in new[qid]["ranking"][:10]] for qid in cases),
    "new_answer_grading": False,
    "interpretation": "Offline retrieval and selected-context support comparison against unchanged reference quotations. Full answer correctness/completeness was not regraded. Date, backend, cache and competing grading-load differences accompany the worker change.",
}
output_dir.mkdir(parents=True, exist_ok=True)
controller.csv_file(output_dir / "non_latency_retrieval_comparison.csv", comparison)
controller.csv_file(output_dir / "non_latency_per_question.csv", rows)
controller.save(output_dir / "non_latency_comparison.json", report)
print(json.dumps(report, ensure_ascii=False, indent=2))
