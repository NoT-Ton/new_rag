"""Audit saved metrics and reproduce paired held-out cluster intervals offline.

Run from the repository root with the bundled Python. Writes only beside this
script. The study answers, rankings, references, and prior analysis are read-only.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '.tmp/pa0124_revision_20261115/analysis'
PRIOR = ROOT / "outputs/review_pa0124_20261105/analysis"
METRICS = ("recall@10", "ndcg@10", "evidence_qualified_mrr@10")
PAIRS = (("LRR", "DR"), ("LAHR", "DR"), ("LAHR", "LRR"))
SEED = 20261004
RESAMPLES = 10000


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prior = load_json(PRIOR / "retrieval_analysis.json")
    input_hash_checks = {
        name: digest(ROOT / name) == expected
        for name, expected in prior["source_files_sha256"].items()
    }
    assert all(input_hash_checks.values())

    with (PRIOR / "per_question_metrics.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    heldout = {
        method: {
            row["question_id"]: row
            for row in records
            if row["method"] == method and row["split"] == "test"
            and row["retrieval_eligible"] == "True"
        }
        for method in ("DR", "LAHR", "LRR")
    }
    assert len(heldout["DR"]) == 96
    assert set(heldout["DR"]) == set(heldout["LAHR"]) == set(heldout["LRR"])

    # Validate CSV metrics against the unchanged saved rankings and references.
    spec = importlib.util.spec_from_file_location("prior_retrieval_analysis", Path(__file__).resolve().parent / 'recompute_retrieval.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    questions = {row["question_id"]: row for row in load_json(module.QUESTIONS)}
    chunks = {row["chunk_id"]: row for row in load_json(module.CORPUS)["chunks"]}
    csv_index = {(row["question_id"], row["raw_method"]): row for row in records}
    recomputed_rows = 0
    for part in module.PARTS:
        for line in part.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            answer = json.loads(line)
            saved = csv_index.get((answer["question_id"], answer["method"]))
            if not saved or saved["retrieval_eligible"] != "True":
                continue
            question = questions[answer["question_id"]]
            assert module.eligible(question)
            assert saved["group_id"] == (question.get("group_id") or question["question_id"])
            recalculated = module.calculate_metrics(answer, question, chunks)
            for metric in METRICS:
                assert abs(recalculated[metric] - float(saved[metric])) < 1e-12
            recomputed_rows += 1
    assert recomputed_rows == sum(row["retrieval_eligible"] == "True" for row in records)

    groups = defaultdict(list)
    for question_id in sorted(heldout["DR"]):
        group_id = heldout["DR"][question_id]["group_id"]
        assert all(heldout[method][question_id]["group_id"] == group_id for method in heldout)
        groups[group_id].append(question_id)
    group_ids = sorted(groups)
    assert len(group_ids) == 62
    draws = np.random.default_rng(SEED).integers(0, len(group_ids), (RESAMPLES, len(group_ids)))
    sizes = np.array([len(groups[group_id]) for group_id in group_ids], dtype=float)
    results = []
    for first, second in PAIRS:
        for metric in METRICS:
            deltas = {
                question_id: float(heldout[first][question_id][metric]) - float(heldout[second][question_id][metric])
                for question_id in sorted(heldout[first])
            }
            sums = np.array([sum(deltas[qid] for qid in groups[group_id]) for group_id in group_ids], dtype=float)
            means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            low, high = np.quantile(means, [0.025, 0.975], method="linear")
            results.append({
                "split": "test", "first_method": first, "second_method": second,
                "difference_direction": first + "_minus_" + second,
                "metric": metric, "questions": 96, "clusters": 62,
                "resamples": RESAMPLES, "seed": SEED,
                "first_mean": float(np.mean([float(row[metric]) for row in heldout[first].values()])),
                "second_mean": float(np.mean([float(row[metric]) for row in heldout[second].values()])),
                "mean_difference": float(sums.sum() / sizes.sum()),
                "ci95_low": float(low), "ci95_high": float(high),
                "ci_includes_zero": bool(low <= 0 <= high),
                "first_wins": sum(delta > 1e-12 for delta in deltas.values()),
                "ties": sum(abs(delta) <= 1e-12 for delta in deltas.values()),
                "second_wins": sum(delta < -1e-12 for delta in deltas.values()),
            })

    prior_intervals = {row["metric"]: row for row in prior["paired_cluster_intervals"]}
    for row in results[:3]:
        for key in ("mean_difference", "ci95_low", "ci95_high"):
            assert abs(row[key] - prior_intervals[row["metric"]][key]) < 1e-14

    payload = {
        "protocol": {
            "question_count": 96, "cluster_count": 62,
            "sampling": "Sample the 62 existing conversation/shared-evidence group_id clusters with replacement. Retain all eligible questions in each drawn cluster.",
            "statistic": "Question-weighted mean paired difference using unrounded per-question metrics.",
            "cluster_order": "Lexicographically sorted group_id values.",
            "resamples": RESAMPLES, "seed": SEED,
            "interval": "Two-sided marginal 95% percentile interval with NumPy linear quantiles.",
            "multiple_comparisons": "Marginal descriptive intervals without adjustment for multiple comparisons.",
            "numpy_version": np.__version__, "new_answers_generated": False,
            "new_api_calls": False,
        },
        "verification": {
            "raw_study_hashes_match_prior_analysis": input_hash_checks,
            "csv_metrics_recomputed_from_rankings_and_reference_quotes": recomputed_rows,
            "prior_dr_lrr_intervals_reproduced_to_absolute_tolerance": 1e-14,
            "metric_csv_sha256": digest(PRIOR / "per_question_metrics.csv"),
        },
        "paired_cluster_intervals": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "all_pair_heldout_intervals.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (OUT / "all_pair_heldout_intervals.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
