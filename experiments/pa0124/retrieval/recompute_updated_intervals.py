"""Recompute updated manuscript intervals from saved rankings without API calls."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '.tmp/pa0124_lrr8_green_20261115/analysis'
PRIOR = ROOT / "outputs/review_pa0124_20261105/analysis"
FRESH = ROOT / "outputs/lrr_latency_8w_20261115"
METRICS = ("recall@10", "ndcg@10", "evidence_qualified_mrr@10")
PAIRS = (("LRR8", "DR"), ("LAHR", "DR"), ("LAHR", "LRR8"))
SEED = 20261004
RESAMPLES = 10000


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    prior_records = load_csv(PRIOR / "per_question_metrics.csv")
    fresh_records = load_csv(FRESH / "non_latency_per_question.csv")
    fresh_by_id = {row["question_id"]: row for row in fresh_records}
    assert len(fresh_records) == len(fresh_by_id) == 96
    heldout = {
        method: {
            row["question_id"]: row
            for row in prior_records
            if row["method"] == method and row["split"] == "test"
            and row["retrieval_eligible"] == "True"
        }
        for method in ("DR", "LAHR", "LRR")
    }
    question_ids = sorted(heldout["DR"])
    assert len(question_ids) == 96
    assert all(set(method_rows) == set(question_ids) for method_rows in heldout.values())
    assert set(fresh_by_id) == set(question_ids)
    heldout["LRR8"] = {
        qid: {
            "question_id": qid,
            "group_id": fresh_by_id[qid]["group_id"],
            **{metric: fresh_by_id[qid]["new_" + metric] for metric in METRICS},
        }
        for qid in question_ids
    }

    # Independently validate the new CSV against the actual generated rankings.
    specification = importlib.util.spec_from_file_location("prior_metric_calculation", Path(__file__).resolve().parent / 'recompute_retrieval.py')
    metric_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(metric_module)
    questions = {q["question_id"]: q for q in load_json(metric_module.QUESTIONS)}
    chunks = {chunk["chunk_id"]: chunk for chunk in load_json(metric_module.CORPUS)["chunks"]}
    source_hash_checks = {
        name: sha256(ROOT / name) == expected
        for name, expected in load_json(PRIOR / "retrieval_analysis.json")["source_files_sha256"].items()
    }
    assert all(source_hash_checks.values())
    new_answer_hashes = {}
    for qid in question_ids:
        question = questions[qid]
        assert metric_module.eligible(question)
        path = FRESH / "answers" / (qid + ".json")
        answer = load_json(path)
        assert answer["question_id"] == qid and answer["workers"] == 8
        measured = metric_module.calculate_metrics(answer, question, chunks)
        for metric in METRICS:
            assert abs(measured[metric] - float(heldout["LRR8"][qid][metric])) < 1e-12
            assert abs(float(fresh_by_id[qid]["old_" + metric]) - float(heldout["LRR"][qid][metric])) < 1e-12
        new_answer_hashes[qid] = sha256(path)

    groups = defaultdict(list)
    for qid in question_ids:
        group_id = heldout["DR"][qid]["group_id"]
        assert all(rows[qid]["group_id"] == group_id for rows in heldout.values())
        groups[group_id].append(qid)
    group_ids = sorted(groups)
    assert len(group_ids) == 62
    group_sizes = np.array([len(groups[group]) for group in group_ids], dtype=float)
    draws = np.random.default_rng(SEED).integers(0, len(group_ids), (RESAMPLES, len(group_ids)))
    results = []
    for first, second in PAIRS:
        for metric in METRICS:
            deltas = {
                qid: float(heldout[first][qid][metric]) - float(heldout[second][qid][metric])
                for qid in question_ids
            }
            sums = np.array([sum(deltas[qid] for qid in groups[group]) for group in group_ids], dtype=float)
            bootstrap_means = sums[draws].sum(axis=1) / group_sizes[draws].sum(axis=1)
            low, high = np.quantile(bootstrap_means, [0.025, 0.975], method="linear")
            results.append({
                "split": "test", "first_method": first, "second_method": second,
                "difference_direction": first + "_minus_" + second, "metric": metric,
                "questions": 96, "clusters": 62, "resamples": RESAMPLES, "seed": SEED,
                "first_mean": float(np.mean([float(heldout[first][qid][metric]) for qid in question_ids])),
                "second_mean": float(np.mean([float(heldout[second][qid][metric]) for qid in question_ids])),
                "mean_difference": float(sums.sum() / group_sizes.sum()),
                "ci95_low": float(low), "ci95_high": float(high),
                "ci_includes_zero": bool(low <= 0 <= high),
                "first_wins": sum(delta > 1e-12 for delta in deltas.values()),
                "ties": sum(abs(delta) <= 1e-12 for delta in deltas.values()),
                "second_wins": sum(delta < -1e-12 for delta in deltas.values()),
            })

    old_all_pair = ROOT / ".tmp/pa0124_revision_20261115/analysis/all_pair_heldout_intervals.csv"
    prior_lahr_dr = {row["metric"]: row for row in load_csv(old_all_pair) if row["difference_direction"] == "LAHR_minus_DR"}
    for row in results[3:6]:
        for field in ("mean_difference", "ci95_low", "ci95_high"):
            assert abs(row[field] - float(prior_lahr_dr[row["metric"]][field])) < 1e-14

    means = {
        method: {metric: float(np.mean([float(rows[qid][metric]) for qid in question_ids])) for metric in METRICS}
        for method, rows in heldout.items()
    }
    payload = {
        "protocol": {
            "questions": 96, "clusters": 62, "resamples": RESAMPLES, "seed": SEED,
            "sampling": "Existing conversation/shared-evidence group_id clusters sampled with replacement, retaining all eligible questions in each sampled cluster.",
            "statistic": "Question-weighted mean paired difference using unrounded per-question metrics.",
            "cluster_order": "Lexicographically sorted group_id values.",
            "interval": "Marginal two-sided 95% percentile intervals using NumPy linear quantiles.",
            "multiple_comparisons": "No adjustment for multiple comparisons. These are descriptive marginal intervals, not equivalence tests.",
            "new_answers_generated": False, "new_API_calls": False, "numpy_version": np.__version__,
        },
        "method_sources": {
            "DR": "Historical DR held-out rankings and answers from the original evaluation.",
            "LAHR": "Historical LAHR held-out rankings and answers from the original evaluation.",
            "LRR": "Historical LRR4 retained only as a numerical provenance comparator, excluded from the updated three-method pair table.",
            "LRR8": "New LRR8 saved held-out rankings, generated in the November 15 latency experiment. These answers have no AI quality grades.",
        },
        "comparison_conditions": load_json(FRESH / "manifest.json")["comparison_conditions"],
        "heldout_means": means,
        "paired_cluster_intervals": results,
        "verification": {
            "unchanged_historical_study_inputs": source_hash_checks,
            "new_metrics_verified_directly_from_saved_rankings_and_reference_quotes": 96,
            "new_per_question_csv_sha256": sha256(FRESH / "non_latency_per_question.csv"),
            "historical_per_question_csv_sha256": sha256(PRIOR / "per_question_metrics.csv"),
            "new_answer_checkpoint_sha256": new_answer_hashes,
            "unchanged_lahr_dr_intervals_reproduced_to_absolute_tolerance": 1e-14,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "updated_all_pair_heldout_intervals.json").write_text(json.dumps(payload, indent=2), encoding="utf8")
    for name, rows in [
        ("updated_all_pair_heldout_intervals.csv", results),
        ("updated_dr_lrr8_heldout_intervals.csv", results[:3]),
    ]:
        with (OUT / name).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"means": means, "paired_cluster_intervals": results}, indent=2))


if __name__ == "__main__":
    main()
