"""Recompute all three PA0124 held-out contrasts from saved per-question metrics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from recompute_saved158 import METRICS, OUT, RESAMPLES, SEED, load_csv


PAIRS = (
    ("M3", "B0", "LRR minus DR"),
    ("B0", "M1", "DR minus LAHR"),
    ("M3", "M1", "LRR minus LAHR"),
)


def load_heldout(metrics_path, clusters_path):
    groups = defaultdict(list)
    group_by_question = {}
    for row in load_csv(clusters_path):
        qid, group = row["question_id"], row["group_id"]
        if qid in group_by_question:
            raise ValueError(f"Duplicate cluster membership for {qid}")
        group_by_question[qid] = group
        groups[group].append(qid)
    if len(group_by_question) != 96 or len(groups) != 62:
        raise ValueError("Expected 96 eligible held-out questions in 62 clusters")

    methods = {"B0": {}, "M1": {}, "M3": {}}
    for row in load_csv(metrics_path):
        if row["split"] != "test":
            continue
        qid = row["question_id"]
        method = methods[row["method"]]
        if qid in method or row["group_id"] != group_by_question.get(qid):
            raise ValueError(f"Duplicate or mismatched held-out metric row for {qid}")
        method[qid] = row
    if any(rows.keys() != group_by_question.keys() for rows in methods.values()):
        raise ValueError("Every method needs one metric row for each held-out question")
    return methods, [sorted(groups[key]) for key in sorted(groups)]


def interval(first, second, groups, column, draws, sampled_sizes):
    sums = np.array([
        sum(float(first[qid][column]) - float(second[qid][column]) for qid in group)
        for group in groups
    ])
    replicates = sums[draws].sum(axis=1) / sampled_sizes
    low, high = np.quantile(replicates, [0.025, 0.975], method="linear")
    return {
        "mean_difference": float(sums.sum() / sum(map(len, groups))),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "ci_includes_zero": bool(low <= 0 <= high),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=OUT / "per_question_metrics.csv")
    parser.add_argument("--clusters", type=Path, default=OUT / "heldout_cluster_membership.csv")
    args = parser.parse_args()
    methods, groups = load_heldout(args.metrics, args.clusters)
    sizes = np.array([len(group) for group in groups])
    draws = np.random.default_rng(SEED).integers(0, len(groups), (RESAMPLES, len(groups)))
    sampled_sizes = sizes[draws].sum(axis=1)
    results = []
    for first, second, comparison in PAIRS:
        for metric in METRICS:
            current = interval(methods[first], methods[second], groups, metric, draws, sampled_sizes)
            before = interval(methods[first], methods[second], groups, "old_" + metric, draws, sampled_sizes)
            results.append({
                "comparison": comparison,
                "metric": metric,
                **current,
                "before_quotation_correction": before,
                "zero_inclusion_changed_from_legacy": current["ci_includes_zero"] != before["ci_includes_zero"],
            })
    print(json.dumps({
        "questions": int(sizes.sum()),
        "groups": len(groups),
        "replicates": RESAMPLES,
        "seed": SEED,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
