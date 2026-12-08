"""Reproduce manuscript retrieval results from saved rankings without API calls.

Run with the bundled Python from the repository root or any working directory.
Only files beside this script are written. Experiment inputs remain unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/review_pa0124_20261105/analysis'
STUDY = ROOT / "research_artifacts/experiments/study_v2"
QUESTIONS = STUDY / "effective_questions.json"
CORPUS = ROOT / "data/corpus.json"
PARTS = sorted((STUDY / "final_projection/results.jsonl.parts").glob("part-*.jsonl"))
SEED = 20261004
RESAMPLES = 10000
MAIN = {"B0": "DR", "M1": "LAHR", "M3": "LRR"}
CONTROLS = {"M1_no_adaptive": "LAHR without adaptive weighting", "M1_no_terms": "LAHR without term coverage"}
METRICS = ("recall@10", "ndcg@10", "evidence_qualified_mrr@10")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def eligible(question):
    return (
        question.get("grounding") in {"corpus", "mixed"}
        and bool(question.get("facets"))
        and not question.get("reference_audit", {}).get("needs_review")
    )


def exclusion_reason(question):
    if question.get("grounding") not in {"corpus", "mixed"}:
        return "grounding_" + str(question.get("grounding"))
    if not question.get("facets"):
        return "no_reference_facets"
    if question.get("reference_audit", {}).get("needs_review"):
        return "unresolved_reference_audit"
    return ""


def calculate_metrics(row, question, chunks):
    """Match raglab/evaluation.py quote-qualified, unique-source-unit metrics."""
    evidence = defaultdict(list)
    for facet in question["facets"]:
        for item in facet["evidence"]:
            evidence[item["unit_id"]].extend(item["quotes"])
    if not evidence:
        raise AssertionError("Eligible question has no source-unit evidence")
    top10 = [chunks[item["chunk_id"]] for item in row["ranking"][:10]]

    def supported_units(prefix):
        texts = defaultdict(list)
        for chunk in prefix:
            texts[chunk["unit_id"]].append(chunk["text"])
        return {
            unit for unit, quotes in evidence.items()
            if all(any(quote in text for text in texts[unit]) for quote in quotes)
        }

    result = {}
    for cutoff in (5, 10):
        top = top10[:cutoff]
        supported = supported_units(top)
        result[f"recall@{cutoff}"] = len(supported) / len(evidence)
        seen = set()
        dcg = 0.0
        for rank, chunk in enumerate(top, 1):
            unit = chunk["unit_id"]
            if unit in supported and unit not in seen:
                dcg += 1 / math.log2(rank + 1)
            seen.add(unit)
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(cutoff, len(evidence)) + 1))
        result[f"ndcg@{cutoff}"] = dcg / ideal if ideal else 0.0
    result["evidence_qualified_mrr@10"] = next(
        (1 / rank for rank in range(1, len(top10) + 1) if supported_units(top10[:rank])), 0.0
    )
    return result


def write_csv(name, rows, fields=None):
    fields = fields or list(rows[0])
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if len(PARTS) != 5:
        raise AssertionError("Expected all five final-projection shards")
    inputs = [QUESTIONS, CORPUS, *PARTS]
    hashes_before = {relative(path): sha256(path) for path in inputs}
    question_list = load_json(QUESTIONS)
    questions = {question["question_id"]: question for question in question_list}
    assert len(question_list) == len(questions) == 200
    assert Counter(q["split"] for q in question_list) == {"dev": 30, "test": 120, "new50": 50}
    corpus = load_json(CORPUS)
    chunks = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    raw = [json.loads(line) for path in PARTS for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw) == len({(row["question_id"], row["method"]) for row in raw}) == 1042
    selected = [row for row in raw if row["method"] in MAIN or (row["method"] in CONTROLS and row["split"] == "dev")]
    assert len(selected) == 660
    assert all(row["status"] == "ok" for row in selected)
    records = []
    mismatches = []
    for row in sorted(selected, key=lambda row: (row["question_id"], row["method"])):
        question = questions[row["question_id"]]
        assert row["split"] == question["split"]
        group_id = question.get("group_id") or question["question_id"]
        assert (row.get("group_id") or row["question_id"]) == group_id
        item = {
            "question_id": question["question_id"],
            "group_id": group_id,
            "conversation_id": question.get("conversation_id") or "",
            "split": question["split"],
            "category": question["category"],
            "raw_method": row["method"],
            "method": {**MAIN, **CONTROLS}[row["method"]],
            "retrieval_eligible": bool(eligible(question)),
            "exclusion_reason": exclusion_reason(question),
        }
        if eligible(question):
            calculated = calculate_metrics(row, question, chunks)
            for metric in ("recall@5", "recall@10", "ndcg@5", "ndcg@10"):
                previous = row["metrics"].get(metric)
                if previous is None or abs(calculated[metric] - previous) > 1e-10:
                    mismatches.append({"question_id": row["question_id"], "method": row["method"], "metric": metric})
            item.update(calculated)
        else:
            item.update({key: None for key in ("recall@5", "ndcg@5", *METRICS)})
        records.append(item)
    assert not mismatches, mismatches

    summary = []
    for split in ("dev", "test", "new50", "overall"):
        for raw_method, method in MAIN.items():
            all_rows = [r for r in records if r["raw_method"] == raw_method and (split == "overall" or r["split"] == split)]
            values = [r for r in all_rows if r["retrieval_eligible"]]
            expected_n = {"dev": 25, "test": 96, "new50": 37, "overall": 158}[split]
            assert len(values) == expected_n
            summary.append({
                "split": split, "method": method, "raw_method": raw_method,
                "total_questions": len(all_rows), "eligible_questions": len(values),
                "clusters": len({r["group_id"] for r in values}),
                **{metric: float(np.mean([r[metric] for r in values])) for metric in METRICS},
            })
    expected_table = {
        ("test", "DR"): ("0.7113", "0.5829", "0.6031"),
        ("test", "LAHR"): ("0.6398", "0.4669", "0.4915"),
        ("test", "LRR"): ("0.7099", "0.5965", "0.5997"),
        ("new50", "DR"): ("0.7000", "0.5788", "0.5804"),
        ("new50", "LAHR"): ("0.5311", "0.4226", "0.4458"),
        ("new50", "LRR"): ("0.7338", "0.5848", "0.5550"),
    }
    for item in summary:
        key = (item["split"], item["method"])
        if key in expected_table:
            assert tuple(f"{item[metric]:.4f}" for metric in METRICS) == expected_table[key]

    heldout = {method: {r["question_id"]: r for r in records if r["raw_method"] == method and r["split"] == "test" and r["retrieval_eligible"]} for method in ("B0", "M3")}
    assert set(heldout["B0"]) == set(heldout["M3"])
    assert len(heldout["B0"]) == 96
    groups = defaultdict(list)
    for question_id in sorted(heldout["B0"]):
        group_id = heldout["B0"][question_id]["group_id"]
        assert group_id == heldout["M3"][question_id]["group_id"]
        groups[group_id].append(question_id)
    group_ids = sorted(groups)
    assert len(group_ids) == 62
    draws = np.random.default_rng(SEED).integers(0, len(group_ids), (RESAMPLES, len(group_ids)))
    intervals = []
    for metric in METRICS:
        differences = {question_id: heldout["M3"][question_id][metric] - heldout["B0"][question_id][metric] for question_id in sorted(heldout["B0"])}
        sums = np.array([sum(differences[qid] for qid in groups[group]) for group in group_ids], dtype=float)
        sizes = np.array([len(groups[group]) for group in group_ids], dtype=float)
        bootstrap_means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        low, high = np.quantile(bootstrap_means, [0.025, 0.975], method="linear")
        intervals.append({
            "split": "test", "metric": metric, "difference_direction": "LRR_minus_DR",
            "questions": 96, "clusters": 62, "resamples": RESAMPLES, "seed": SEED,
            "dr_mean": float(np.mean([r[metric] for r in heldout["B0"].values()])),
            "lrr_mean": float(np.mean([r[metric] for r in heldout["M3"].values()])),
            "mean_difference": float(sums.sum() / sizes.sum()),
            "ci95_low": float(low), "ci95_high": float(high),
            "ci_includes_zero": bool(low <= 0 <= high),
            "lrr_wins": sum(delta > 1e-12 for delta in differences.values()),
            "ties": sum(abs(delta) <= 1e-12 for delta in differences.values()),
            "dr_wins": sum(delta < -1e-12 for delta in differences.values()),
        })

    ablation = []
    for raw_method in ("M1", "M1_no_adaptive", "M1_no_terms"):
        all_rows = [r for r in records if r["raw_method"] == raw_method and r["split"] == "dev"]
        values = [r for r in all_rows if r["retrieval_eligible"]]
        assert len(all_rows) == 30 and len(values) == 25
        ablation.append({
            "split": "dev", "method": {**MAIN, **CONTROLS}[raw_method], "raw_method": raw_method,
            "total_questions": 30, "eligible_questions": 25,
            "clusters": len({r["group_id"] for r in values}),
            **{metric: float(np.mean([r[metric] for r in values])) for metric in METRICS},
        })
    assert len({frozenset(r["question_id"] for r in records if r["raw_method"] == method and r["split"] == "dev" and r["retrieval_eligible"]) for method in ("M1", "M1_no_adaptive", "M1_no_terms")}) == 1
    hashes_after = {relative(path): sha256(path) for path in inputs}
    assert hashes_before == hashes_after
    report = {
        "analysis_version": "pa0124-retrieval-revision-v1",
        "source_files_sha256": hashes_before,
        "analysis_script": relative(Path(__file__)),
        "analysis_script_sha256": sha256(Path(__file__)),
        "numpy_version": np.__version__,
        "source_files_unchanged": True,
        "new_answer_generation": False,
        "new_api_calls": False,
        "source_projection_rows": len(raw),
        "selected_main_answers": sum(r["raw_method"] in MAIN for r in records),
        "selected_development_control_answers": sum(r["raw_method"] in CONTROLS for r in records),
        "eligible_main_metric_rows": sum(r["raw_method"] in MAIN and r["retrieval_eligible"] for r in records),
        "saved_metric_recomputation_mismatches": len(mismatches),
        "manuscript_table3_matches_at_four_decimals": True,
        "method_mapping": MAIN,
        "retrieval_eligibility": "Corpus or mixed grounding; nonempty reference facets; no unresolved reference_audit.needs_review. Identical questions for all compared methods.",
        "ranking_conventions": "DR and LAHR preserve saved retrieval-score order; LRR preserves saved selected-context order then remaining reranked candidates. No reranking or answer generation is performed.",
        "metric_conventions": {
            "recall": "Fraction of distinct reference source units with all required literal quotations present within the top-K chunks. Duplicate source units receive no extra credit.",
            "ndcg": "Binary gain at the first occurrence of each distinct reference source unit, provided all required quotations occur within the full top-K prefix; normalized by the ideal ordering of min(K, number of gold units).",
            "evidence_qualified_mrr": "Reciprocal of the earliest original rank prefix up to 10 completing every required quotation for at least one source unit; zero if none qualifies. Includes zero-hit questions.",
        },
        "bootstrap_protocol": {
            "unit": "Existing conversation/shared-evidence group_id clusters",
            "cluster_order": "Lexicographically sorted group IDs",
            "difference": "Per-question LRR minus DR using unrounded metrics",
            "statistic": "Question-weighted mean: sampled cluster delta sums divided by sampled cluster question counts",
            "sampling": "62 clusters with replacement, retaining all eligible questions per drawn cluster",
            "resamples": RESAMPLES, "seed": SEED,
            "interval": "Marginal two-sided 95 percent percentile interval using NumPy linear quantiles",
            "multiple_testing": "No p-values or superiority decisions; these are marginal descriptive intervals, not simultaneous confidence intervals",
            "interpretation": "All three intervals include zero. This does not establish either superiority or equivalence.",
        },
        "summary": summary,
        "paired_cluster_intervals": intervals,
        "development_component_analysis": ablation,
        "development_analysis_interpretation": "Saved component-removal controls, not a coefficient search or held-out comparison. These descriptive results do not establish optimal LAHR coefficients.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv("per_question_metrics.csv", records)
    write_csv("retrieval_summary.csv", summary)
    write_csv("heldout_paired_cluster_intervals.csv", intervals)
    write_csv("development_lahr_components.csv", ablation)
    write_csv("heldout_cluster_membership.csv", [
        {"group_id": group, "question_id": question_id, "eligible_cluster_size": len(groups[group])}
        for group in group_ids for question_id in groups[group]
    ])
    (OUT / "retrieval_analysis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "source_files_unchanged": True,
        "saved_metric_recomputation_mismatches": 0,
        "manuscript_table3_matches_at_four_decimals": True,
        "paired_cluster_intervals": intervals,
        "development_component_analysis": ablation,
    }, indent=2))


if __name__ == "__main__":
    main()
