from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .core import GoldQuestion, digest, read_json, read_jsonl, write_json, write_jsonl


def source_coverage(chunks, question: GoldQuestion):
    """Gold source units are counted once; overlapping chunks cannot multiply credit."""
    if not question.answerable:
        return {"evidence_recall": None, "facet_coverage": None, "complete_evidence": None}
    texts = {}
    for c in chunks:
        texts.setdefault(c.unit_id, []).append(c.text)
    requirements = {}
    facet_hits = []
    for facet in question.facets:
        hits = []
        for evidence in facet.evidence:
            visible = texts.get(evidence.unit_id, [])
            present = all(any(quote in t for t in visible) for quote in evidence.quotes)
            requirements.setdefault(evidence.unit_id, []).append(present)
            hits.append(present)
        facet_hits.append(bool(hits) and all(hits))
    unit_hits = [all(hits) for hits in requirements.values()]
    return {"evidence_recall": float(np.mean(unit_hits)) if unit_hits else 0.,
            "facet_coverage": float(np.mean(facet_hits)) if facet_hits else 0.,
            "complete_evidence": int(bool(facet_hits) and all(facet_hits))}


def retrieval_metrics(ranking, by_id, context, question):
    metrics = {f"context_{k}": v for k, v in source_coverage(context, question).items()}
    gold_units = {e.unit_id for f in question.facets for e in f.evidence}
    for k in (5, 10):
        top = [by_id[row["chunk_id"]] for row in ranking[:k]]
        metrics[f"recall@{k}"] = source_coverage(top, question)["evidence_recall"]
        if not question.answerable:
            metrics[f"ndcg@{k}"] = None
            continue
        # Binary qrels from human-reviewed gold source units. Duplicate units receive zero additional gain.
        seen, dcg = set(), 0.
        for pos, c in enumerate(top, 1):
            if c.unit_id in gold_units and c.unit_id not in seen:
                evidence = [e for f in question.facets for e in f.evidence if e.unit_id == c.unit_id]
                visible = [x.text for x in top if x.unit_id == c.unit_id]
                if all(all(any(q in t for t in visible) for q in e.quotes) for e in evidence):
                    dcg += 1 / math.log2(pos + 1)
            seen.add(c.unit_id)
        ideal = sum(1 / math.log2(pos + 1) for pos in range(1, min(k, len(gold_units)) + 1))
        metrics[f"ndcg@{k}"] = dcg / ideal if ideal else 0.
    return metrics


def paired_bootstrap(rows_a, rows_b, metric, *, seed=20261003, samples=5000):
    a = {r["question_id"]: r for r in rows_a if r.get(metric) is not None}
    b = {r["question_id"]: r for r in rows_b if r.get(metric) is not None}
    if set(a) != set(b) or not a:
        raise ValueError("Paired bootstrap requires identical nonempty question sets")
    groups = {}
    for qid in sorted(a):
        groups.setdefault(a[qid].get("group_id", qid), []).append(float(a[qid][metric]) - float(b[qid][metric]))
    values = list(groups.values())
    rng = np.random.default_rng(seed)
    boot = [np.mean([delta for i in rng.integers(0, len(values), len(values)) for delta in values[i]]) for _ in range(samples)]
    lo, hi = np.quantile(boot, [.025, .975])
    return {"difference": float(np.mean([x for v in values for x in v])), "ci95_low": float(lo),
            "ci95_high": float(hi), "questions": len(a), "groups": len(groups), "resamples": samples}


def export_blind_review(run_dir: Path, seed=20261003):
    rows = [r for r in read_jsonl(run_dir / "results.jsonl") if r["status"] == "ok"]
    rng = np.random.default_rng(seed)
    rng.shuffle(rows)
    mapping, output = {}, []
    for row in rows:
        rid = digest({"run": run_dir.name, "question": row["question_id"], "method": row["method"]})[:20]
        mapping[rid] = {"question_id": row["question_id"], "method": row["method"]}
        output.append({"review_id": rid, "question": row["question"], "answer": row["answer"]["answer"],
            "evidence": row["context"], "correctness_completeness_0_4": "", "citation_support_fraction_0_1": "",
            "unsupported_claims": "", "reviewed": "", "note": ""})
    path = run_dir / "blind_review.csv"
    if path.exists():
        raise FileExistsError("Blind review already exists; never overwrite human scores")
    if not output:
        raise ValueError("No successful answers to review")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    write_json(run_dir / "blind_mapping.json", mapping)
    return path


def load_human_scores(run_dir: Path):
    mapping = read_json(run_dir / "blind_mapping.json")
    with (run_dir / "blind_review.csv").open(encoding="utf-8-sig", newline="") as stream:
        review = list(csv.DictReader(stream))
    if len(review) != len(mapping) or len({r["review_id"] for r in review}) != len(review):
        raise ValueError("Missing or duplicate blind reviews")
    scores = {}
    for row in review:
        if row["review_id"] not in mapping or row["reviewed"].strip().lower() not in {"true", "1", "yes"}:
            raise ValueError("Every blinded answer needs a completed human review")
        score = float(row["correctness_completeness_0_4"])
        faith = float(row["citation_support_fraction_0_1"])
        unsupported = int(row["unsupported_claims"])
        if score not in {0, 1, 2, 3, 4} or not 0 <= faith <= 1 or unsupported < 0:
            raise ValueError("Invalid score range")
        target = mapping[row["review_id"]]
        scores[(target["question_id"], target["method"])] = {
            "human_score": score, "citation_support_fraction": faith, "unsupported_claims": unsupported}
    return scores


def summarize(run_dir: Path, *, require_human=True, seed=20261003):
    import pandas as pd
    rows = read_jsonl(run_dir / "results.jsonl")
    if not rows:
        raise ValueError("No experiment results")
    if require_human and any(r["status"] != "ok" for r in rows):
        raise ValueError("Resolve failed trials before choosing a winner; failures may not be silently excluded")
    if require_human:
        manifest = read_json(run_dir / "manifest.json")
        expected = {(qid, method) for qid in manifest["question_ids"] for method in manifest["methods"]}
        observed = [(r["question_id"], r["method"]) for r in rows]
        if len(set(observed)) != len(observed) or set(observed) != expected:
            raise ValueError("Complete all question/method trials from the manifest before choosing a winner")
        if not {"B0", "B1", "M1", "M2"} <= set(manifest["methods"]):
            raise ValueError("A method recommendation requires all four main methods")
    scores = load_human_scores(run_dir) if require_human else {}
    if require_human and set(scores) != expected:
        raise ValueError("Human scores must match every completed trial")
    flat = []
    for row in rows:
        if row["status"] != "ok":
            continue
        item = {k: row[k] for k in ("question_id", "group_id", "method", "category", "elapsed_seconds", "estimated_uncached_seconds")}
        item.update(row["metrics"])
        item.update({k: v for k, v in row["usage"].items() if k != "events"})
        item.update(scores.get((row["question_id"], row["method"]), {}))
        item["insufficient_evidence_flag"] = int(row["answer"]["insufficient_evidence"])
        flat.append(item)
    frame = pd.DataFrame(flat)
    if frame.empty:
        raise ValueError("No successful trials")
    summary_rows = []
    for method, group in frame.groupby("method"):
        item = {"method": method, "questions": len(group),
            "latency_p50_seconds": float(group.elapsed_seconds.quantile(.5)),
            "latency_p95_seconds": float(group.elapsed_seconds.quantile(.95)),
            "estimated_uncached_p50_seconds": float(group.estimated_uncached_seconds.quantile(.5)),
            "api_calls": int(group.api_calls.sum()), "cache_hits": int(group.cache_hits.sum()),
            "paid_cost_usd": float(group.paid_cost_usd.sum()), "logical_cost_usd": float(group.logical_cost_usd.sum())}
        for metric in ["recall@5", "recall@10", "ndcg@5", "ndcg@10", "context_facet_coverage",
                       "context_complete_evidence", "human_score", "citation_support_fraction", "unsupported_claims", "insufficient_evidence_flag"]:
            if metric in group:
                item[metric] = float(group[metric].mean())
        summary_rows.append(item)
    summary = pd.DataFrame(summary_rows)
    frame.to_csv(run_dir / "per_question.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8-sig")
    frame.groupby(["method", "category"]).mean(numeric_only=True).to_csv(run_dir / "by_category.csv", encoding="utf-8-sig")
    main = {m: [r for r in flat if r["method"] == m] for m in ("B0", "B1", "M1", "M2")}
    comparisons = []
    metric = "human_score" if require_human else "context_facet_coverage"
    by_method = {m: [r for r in flat if r["method"] == m] for m in frame.method.unique()}
    pairs = [("M1", "B0"), ("M1", "B1"), ("M2", "B0"), ("M2", "B1"), ("B1", "B0"), ("M2", "M1"),
             ("M1", "M1_no_adaptive"), ("M1", "M1_no_terms"),
             ("M2", "M2_rank"), ("M2", "M2_mmr"), ("M2", "M2_no_dependencies")]
    for improved, base in pairs:
        a = [r for r in by_method.get(improved, []) if r.get(metric) is not None]
        b = [r for r in by_method.get(base, []) if r.get(metric) is not None]
        shared = {r["question_id"] for r in a} & {r["question_id"] for r in b}
        if not shared:
            continue
        missing = len({r["question_id"] for r in a} ^ {r["question_id"] for r in b})
        comparisons.append({"method": improved, "baseline": base, "metric": metric,
            "unpaired_questions": missing, "preliminary": not require_human,
            **paired_bootstrap([r for r in a if r["question_id"] in shared], [r for r in b if r["question_id"] in shared], metric, seed=seed)})
    write_json(run_dir / "comparisons.json", comparisons)
    winner = {"status": "preliminary_no_human_scores", "method": None}
    if require_human:
        main_summary = summary[summary.method.isin(main)].copy()
        best = main_summary.sort_values(["human_score", "logical_cost_usd"], ascending=[False, True]).iloc[0]
        candidates = [best.method]
        for _, rival in main_summary.iterrows():
            if rival.method == best.method:
                continue
            ci = paired_bootstrap(main[best.method], main[rival.method], "human_score", seed=seed)
            if ci["ci95_low"] <= 0 <= ci["ci95_high"]:
                candidates.append(rival.method)
        choice = main_summary[main_summary.method.isin(candidates)].sort_values(
            ["logical_cost_usd", "estimated_uncached_p50_seconds", "method"]).iloc[0]
        winner = {"status": "human_reviewed", "method": choice.method, "statistically_tied_candidates": candidates,
            "selection": "human score; if 95% interval includes zero, logical cost then estimated uncached latency",
            "limitations": "One Thai textbook corpus and one human reviewer; latency reconstruction is an estimate, not a cold API benchmark."}
        full_test = manifest.get("split") == "test" and len(manifest["question_ids"]) == 120
        winner.update(scope=manifest.get("split", "unknown"), questions=len(manifest["question_ids"]),
                      full_test=full_test, quality_superiority_demonstrated=full_test and len(candidates) == 1)
        if not full_test:
            winner.update(status="human_reviewed_pilot_or_dev", candidate_method=choice.method, method=None)
    write_json(run_dir / "recommendation.json", winner)
    return frame, summary, comparisons, winner


def plot_results(run_dir: Path, frame, summary):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, label in zip(axes,
        ["human_score" if "human_score" in summary else "context_facet_coverage", "logical_cost_usd", "latency_p50_seconds"],
        ["Human score (0-4)" if "human_score" in summary else "Evidence coverage (preliminary)", "Logical API cost (USD)", "Observed p50 latency (seconds)"]):
        ax.bar(summary.method, summary[metric])
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    path = run_dir / "comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
