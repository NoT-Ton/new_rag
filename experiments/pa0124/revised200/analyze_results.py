"""Offline summaries for the revised 200-question DR/LAHR/LRR experiment.

This module does not import the experiment controller, load credentials, or make
network calls. It validates question membership and denominators before writing
the requested retrieval and response-time summaries.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


VERSION = "revised200-retrieval-latency-summary-v1"
METHODS = ("B0", "M1", "M3")
METHOD_LABELS = {"B0": "DR", "M1": "LAHR", "M3": "LRR"}
METHOD_ALIASES = {**{m: m for m in METHODS}, "DR": "B0", "LAHR": "M1", "LRR": "M3"}
SPLITS = ("overall", "dev", "test", "new50")
SPLIT_LABELS = {"overall": "Overall", "dev": "Development",
                "test": "Held-out/Test", "new50": "Additional/Add-on"}
EXPECTED_QUESTIONS = {"dev": 30, "test": 120, "new50": 50}
EXPECTED_RETRIEVAL = {"dev": 27, "test": 108, "new50": 45}
METRICS = ("recall@10", "ndcg@10")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_results(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Result line {line_number} is not an object")
            rows.append(value)
    return rows


def finite_number(value: Any, label: str, *, positive: bool = False,
                  unit_interval: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a numeric value, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite")
    if positive and result <= 0:
        raise ValueError(f"{label} must be greater than zero")
    if unit_interval and not 0 <= result <= 1:
        raise ValueError(f"{label} must be in [0, 1]")
    return result


def linear_quantile(values: Iterable[float], probability: float) -> float | None:
    """NumPy/Pandas default linear quantile, including even-sample medians."""
    numbers = sorted(values)
    if not numbers:
        return None
    if not 0 <= probability <= 1:
        raise ValueError("Quantile probability must be in [0, 1]")
    position = (len(numbers) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    return numbers[low] + (numbers[high] - numbers[low]) * (position - low)


def arithmetic_mean(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def retrieval_applicable(case: dict[str, Any]) -> bool:
    """Retain the existing report's corpus/mixed + literal-facet rule."""
    audit = case.get("reference_audit") or {}
    return (case.get("grounding") in {"corpus", "mixed"}
            and bool(case.get("facets"))
            and not bool(audit.get("needs_review")))


def snapshot_cases(snapshot: Any) -> list[dict[str, Any]]:
    cases = snapshot.get("questions") if isinstance(snapshot, dict) else snapshot
    if not isinstance(cases, list) or not all(isinstance(q, dict) for q in cases):
        raise ValueError("Snapshot must contain a questions list")
    ids = [q.get("question_id") for q in cases]
    if any(not isinstance(qid, str) or not qid for qid in ids):
        raise ValueError("Every snapshot case needs a nonempty question_id")
    if len(ids) != len(set(ids)):
        raise ValueError("Snapshot has duplicate question IDs")
    split_counts = Counter(q.get("split") for q in cases)
    if dict(split_counts) != EXPECTED_QUESTIONS:
        raise ValueError(f"Snapshot split counts differ: {dict(split_counts)}")
    eligible_counts = Counter(q["split"] for q in cases if retrieval_applicable(q))
    if dict(eligible_counts) != EXPECTED_RETRIEVAL:
        raise ValueError(f"Retrieval denominators differ: {dict(eligible_counts)}")
    return cases


def summarize_records(records: list[dict[str, Any]], snapshot: Any, *,
                      allow_partial: bool = False,
                      latency_field: str | None = None) -> dict[str, Any]:
    """Validate and summarize in-memory records; no file or network writes."""
    cases = snapshot_cases(snapshot)
    by_id = {q["question_id"]: q for q in cases}
    eligible = {qid for qid, case in by_id.items() if retrieval_applicable(case)}
    if latency_field is None:
        # Use one latency definition for the entire experiment, never silently
        # mix retry-inclusive and successful-attempt-only time across methods.
        latency_field = ("latency_including_failed_attempts_seconds"
                         if any("latency_including_failed_attempts_seconds" in r
                                for r in records) else "elapsed_seconds")
    seen: set[tuple[str, str]] = set()
    normalized = []
    for index, row in enumerate(records, 1):
        method = METHOD_ALIASES.get(row.get("method"))
        if method is None:
            raise ValueError(f"Unexpected method at result {index}: {row.get('method')!r}")
        qid = row.get("question_id")
        if qid not in by_id:
            raise ValueError(f"Result has unknown question ID: {qid!r}")
        key = (method, qid)
        if key in seen:
            raise ValueError(f"Duplicate method/question result: {key}")
        seen.add(key)
        case = by_id[qid]
        if row.get("split") != case["split"]:
            raise ValueError(f"Split mismatch for {key}")
        applicable = qid in eligible
        if "retrieval_applicable" in row:
            flag = row["retrieval_applicable"]
            if not isinstance(flag, bool) or flag != applicable:
                raise ValueError(f"Retrieval applicability mismatch for {key}")
        status = row.get("status")
        if status not in (None, "ok", "complete", "completed", "success"):
            raise ValueError(f"Result is not a completed answer for {key}: {status!r}")
        elapsed = finite_number(row.get(latency_field), f"{key}.{latency_field}", positive=True)
        metrics = row.get("metrics") or {}
        if not isinstance(metrics, dict):
            raise ValueError(f"Metrics must be an object for {key}")
        values = {}
        if applicable:
            for metric in METRICS:
                values[metric] = finite_number(metrics.get(metric), f"{key}.{metric}", unit_interval=True)
        normalized.append({"method": method, "question_id": qid,
                           "split": case["split"], "retrieval_applicable": applicable,
                           "elapsed_seconds": elapsed, "metrics": values})

    expected_ids = set(by_id)
    coverage = {}
    complete = True
    for method in METHODS:
        present = {r["question_id"] for r in normalized if r["method"] == method}
        missing = sorted(expected_ids - present)
        coverage[method] = {"method": METHOD_LABELS[method], "expected_answers": 200,
                            "completed_answers": len(present), "missing_question_ids": missing,
                            "complete": not missing}
        complete = complete and not missing
    if not complete and not allow_partial:
        counts = {m: x["completed_answers"] for m, x in coverage.items()}
        raise ValueError(f"Experiment incomplete; expected 200 answers per method, got {counts}")

    summaries = []
    for split in SPLITS:
        selected_cases = cases if split == "overall" else [q for q in cases if q["split"] == split]
        expected_n = len(selected_cases)
        expected_eligible_n = sum(retrieval_applicable(q) for q in selected_cases)
        for method in METHODS:
            rows = [r for r in normalized if r["method"] == method
                    and (split == "overall" or r["split"] == split)]
            metric_rows = [r for r in rows if r["retrieval_applicable"]]
            recall = [r["metrics"]["recall@10"] for r in metric_rows]
            ndcg = [r["metrics"]["ndcg@10"] for r in metric_rows]
            times = [r["elapsed_seconds"] for r in rows]
            summaries.append({
                "set": SPLIT_LABELS[split], "split": split,
                "method": METHOD_LABELS[method], "method_id": method,
                "expected_questions": expected_n, "completed_questions": len(rows),
                "expected_retrieval_eligible": expected_eligible_n,
                "retrieval_eligible_completed": len(metric_rows),
                "recall_n": len(recall), "ndcg_n": len(ndcg),
                "Recall@10": arithmetic_mean(recall), "nDCG@10": arithmetic_mean(ndcg),
                "latency_n": len(times),
                "median_response_seconds": linear_quantile(times, .5),
                "p95_response_seconds": linear_quantile(times, .95),
                "complete": len(rows) == expected_n and len(metric_rows) == expected_eligible_n,
            })
    return {
        "version": VERSION, "complete": bool(complete),
        "partial_results": not complete, "methods": coverage,
        "snapshot_questions": len(cases), "retrieval_eligible": len(eligible),
        "excluded_from_retrieval_only": len(cases) - len(eligible),
        "latency_field": latency_field,
        "latency_definition": "Per-answer recorded response duration; includes every completed answer, including history-only questions. Retry-inclusive when that field exists.",
        "retrieval_definition": "Arithmetic mean over corpus/mixed cases with literal facets and no unresolved reference-audit flag; zero-hit eligible cases remain in the mean. History-only and other ineligible cases are excluded, never converted to zero.",
        "percentile_definition": "Linear interpolation at (n-1)*q, matching NumPy/Pandas default quantiles",
        "rows": summaries,
    }


def analyze(results_path: Path | str, snapshot_path: Path | str,
            output_dir: Path | str, *, allow_partial: bool = False,
            latency_field: str | None = None) -> dict[str, Any]:
    results_path, snapshot_path, output_dir = map(Path, (results_path, snapshot_path, output_dir))
    report = summarize_records(read_results(results_path), read_json(snapshot_path),
                               allow_partial=allow_partial, latency_field=latency_field)
    report["created_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["sources"] = {
        "results": {"path": str(results_path.resolve()),
                    "sha256": hashlib.sha256(results_path.read_bytes()).hexdigest()},
        "snapshot": {"path": str(snapshot_path.resolve()),
                     "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "summary_partial" if report["partial_results"] else "summary"
    json_path, csv_path = output_dir / f"{stem}.json", output_dir / f"{stem}.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["rows"][0]))
        writer.writeheader()
        writer.writerows(report["rows"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Fresh result records in JSONL format")
    parser.add_argument("snapshot", type=Path, help="Frozen revised snapshot JSON with questions list")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pa0124_hard_rerun_20261115/analysis"))
    parser.add_argument("--allow-partial", action="store_true", help="Write explicitly labeled progress summaries only")
    parser.add_argument("--latency-field", help="Override the global recorded latency field")
    args = parser.parse_args()
    report = analyze(args.results, args.snapshot, args.output_dir,
                     allow_partial=args.allow_partial, latency_field=args.latency_field)
    print(json.dumps({"complete": report["complete"], "retrieval_eligible": report["retrieval_eligible"],
                      "latency_field": report["latency_field"], "overall": report["rows"][:3]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
