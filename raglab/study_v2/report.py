"""Rebuild study-v2 reports from recorded answers; never call a paid API."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import hashlib
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

from raglab.core import digest, read_json, read_jsonl, write_json
from raglab.database import open_store

MAIN_METHODS = ["B0", "M1", "M2", "M3"]
SCORE = "correctness_completeness_0_4"
METRICS = [SCORE, "recall@5", "recall@10", "ndcg@5", "ndcg@10", "context_facet_coverage",
           "context_evidence_recall", "context_complete_evidence", "history_accuracy",
           "citation_support_fraction", "unsupported_claims", "insufficient_response_correct"]
BOOTSTRAP_SEED = 20261004
BOOTSTRAP_SAMPLES = 5000
TARGET_SCORE = 3.3
RETRIEVAL_METRICS = ["recall@5", "recall@10", "ndcg@5", "ndcg@10", "context_facet_coverage",
                     "context_evidence_recall", "context_complete_evidence"]
GRADE_METRICS = [SCORE, "history_accuracy", "citation_support_fraction", "unsupported_claims", "insufficient_response_correct"]
REPETITION_VERSION = "offline-exact-prose-repetition-v1"
REPETITION_MIN_CHARS = 160


def answer_repetition_diagnostics(answer):
    """Flag substantial verbatim prose repetition separately from AI grades.

    This intentionally does not detect paraphrases or judge whether repetition
    is appropriate. Positions/fractions refer to normalized, math-stripped
    prose, while the raw answer hash identifies the unchanged source text.
    """
    if not isinstance(answer, str):
        raise TypeError("Repetition diagnostics require the actual answer text")
    prose = unicodedata.normalize("NFKC", answer).casefold()
    prose = re.sub(r"```.*?```", " ", prose, flags=re.S)
    for pattern in (r"\$\$.*?\$\$", r"\\\[.*?\\\]", r"\\\(.*?\\\)", r"(?<!\\)\$(?:\\.|[^$])*?(?<!\\)\$"):
        prose = re.sub(pattern, " ", prose, flags=re.S)
    # Strip only recognized source/history citation markers, not arbitrary
    # bracketed content which may be part of the answer's meaning.
    prose = re.sub(r"\[(?:[a-f0-9]{12,64}\.[^\]\s]+|history:[^\]\r\n]+)\]", " ", prose)

    def normalize(value):
        return re.sub(r"\s+", " ", value).strip()

    def substantial(value):
        if len(value) < REPETITION_MIN_CHARS:
            return False
        thai = re.findall(r"[ก-ฮ]", value)
        words = re.findall(r"\b[a-z]{3,}\b", value)
        return ((len(thai) >= 60 and len(set(thai)) >= 10) or
                (len(words) >= 18 and len(set(words)) >= 6))

    paragraphs = [normalize(part) for part in re.split(r"\n\s*\n", prose)]
    duplicate_paragraphs = {part: count for part, count in Counter(paragraphs).items()
                            if count > 1 and substantial(part)}
    normalized = normalize(prose)
    # A 96-character anchor every 32 characters finds any verbatim prose
    # fragment >=160 characters even if it begins between anchor positions.
    # Extend anchors to complete non-overlapping matches; reject short/math
    # repetitions with the natural-language gate above.
    longest = ""
    repeated_ranges = []
    anchor_length, stride = 96, 32
    for start in range(0, max(0, len(normalized) - anchor_length + 1), stride):
        anchor = normalized[start:start + anchor_length]
        if not re.search(r"[ก-ฮ]", anchor) and len(re.findall(r"\b[a-z]{3,}\b", anchor)) < 4:
            continue
        other = normalized.find(anchor, start + anchor_length)
        while other != -1:
            left, right, length = start, other, anchor_length
            distance = right - left
            while left > 0 and right > 0 and length < distance and normalized[left - 1] == normalized[right - 1]:
                left -= 1
                right -= 1
                length += 1
            while right + length < len(normalized) and length < distance and normalized[left + length] == normalized[right + length]:
                length += 1
            fragment = normalized[left:left + length]
            if substantial(fragment):
                repeated_ranges.append((right, right + length))
                if len(fragment) > len(longest):
                    longest = fragment
            other = normalized.find(anchor, other + 1)
    # Duplicate paragraphs may begin at a boundary where the anchor would
    # otherwise include a different adjacent paragraph. Count their later
    # occurrences explicitly; union avoids counting overlapping hits twice.
    for paragraph in duplicate_paragraphs:
        found = normalized.find(paragraph)
        found = normalized.find(paragraph, found + len(paragraph))
        while found != -1:
            repeated_ranges.append((found, found + len(paragraph)))
            found = normalized.find(paragraph, found + len(paragraph))
        if len(paragraph) > len(longest):
            longest = paragraph
    merged = []
    for start, end in sorted(repeated_ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    repeated_chars = sum(end - start for start, end in merged)
    return {"version": REPETITION_VERSION, "heuristic": True, "ai_score_unchanged": True,
            "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "detected": bool(merged), "duplicate_paragraph_count": len(duplicate_paragraphs),
            "duplicate_paragraph_extra_occurrences": sum(count - 1 for count in duplicate_paragraphs.values()),
            "repeated_fragment_regions": len(merged), "longest_repeated_fragment_chars": len(longest),
            "normalized_prose_chars": len(normalized), "repeated_prose_chars": repeated_chars,
            "repeated_prose_fraction": repeated_chars / len(normalized) if normalized else 0.0,
            "excerpt": longest[:220], "minimum_fragment_chars": REPETITION_MIN_CHARS,
            "interpretation": "Exact substantial prose duplication only; review context. Does not score correctness or detect paraphrase repetition.",
            "normalization": "NFKC/casefold/whitespace; fenced code, LaTeX math and recognized citations excluded"}


def prior_conflict_resolution_confirmed(row):
    rounds = row.get("grade_rounds", [])
    if not row.get("grade_prior_reference_conflict_resolved") or len(rounds) != 3:
        return False
    last = rounds[-1]
    grade = last.get("grade", {})
    proof = grade.get("supporting_evidence", [])
    return bool(last.get("round") == "adjudication" and grade.get("resolved_prior_reference_conflict")
                and not last.get("consistency_issues") and not grade.get("needs_review")
                and not grade.get("reference_conflict") and grade.get("fulfillment") != "uncertain"
                and str(grade.get("conflict_resolution_reason", "")).strip()
                and proof and all(str(span.get("source_id", "")).strip() and str(span.get("quote", "")).strip()
                                  for span in proof))


def grade_is_unresolved(row, case):
    rounds = row.get("grade_rounds", [])
    prior_conflict = any(r.get("grade", {}).get("reference_conflict") for r in rounds)
    last = rounds[-1] if rounds else {}
    last_grade = last.get("grade", {})
    last_unresolved = bool(last.get("consistency_issues") or last_grade.get("needs_review") or
                           last_grade.get("reference_conflict") or last_grade.get("fulfillment") == "uncertain")
    return bool(row.get("grade_needs_review") or (row.get("ai_grade") or {}).get(SCORE) is None or
                case.get("reference_audit", {}).get("needs_review") or
                last_unresolved or
                (prior_conflict and not prior_conflict_resolution_confirmed(row)))


def calibration_diagnostics(root, evaluator_version):
    """Read frozen development checks; never replace the judge's raw scores."""
    directory = Path(root) / "outputs/study_v2/calibration" / evaluator_version
    summary_path = directory / "summary.json"
    result = {"evaluator_version": evaluator_version, "available": summary_path.exists(),
              "passed": False, "quality_claim_allowed": False, "diagnostics": [],
              "interpretation": "Development judge diagnostics are separate from experiment answers. Failure/missing evidence makes all AI quality means provisional; raw grades remain unchanged."}
    if not summary_path.exists():
        result["state"] = "judge_calibration_missing"
        return result
    summary = read_json(summary_path)
    if summary.get("evaluator_version") != evaluator_version:
        raise ValueError("Judge calibration belongs to a different evaluator version")
    diagnostics = []
    for source in sorted(directory.glob("*.json")):
        if source.name == "summary.json":
            continue
        raw = read_json(source)
        grade_record = raw.get("grade", {})
        if grade_record.get("evaluator_version") != evaluator_version:
            raise ValueError("Calibration diagnostic mixes evaluator versions")
        if not raw.get("diagnostic_only") or raw.get("included_in_main_results") is not False:
            raise ValueError("Calibration must remain separate from actual experiment rows")
        diagnostics.append({**raw, "source": source.relative_to(root).as_posix(),
                            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
    valid = (bool(diagnostics) and summary.get("not_main_answers") is True and
             summary.get("diagnostic_count") == len(diagnostics))
    passed = bool(valid and summary.get("passed") is True and all(d.get("passed") is True for d in diagnostics))
    result.update(summary=summary, source=summary_path.relative_to(root).as_posix(),
                  source_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                  passed=passed, quality_claim_allowed=passed, diagnostics=diagnostics,
                  failed_diagnostics=[{"label": d.get("label"), "question_id": d.get("question_id"),
                                       "expectation": d.get("expectation"),
                                       "observed_raw_score": d.get("grade", {}).get("grade", {}).get(SCORE),
                                       "observed_needs_review": d.get("grade", {}).get("needs_review")}
                                      for d in diagnostics if d.get("passed") is not True],
                  state="judge_calibration_passed" if passed else "judge_calibration_failed")
    return result


def discarded_development_revisions(root, current_run_id, active_rows):
    """Describe archived development attempts, never add their answers to rows."""
    root = Path(root)
    notes = []
    paid_events = {}
    for source in sorted((root / "data/study_v2/development_revisions").glob("*/revision_reason.json")):
        reason = read_json(source)
        old_run = reason.get("old_run_id")
        if old_run and (current_run_id == old_run or any(r.get("run_id") == old_run for r in active_rows)):
            raise ValueError("Discarded development generation cannot be included in current experiment rows")
        archive = source.parent
        raw_files = sorted((archive / "outputs/raw_trials").glob("*/*.json"))
        raw_rows = [read_json(file) for file in raw_files]
        if reason.get("old_raw_trials") != len(raw_rows):
            raise ValueError("Archived development raw row count differs from preserved revision metadata")
        new_rows = [r for r in raw_rows if not r.get("reused_from_run")]
        methods = dict(sorted(Counter(r["method"] for r in raw_rows).items()))
        if reason.get("old_M3_answers") != methods.get("M3", 0):
            raise ValueError("Archived M3 answer count differs from preserved revision metadata")
        revision_events = {}
        for row in new_rows:
            for event in row.get("usage", {}).get("events", []):
                paid = float(event.get("paid_cost_usd", 0))
                if paid <= 0:
                    continue
                identity = event.get("response_id") or digest(event)
                if identity in paid_events and paid_events[identity] != paid:
                    raise ValueError("Archived API response has conflicting recorded paid cost")
                revision_events[identity] = paid
                paid_events[identity] = paid
        notes.append({"revision": archive.name, "source": source.relative_to(root).as_posix(),
                      "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), **reason,
                      "archived_raw_method_counts": methods, "archived_new_answers": len(new_rows),
                      "archived_reused_original_answers": len(raw_rows) - len(new_rows),
                      "new_answers_excluded_from_current_counts": True,
                      "excluded_generation_answer_hashes": [{"question_id": r["question_id"], "method": r["method"],
                                                              "answer_hash": digest(r["answer"])} for r in new_rows],
                      "known_saved_generation_paid_usd": sum(revision_events.values()),
                      "known_saved_generation_paid_api_responses": len(revision_events)})
    return {"current_run_id": current_run_id, "revisions": notes,
            "archived_new_answers_excluded": sum(r["archived_new_answers"] for r in notes),
            "known_saved_generation_paid_usd": sum(paid_events.values()),
            "paid_response_deduplication": "provider response_id; full event hash only if response_id unavailable",
            "cost_interpretation": "Known paid generation recorded in discarded dev answers, included in the batch ledger, never added to its total again. This is a lower bound: rejected/unfinished requests may have no saved answer. Archived grading may be validly reused by exact-input cache and is not allocated as discarded generation overhead.",
            "selection_rule": "Current generation lock only; archived new answers/scores never enter the main answer count or determine scores"}


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def clustered_interval(rows, *, metric=SCORE, seed=BOOTSTRAP_SEED, samples=BOOTSTRAP_SAMPLES):
    """Sample whole conversation/shared-evidence clusters, retaining all turns."""
    groups = {}
    for row in rows:
        value = row.get(metric)
        if value is not None and np.isfinite(float(value)):
            groups.setdefault(row.get("group_id") or row["question_id"], []).append(float(value))
    if not groups:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "questions": 0, "groups": 0,
                "resamples": samples, "seed": seed}
    values = [groups[key] for key in sorted(groups)]
    sums = np.array([sum(group) for group in values], dtype=float)
    sizes = np.array([len(group) for group in values], dtype=float)
    selections = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    means = sums[selections].sum(axis=1) / sizes[selections].sum(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return {"mean": float(sums.sum() / sizes.sum()), "ci95_low": float(low), "ci95_high": float(high),
            "questions": int(sizes.sum()), "groups": len(groups), "resamples": samples, "seed": seed}


def paired_interval(rows_a, rows_b, *, metric=SCORE):
    a, b = ({r["question_id"]: r for r in rows if r.get(metric) is not None} for rows in (rows_a, rows_b))
    if not a or set(a) != set(b):
        raise ValueError("Paired intervals require identical nonempty scored question sets")
    delta = []
    for qid in sorted(a):
        if (a[qid].get("group_id") or qid) != (b[qid].get("group_id") or qid):
            raise ValueError("Paired methods disagree on question cluster")
        delta.append({"question_id": qid, "group_id": a[qid].get("group_id") or qid,
                      metric: float(a[qid][metric]) - float(b[qid][metric])})
    result = clustered_interval(delta, metric=metric)
    result["difference"] = result.pop("mean")
    return result


def _encoded(value):
    import json
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _stage(phase):
    if phase.startswith("study_v2_judge_"):
        return "grading_v2"
    return {"v2_gold_audit": "gold_audit", "v2_gold_vision": "gold_audit_vision",
            "v2_questions": "new_question_authoring", "v2_rerank": "reranking",
            "v2_answer": "answer_generation", "v2_judge": "grading_v2",
            "study_v2_gold_audit": "gold_audit", "study_v2_pdf_conflict": "gold_audit_vision",
            "study_v2_gold_resolution": "gold_reference_resolution",
            "study_v2_answerability_repair": "gold_answerability_repair",
            "study_v2_new_gold": "new_question_authoring",
            "study_answer": "original_experiment", "study_judge": "grading_v1"}.get(phase, "preparation")


def _recorded_event_usage(rows):
    """Attribute paid/cache events without changing experiment usage records.

    The ledger is authoritative for the batch's billed/reserved totals. This
    view is only the source/new answer+grading event sample, not the batch total.
    """
    groups = {}
    def add(scope, phase, event):
        value = groups.setdefault((scope, phase), {"scope": scope, "phase": phase, "api_calls": 0,
            "cache_hits": 0, "logical_cost_usd": 0.0, "source_paid_cost_usd": 0.0, "current_paid_cost_usd": 0.0})
        hit = bool(event.get("cache_hit"))
        paid = float(event.get("paid_cost_usd", 0))
        value["api_calls"] += not hit
        value["cache_hits"] += hit
        value["logical_cost_usd"] += float(event.get("cost_usd", 0))
        value["source_paid_cost_usd"] += paid
        value["current_paid_cost_usd"] += 0 if scope == "reused_v1_source" else paid
    for row in rows:
        reused = bool(row.get("reused_from_run"))
        rank_events = Counter(_encoded(e) for e in row.get("trace", {}).get("rerank_usage", {}).get("events", []))
        for event in row.get("usage", {}).get("events", []):
            key = _encoded(event)
            if reused:
                phase = "study_answer"
            elif rank_events[key]:
                phase = "v2_rerank"
                rank_events[key] -= 1
            else:
                phase = "v2_answer"
            add("reused_v1_source" if reused else "new_v2_generation", phase, event)
        for grading_round in row.get("grade_rounds", []):
            phase = "study_v2_judge_" + grading_round["round"]
            for event in grading_round.get("usage", {}).get("events", []):
                add("v2_grading", phase, event)
    return [groups[key] for key in sorted(groups)]


def _legacy_comparisons(root, out, legacy, active_rows, originals, references, calibration_passed):
    """Keep old controls paired with old answers; never compare to fresh runs."""
    summaries, comparisons = [], []
    for method in sorted({r["method"] for r in legacy}):
        selected = [r for r in legacy if r["method"] == method]
        ci = clustered_interval(selected)
        unresolved = sum(r["grade_needs_review"] for r in selected)
        allowed = bool(calibration_passed and not unresolved)
        summaries.append({"method": method, "questions": len(selected), "analysis_scope": "legacy_same_actual_answers",
            "provisional_score_mean": ci["mean"], "provisional_score_ci95_low": ci["ci95_low"], "provisional_score_ci95_high": ci["ci95_high"],
            SCORE: ci["mean"] if allowed else None, "score_ci95_low": ci["ci95_low"] if allowed else None,
            "score_ci95_high": ci["ci95_high"] if allowed else None, "unresolved_grades": unresolved,
            "judge_calibration_passed": calibration_passed, "quality_claim_allowed": allowed,
            "original_logical_cost_retained": True, "new_generation_paid_usd": 0.0,
            "logical_cost_usd": sum(r["logical_cost_usd"] for r in selected),
            "latency_p50_seconds": float(np.quantile([r["elapsed_seconds"] for r in selected], .5)),
            "latency_p95_seconds": float(np.quantile([r["elapsed_seconds"] for r in selected], .95)),
            "timing_source": "measured_original_run"})
    for control in sorted({r["method"] for r in legacy if r["method"] not in MAIN_METHODS}):
        baseline = control.split("_")[0]
        a, b = ([r for r in legacy if r["method"] == m] for m in (baseline, control))
        shared = {r["question_id"] for r in a} & {r["question_id"] for r in b}
        a, b = [r for r in a if r["question_id"] in shared], [r for r in b if r["question_id"] in shared]
        if not shared:
            continue
        ci = paired_interval(a, b)
        unresolved = sum(r["grade_needs_review"] for r in a + b)
        allowed = bool(calibration_passed and not unresolved)
        if not allowed:
            ci.update(provisional_difference=ci["difference"], provisional_ci95_low=ci["ci95_low"],
                      provisional_ci95_high=ci["ci95_high"], difference=None, ci95_low=None, ci95_high=None)
        comparisons.append({"method": baseline, "baseline": control, "metric": SCORE, "split": "legacy_matched",
            "analysis_scope": "legacy_baseline_vs_legacy_control_only", "fresh_main_used": False,
            "unresolved_grades": unresolved, "judge_calibration_passed": calibration_passed, "quality_claim_allowed": allowed, **ci})
    write_json(out / "legacy_summary.json", summaries)
    write_json(out / "legacy_ablation_comparisons.json", comparisons)


def summarize(root: Path, *, require_complete=True):
    from .base import paths, load_snapshot, load_effective_cases
    from .grading import EVALUATOR_VERSION
    root = Path(root)
    data, out = paths(root)
    out.mkdir(parents=True, exist_ok=True)
    snapshot = load_snapshot(root)
    calibration = calibration_diagnostics(root, EVALUATOR_VERSION)
    calibration_passed = calibration["passed"]
    write_json(out / "calibration_diagnostics.json", calibration)
    questions = load_effective_cases(root)
    references = {q["question_id"]: q for q in questions}
    if len(references) != len(questions):
        raise ValueError("Duplicate reference question IDs")
    projection_path = out / "final_projection/manifest.json"
    legacy_rows, projection, projection_verified, grade_cache_limits, exact_grade_cache = [], None, True, None, True
    m3_cache_limits, exact_m3_cache = None, True
    if projection_path.exists():
        from scripts.study_v2_final_projection import load as load_projection
        projection, projected = load_projection(root)
        rows, legacy_rows = projected["results.jsonl"], projected["legacy_results.jsonl"]
        proof_path = out / "final_projection/verification.json"
        proof = read_json(proof_path) if proof_path.exists() else {}
        grade_cache_limits = proof.get("grade_cache_provenance_limitations")
        exact_grade_cache = proof.get("exact_grade_cache_provenance_complete", True)
        m3_cache_limits = proof.get("m3_cache_provenance_limitations")
        exact_m3_cache = proof.get("exact_m3_cache_provenance_complete", True)
        projection_verified = bool(proof.get("status") in {"passed", "passed_structural_with_provenance_limitations"} and proof.get("parent_run_id") == projection["parent_run_id"] and
            proof.get("repeat_run_id") == projection["repeat_run_id"] and proof.get("evaluator_version") == EVALUATOR_VERSION and
            proof.get("projection_manifest_sha256") == hashlib.sha256(projection_path.read_bytes()).hexdigest())
        if require_complete and not projection_verified:
            raise ValueError("Final projection needs current passed PG/cache/gold/history verification before complete reporting")
    else:
        if require_complete and (data / "fresh_baselines/active_repeat.json").exists():
            raise ValueError("Fresh-answer protocol is active; build and verify final projection before reporting the complete study")
        rows = read_jsonl(out / "results.jsonl")
    if not rows:
        raise ValueError("No saved v2 answer results")
    if grade_cache_limits:
        limitation_path = out / "final_projection/grade_cache_provenance_limitations.json"
        if read_json(limitation_path) != grade_cache_limits or hashlib.sha256(limitation_path.read_bytes()).hexdigest() != proof["grade_cache_limitation_file_sha256"]:
            raise ValueError("Grade cache loss receipt changed after final structural verification")
        write_json(out / "grade_cache_provenance_limitations.json", grade_cache_limits)
    if m3_cache_limits:
        limitation_path = out / "final_projection/m3_cache_provenance_limitations.json"
        if read_json(limitation_path) != m3_cache_limits or hashlib.sha256(limitation_path.read_bytes()).hexdigest() != proof["m3_cache_limitation_file_sha256"]:
            raise ValueError("M3 rerank cache loss receipt changed after final structural verification")
        write_json(out / "m3_cache_provenance_limitations.json", m3_cache_limits)
    current_lock_path = data / "run_lock.json"
    current_run_id = read_json(current_lock_path).get("run_id") if current_lock_path.exists() else None
    allowed_runs = {current_run_id, projection["repeat_run_id"]} if projection else {current_run_id}
    if current_run_id and any(row.get("run_id") not in allowed_runs for row in rows):
        raise ValueError("Report rows do not belong exclusively to the current generation lock")
    revisions = discarded_development_revisions(root, current_run_id, rows)
    write_json(out / "development_revisions.json", revisions)
    expected_main = {(q["question_id"], m) for q in questions for m in MAIN_METHODS}
    expected_controls = {(c["question_id"], c["method"]) for c in snapshot.get("control_schedule", [])}
    expected = expected_main | expected_controls
    observed = [(r["question_id"], r["method"]) for r in rows]
    if len(observed) != len(set(observed)):
        raise ValueError("Duplicate answer rows; refuse to double-count results")
    unexpected = set(observed) - expected
    if unexpected:
        raise ValueError(f"Answers outside the locked v2 schedule: {sorted(unexpected)[:5]}")
    missing = expected - set(observed)
    complete = not missing and len(questions) == len(snapshot["questions"])
    if require_complete and not complete:
        raise ValueError(f"Study v2 incomplete: {len(observed)}/{len(expected)} answers, {len(missing)} missing")

    # Reused answers remain factual measurements from the source run. Regrading
    # changes a judgement, never the old answer/history or original paid usage.
    source_rows = read_jsonl(root / "outputs/study_v1/results.jsonl")
    source_lookup = {(r["question_id"], r["method"]): r for r in source_rows}
    from .base import original_snapshot
    original_questions = {q["question_id"]: q for q in original_snapshot(root)["questions"]}
    source_lock_path = root / "data/study_v1/run_lock.json"
    source_lock = read_json(source_lock_path) if source_lock_path.exists() else {}
    source_workers = source_lock.get("workers", source_lock.get("question_workers"))
    parent_lock = read_json(current_lock_path) if current_lock_path.exists() else {}
    execution_concurrency = projection.get("execution_concurrency") if projection else {
        "parent_workers": parent_lock.get("workers"), "fresh_execution_workers": None,
        "m3_rerank_workers_per_question": parent_lock.get("m3_rerank_workers"),
        "different_execution_load": False, "cross_concurrency_speed_winner_claim_allowed": False}
    write_json(out / "execution_concurrency.json", {**execution_concurrency,
        "legacy_original_workers": source_workers, "latency_values_are_actual_question_wall_clock": True,
        "interpretation": "Question wall-clock can vary with execution load. Parent/fresh worker counts may differ; no cross-concurrency speed winner is inferred or latency adjusted."})
    generation_mix = []
    old_question_ids = set(original_questions) & set(references)
    for method in MAIN_METHODS:
        selected = [row for row in rows if row["method"] == method]
        actual_saved = sum(bool(row.get("reused_from_run")) for row in selected)
        old_grades = sum(row.get("old_ai_grade") is not None for row in selected)
        mix = {"method": method, "saved_actual_answers": actual_saved,
               "new_actual_answers": len(selected) - actual_saved, "all_main_answers": len(selected),
               "answers_to_original_questions": sum(row["question_id"] in old_question_ids for row in selected),
               "answers_to_new_questions": sum(row["question_id"] not in old_question_ids for row in selected),
               "expected_all_main_answers": len(questions), "preserved_old_grade_rows": old_grades,
               "current_ai_grade_rows": sum(row.get("ai_grade") is not None for row in selected),
               "current_grades_are_provisional_ai": not calibration_passed,
               "answer_text_unchanged_on_reuse": True,
               "interpretation": "Question origin and actual answer generation are separate dimensions. Counts describe recorded provenance, not an inferred reuse policy. Preserved old grades and current evaluation are separate."}
        generation_mix.append(mix)
    write_json(out / "generation_mix.json", generation_mix)
    pd.DataFrame(generation_mix).to_csv(out / "generation_mix.csv", index=False, encoding="utf-8-sig")
    initial_audits = read_jsonl(data / "audited_original.jsonl")
    initial_by_id = {q["question_id"]: q for q in initial_audits}
    gold_changes = [{"question_id": q["question_id"], "original_category": q["category"],
                     "original_grounding": original_questions[q["question_id"]]["grounding"], "effective_grounding": q["grounding"],
                     "initial_audit_needs_review": bool(initial_by_id.get(q["question_id"], {}).get("reference_audit", {}).get("needs_review")),
                     "reference_answer_changed": q["reference_answer"] != original_questions[q["question_id"]]["reference_answer"],
                     "evidence_facets_changed": q["facets"] != original_questions[q["question_id"]]["facets"],
                     "answerability_repaired": bool(q.get("answerability_overlay")), "scope_confirmed": bool(q.get("reference_scope_confirmation")),
                     "original_reference_answer": original_questions[q["question_id"]]["reference_answer"],
                     "effective_reference_answer": q["reference_answer"], "reference_resolution": q.get("reference_resolution"),
                     "answerability_overlay": q.get("answerability_overlay"), "reference_scope_confirmation": q.get("reference_scope_confirmation")}
                    for q in questions if q["question_id"] in original_questions]
    write_json(out / "gold_audit_changes.json", gold_changes)
    grade_cache_by_trial = {}
    for receipt in (grade_cache_limits or {}).get("rounds", []):
        grade_cache_by_trial.setdefault((receipt["run_id"], receipt["method"], receipt["question_id"]), []).append(receipt)
    m3_cache_by_trial = {}
    for receipt in (m3_cache_limits or {}).get("batches", []):
        m3_cache_by_trial.setdefault((receipt["run_id"], receipt["method"], receipt["question_id"]), []).append(receipt)
    flat, grade_changes, seed_rankings, repetitions = [], [], [], []
    for row in rows:
        q = references[row["question_id"]]
        if row.get("evaluator_version") != EVALUATOR_VERSION:
            raise ValueError("Reporting requires one current blinded evaluator version; stale grades must be re-evaluated")
        if row.get("reused_from_run"):
            original = source_lookup.get((row["question_id"], row["method"]))
            if original is None or row["answer"]["answer"] != original["answer"]["answer"]:
                raise ValueError("Reused answer text differs from the immutable v1 record")
        grade = row.get("ai_grade", {})
        score = grade.get(SCORE)
        if score is not None and (not isinstance(score, (int, float)) or not 0 <= score <= 4):
            raise ValueError("Invalid final correctness/completeness score")
        usage, judge = row.get("usage", {}), row.get("judge_usage", {})
        reused = bool(row.get("reused_from_run"))
        item = {k: row.get(k) for k in ("question_id", "method", "run_id", "conversation_id", "turn_index",
                 "resolved_query", "elapsed_seconds", "estimated_uncached_seconds", "history_tokens", "context_tokens")}
        item["projection_role"] = row.get("projection_provenance", {}).get("role", "active")
        item["analysis_scope"] = "current_main_and_matched_controls"
        cache_receipts = grade_cache_by_trial.get((row["run_id"], row["method"], row["question_id"]), [])
        item["grader_cache_provenance_needs_review"] = bool(cache_receipts)
        item["grader_cache_provenance_rounds"] = _encoded([r["round"] for r in cache_receipts])
        item["grader_cache_original_raw_API_string_unavailable"] = bool(cache_receipts)
        item["grader_cache_provenance_does_not_change_stored_grade_flags"] = True
        m3_receipts = m3_cache_by_trial.get((row["run_id"], row["method"], row["question_id"]), [])
        item["m3_cache_provenance_needs_review"] = bool(m3_receipts)
        item["m3_cache_provenance_batches"] = _encoded([r["cache_key"] for r in m3_receipts])
        item["m3_cache_original_raw_API_string_unavailable"] = bool(m3_receipts)
        item["m3_cache_provenance_does_not_change_saved_judgments_or_scores"] = True
        item["source_kind"] = row.get("projection_provenance", {}).get("source_kind", row.get("generation_source"))
        item["execution_workers"] = source_workers if row.get("reused_from_run") else (
            execution_concurrency["fresh_execution_workers"] if projection and row["run_id"] == projection["repeat_run_id"] else execution_concurrency["parent_workers"])
        item.update(split=q["split"], category=q["category"], grounding=q.get("grounding"),
                    original_category=q["category"], effective_grounding=q.get("grounding"),
                    effective_answerable=q.get("grounding") in {"corpus", "mixed", "history"},
                    answerability_repaired=bool(q.get("answerability_overlay")),
                    scope_confirmed=bool(q.get("reference_scope_confirmation")),
                    effective_expected_behavior=q.get("effective_expected_behavior", q.get("expected_behavior")),
                    evaluator_version=row["evaluator_version"],
                    judge_calibration_passed=calibration_passed, scores_are_provisional_ai=not calibration_passed,
                    group_id=q.get("group_id") or row.get("group_id") or row["question_id"])
        item.update({key: row.get("metrics", {}).get(key) for key in METRICS})
        item.update(grade)
        repetition = answer_repetition_diagnostics(row["answer"]["answer"])
        repetitions.append({"question_id": row["question_id"], "method": row["method"], "run_id": row.get("run_id"),
                            "projection_role": item["projection_role"], "analysis_scope": item["analysis_scope"], "split": q["split"],
                            "main_method": row["method"] in MAIN_METHODS, **repetition})
        needs_review = grade_is_unresolved(row, q)
        retrieval_applicable = q.get("grounding") in {"corpus", "mixed"} and bool(q.get("facets")) and not q.get("reference_audit", {}).get("needs_review")
        if not retrieval_applicable:
            item.update({metric: None for metric in RETRIEVAL_METRICS})
        trace = row.get("trace", {})
        ranking_basis = trace.get("ranking_basis") or ("retriever score rank" if not row["method"].startswith(("M2", "M3")) else "selected context order then remaining candidates")
        replayed_ranking = bool(trace.get("replayed_main_ranking"))
        item.update(question=row["question"], reference_answer=q["reference_answer"], answer=row["answer"]["answer"],
            old_score=(row.get("old_ai_grade") or {}).get(SCORE),
            grade_needs_review=needs_review, grade_rounds=len(row.get("grade_rounds", [])),
            grade_round_details=_encoded(row.get("grade_rounds", [])),
            repetition_heuristic_detected=repetition["detected"],
            repetition_heuristic_fraction=repetition["repeated_prose_fraction"],
            repetition_heuristic_details=_encoded(repetition),
            reused_from_run=row.get("reused_from_run"), timing_source="measured_original_run" if reused else "measured_v2_run",
            source_generation_paid_cost_usd=float(usage.get("paid_cost_usd", 0)),
            current_generation_paid_cost_usd=0.0 if reused else float(usage.get("paid_cost_usd", 0)),
            logical_cost_usd=float(usage.get("logical_cost_usd", 0)),
            judge_paid_cost_usd=float(judge.get("paid_cost_usd", 0)),
            judge_logical_cost_usd=float(judge.get("logical_cost_usd", 0)),
            source_api_calls=int(usage.get("api_calls", 0)),
            current_generation_api_calls=0 if reused else int(usage.get("api_calls", 0)),
            source_cache_hits=int(usage.get("cache_hits", 0)),
            current_generation_cache_hits=0 if reused else int(usage.get("cache_hits", 0)),
            retrieval_applicable=retrieval_applicable, ranking_basis=ranking_basis,
            control_ranking_replayed=replayed_ranking,
            deployment_cost_comparable=not replayed_ranking and row["method"] in MAIN_METHODS,
            cost_interpretation="measured experiment with reused main rerank judgments; excludes original rerank work; not deployment cost" if replayed_ranking else "source/new measured generation cost; logical cost retains cache work",
            history=_encoded(row.get("history_visible", [])),
            memory=_encoded(row.get("memory", [])), citations=_encoded(row["answer"].get("citations", [])),
            history_citations=_encoded(row["answer"].get("history_citations", [])),
            citation_validation_errors=_encoded(row.get("citation_validation_errors", [])),
            human_reviewed=bool(row.get("human_reviewed", False)))
        flat.append(item)
        seed_ids = trace.get("reranked_seeds")
        seed_basis = "B1 seed order without LLM rerank" if row["method"] == "M3_no_rerank" else "M3 raw reranked seeds"
        if seed_ids is None and trace.get("candidate_ranking"):
            seed_ids = [candidate["chunk_id"] for candidate in trace["candidate_ranking"]]
            seed_basis = "M2 raw candidate RRF order"
        for rank, cid in enumerate(seed_ids or [], 1):
            seed_rankings.append({"question_id": row["question_id"], "method": row["method"], "split": q["split"],
                                  "rank": rank, "chunk_id": cid, "basis": seed_basis,
                                  "relevance": trace.get("judgments", {}).get(cid, {}).get("relevance"),
                                  "replayed_main_ranking": replayed_ranking})
        if item["old_score"] is not None:
            grade_changes.append({"question_id": row["question_id"], "method": row["method"], "split": q["split"],
                "group_id": item["group_id"], "old_score": item["old_score"], "new_score": score,
                "score_change": None if score is None else score - item["old_score"],
                "grade_needs_review": needs_review, "answer_changed": False, "source_run_id": row["run_id"],
                "analysis_scope": item["analysis_scope"], "grade_difference_is_generation_gain": False,
                "old_reason": (row.get("old_ai_grade") or {}).get("reason"), "new_reason": grade.get("reason"),
                "grade_rounds": row.get("grade_rounds", [])})
    all_frame = pd.DataFrame(flat)
    legacy_flat = [r for r in flat if r["reused_from_run"]]
    frame = pd.DataFrame(flat)
    if projection:
        legacy_frame = pd.DataFrame(legacy_flat)
        legacy_frame.to_csv(out / "legacy_answers.csv", index=False, encoding="utf-8-sig")
        legacy_frame[legacy_frame.method.isin(MAIN_METHODS)].to_csv(out / "legacy_baseline_answers.csv", index=False, encoding="utf-8-sig")
        legacy_frame[~legacy_frame.method.isin(MAIN_METHODS)].to_csv(out / "legacy_control_answers.csv", index=False, encoding="utf-8-sig")
        _legacy_comparisons(root, out, legacy_flat, rows, source_lookup, references, calibration_passed)
        write_json(out / "final_projection_metadata.json", projection)
    main_frame = frame[frame.method.isin(MAIN_METHODS)]
    main_frame.to_csv(out / "main_answers.csv", index=False, encoding="utf-8-sig")
    frame[~frame.method.isin(MAIN_METHODS)].to_csv(out / "control_answers.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(questions).to_csv(out / "questions.csv", index=False, encoding="utf-8-sig")
    write_json(out / "effective_questions.json", questions)
    write_json(out / "grading_changes.json", grade_changes)
    write_json(out / "repetition_diagnostics.json", repetitions)
    pd.DataFrame(seed_rankings).to_csv(out / "raw_seed_rankings.csv", index=False, encoding="utf-8-sig")
    write_json(out / "retrieval_conventions.json", {
        "B0_M1": "Retrieval score order before context packing",
        "M2": "Selected context order, followed by remaining candidate RRF order",
        "M3": "Selected context order, followed by remaining reranked seeds",
        "raw_seed_view": "raw_seed_rankings.csv preserves independent M2 candidate and M3 seed rankings",
        "applicable_grounding": ["corpus", "mixed"],
        "exclusions": "History-only/unanswerable and unresolved reference conflicts are excluded from retrieval metric means",
        "overlap": "Source units count once; overlapping chunks do not add evidence credit",
        "replayed_control_cost": "Controls reusing main rerank judgments have recorded reuse cost; do not infer deployment savings"})
    pd.DataFrame(grade_changes).drop(columns=["grade_rounds"], errors="ignore").to_csv(
        out / "grading_changes.csv", index=False, encoding="utf-8-sig")

    summaries, score_intervals = [], []
    unresolved_total = sum(r["grade_needs_review"] for r in flat)
    unresolved_gold = sum(bool(q.get("reference_audit", {}).get("needs_review")) for q in questions)
    quality_claim_allowed = bool(exact_grade_cache and exact_m3_cache and complete and projection_verified and not unresolved_total and not unresolved_gold and calibration_passed)
    splits = ["overall"] + sorted({q["split"] for q in questions})
    for split in splits:
        selected = flat if split == "overall" else [r for r in flat if r["split"] == split]
        for method in sorted({r["method"] for r in selected}):
            items = [r for r in selected if r["method"] == method]
            group = pd.DataFrame(items)
            item = {"split": split, "method": method, "questions": len(items),
                    "unresolved_grades": int(group.grade_needs_review.sum()),
                    "repetition_heuristic_count": int(group.repetition_heuristic_detected.sum()),
                    "repetition_heuristic_rate": float(group.repetition_heuristic_detected.mean()),
                    "repetition_heuristic_version": REPETITION_VERSION,
                    "repetition_is_separate_from_ai_score": True,
                    "judge_calibration_passed": calibration_passed,
                    "execution_worker_counts": sorted({r["execution_workers"] for r in items if r["execution_workers"] is not None}),
                    "latency_execution_load_mixed": len({r["execution_workers"] for r in items if r["execution_workers"] is not None}) > 1,
                    "cross_concurrency_speed_winner_claim_allowed": False,
                    "reused_answers": int(group.reused_from_run.notna().sum()),
                    "new_answers": int(group.reused_from_run.isna().sum()),
                    "ranking_replayed_controls": int(group.control_ranking_replayed.sum()),
                    "deployment_cost_comparable": bool(group.deployment_cost_comparable.all()),
                    "timing_source": "mixed_original_and_v2_measurements" if group.reused_from_run.notna().any() and group.reused_from_run.isna().any()
                                     else ("measured_original_run" if group.reused_from_run.notna().all() else "measured_v2_run")}
            for field in ["elapsed_seconds", "estimated_uncached_seconds"]:
                numbers = pd.to_numeric(group[field], errors="coerce").dropna()
                label = "latency" if field == "elapsed_seconds" else "estimated_uncached"
                for quantile, percentile in ((.5, 50), (.95, 95)):
                    item[f"{label}_p{percentile}_seconds"] = float(numbers.quantile(quantile)) if len(numbers) else None
            for field in ["source_generation_paid_cost_usd", "current_generation_paid_cost_usd", "logical_cost_usd",
                          "judge_paid_cost_usd", "judge_logical_cost_usd", "source_api_calls", "current_generation_api_calls", "source_cache_hits", "current_generation_cache_hits"]:
                item[field] = float(group[field].sum())
            for metric in METRICS:
                column = group[metric].where(~group.grade_needs_review) if metric in GRADE_METRICS else group[metric]
                valid = pd.to_numeric(column, errors="coerce").dropna()
                item[metric] = float(valid.mean()) if len(valid) else None
                item[metric + "_n"] = len(valid)
                if metric in GRADE_METRICS and not calibration_passed:
                    item["provisional_ai_" + metric] = item[metric]
                    item[metric] = None
            raw_scores = pd.to_numeric(group[SCORE], errors="coerce").dropna()
            item["provisional_score_mean"] = float(raw_scores.mean()) if len(raw_scores) else None
            item["resolved_only_score_mean"] = item[SCORE]
            # A final mean over 200 questions cannot be replaced by a mean over
            # the easier resolved subset. Keep the raw value diagnostic only.
            all_scope_grades_resolved = item[SCORE + "_n"] == len(items)
            final_scope_valid = all_scope_grades_resolved and calibration_passed and projection_verified and exact_grade_cache and exact_m3_cache
            if not final_scope_valid:
                item[SCORE] = None
            trusted_items = [r for r in items if not r["grade_needs_review"]]
            interval = clustered_interval(trusted_items)
            provisional_interval = clustered_interval(items)
            item.update(provisional_score_ci95_low=provisional_interval["ci95_low"],
                        provisional_score_ci95_high=provisional_interval["ci95_high"])
            if not final_scope_valid:
                interval.update(mean=None, ci95_low=None, ci95_high=None)
            item.update(score_ci95_low=interval["ci95_low"], score_ci95_high=interval["ci95_high"],
                        score_ci_groups=interval["groups"], bootstrap_resamples=BOOTSTRAP_SAMPLES,
                        score_state=(calibration["state"] + "_provisional_ai_only" if not calibration_passed else
                                     ("provenance_verification_pending" if not projection_verified else
                                      ("final_all_scope_questions" if all_scope_grades_resolved else "unresolved_grades_final_mean_masked"))),
                        meets_mean_3_3=None if not quality_claim_allowed or not final_scope_valid else bool(item[SCORE] >= TARGET_SCORE),
                        quality_claim_allowed=quality_claim_allowed)
            summaries.append(item)
            score_intervals.append({"split": split, "method": method, "metric": SCORE, **interval,
                                    "quality_claim_allowed": item["quality_claim_allowed"],
                                    "provisional_ai_interval": provisional_interval, "judge_calibration_passed": calibration_passed})
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    write_json(out / "summary.json", _json_safe(summaries))
    write_json(out / "score_intervals.json", score_intervals)
    valid_frame = frame.copy()
    frame.groupby(["split", "method", "original_category", "effective_grounding", "answerability_repaired"], dropna=False)[METRICS].agg(["mean", "count"]).to_csv(
        out / "by_category_provisional_ai.csv", encoding="utf-8-sig")
    valid_frame.loc[valid_frame.grade_needs_review, GRADE_METRICS] = None
    if not calibration_passed or not projection_verified or not exact_grade_cache or not exact_m3_cache:
        valid_frame[GRADE_METRICS] = None
    valid_frame.groupby(["split", "method", "original_category", "effective_grounding", "answerability_repaired"], dropna=False)[METRICS].agg(["mean", "count"]).to_csv(
        out / "by_category.csv", encoding="utf-8-sig")
    comparisons = []
    for split in splits:
        scope = flat if split == "overall" else [r for r in flat if r["split"] == split]
        pairs = list(combinations(MAIN_METHODS, 2))
        if split == "dev":
            for control in sorted({r["method"] for r in scope if r["method"] not in MAIN_METHODS}):
                baseline = control.split("_")[0]
                if baseline in MAIN_METHODS:
                    pairs.append((baseline, control))
        for method, baseline in pairs:
            a, b = ([r for r in scope if r["method"] == m] for m in (method, baseline))
            shared = {r["question_id"] for r in a} & {r["question_id"] for r in b}
            if not shared:
                continue
            a, b = [r for r in a if r["question_id"] in shared], [r for r in b if r["question_id"] in shared]
            if any(r[SCORE] is None for r in a + b):
                continue
            unresolved = sum(r["grade_needs_review"] for r in a + b)
            ci = paired_interval(a, b)
            if unresolved or not calibration_passed or not projection_verified or not exact_grade_cache or not exact_m3_cache:
                ci.update(provisional_difference=ci["difference"], provisional_ci95_low=ci["ci95_low"],
                          provisional_ci95_high=ci["ci95_high"], difference=None, ci95_low=None, ci95_high=None)
            comparisons.append({"split": split, "method": method, "baseline": baseline, "metric": SCORE,
                                "unresolved_grades": unresolved, "quality_claim_allowed": quality_claim_allowed,
                                "judge_calibration_passed": calibration_passed, **ci})
    write_json(out / "comparisons.json", comparisons)

    ledger = open_store(root).ledger("preparation-v1")
    cost_rows = [{"stage": _stage(r["phase"]), "phase": r["phase"], "status": r["status"], "cost_usd": float(r["cost"])} for r in ledger]
    cost_frame = pd.DataFrame(cost_rows)
    cost_by_phase = cost_frame.groupby(["stage", "phase", "status"]).agg(calls=("cost_usd", "size"), cost_usd=("cost_usd", "sum"))
    cost_by_phase.to_csv(out / "cost_by_phase.csv", encoding="utf-8-sig")
    stages = [{"stage": stage, "confirmed_usd": float(g[g.status == "ok"].cost_usd.sum()),
               "unconfirmed_reserved_usd": float(g[g.status != "ok"].cost_usd.sum())}
              for stage, g in cost_frame.groupby("stage")]
    costs = {"batch": "preparation-v1", "completed_cost_usd": sum(r["cost_usd"] for r in cost_rows if r["status"] == "ok"),
             "retained_reservations_usd": sum(r["cost_usd"] for r in cost_rows if r["status"] != "ok"),
             "current_v2_confirmed_cost_usd": sum(r["cost_usd"] for r in cost_rows if r["status"] == "ok" and r["phase"].startswith(("v2_", "study_v2_"))),
             "stages": stages, "source_reuse_has_original_logical_cost": True,
             "includes_all_batch_preparation_and_prior_pilots": True,
             "includes_discarded_development_calls": True,
             "discarded_development_generation_known_paid_usd": revisions["known_saved_generation_paid_usd"],
             "discarded_development_cost_is_already_in_ledger_not_added_again": True,
             "discarded_development_cost_interpretation": revisions["cost_interpretation"],
             "source_usage_paid_cost_label": "Previously measured source expense; not billed again for reuse",
             "current_generation_paid_cost_label": "New v2 generation calls only; grading listed separately"}
    event_usage = _recorded_event_usage(rows)
    pd.DataFrame(event_usage).to_csv(out / "api_usage_by_phase.csv", index=False, encoding="utf-8-sig")
    costs["answer_and_grading_event_usage_by_phase"] = event_usage
    costs["generation_source_runs"] = [{"run_id": run_id,
        "main_and_matched_control_rows": sum(r["run_id"] == run_id for r in rows),
        "legacy_rows": sum(r["run_id"] == run_id for r in legacy_rows),
        "new_generation_paid_usd": sum(float(r.get("usage", {}).get("paid_cost_usd", 0)) for r in rows if r["run_id"] == run_id and not r.get("reused_from_run")),
        "historical_generation_paid_usd_not_billed_again": sum(float(r.get("usage", {}).get("paid_cost_usd", 0)) for r in rows if r["run_id"] == run_id and r.get("reused_from_run")),
        "logical_generation_usd": sum(float(r.get("usage", {}).get("logical_cost_usd", 0)) for r in rows if r["run_id"] == run_id)}
        for run_id in sorted({r["run_id"] for r in rows if r.get("run_id")})]
    costs["source_and_current_generation_cost_columns_are_overlapping_views_not_additive"] = True
    costs["event_usage_scope"] = "Selected1042 source/new generation and grading events only; duplicate legacy views excluded; cumulative ledger includes preparation/audit/authoring and abandoned extra old150 repeats"
    costs["excluded_extra_repeat_count"] = projection.get("excluded_extra_repeat_count", 0) if projection else 0
    costs["excluded_extra_repeat_costs_already_in_ledger_not_added_again"] = True
    costs["excluded_extra_repeat_known_generation_paid_usd"] = projection.get("excluded_extra_repeat_known_generation_paid_usd", 0) if projection else 0
    costs["excluded_extra_repeat_known_grading_paid_usd"] = projection.get("excluded_extra_repeat_known_grading_paid_usd", 0) if projection else 0
    costs["excluded_extra_repeat_cost_interpretation"] = projection.get("excluded_extra_repeat_cost_interpretation") if projection else None
    write_json(out / "cost_summary.json", costs)

    decision = {"status": ("complete_ai_evaluated" if quality_claim_allowed else
                           ("complete_ai_calibration_failed" if complete and not calibration_passed else "incomplete_or_grading_review_pending")),
                "complete": complete, "main_answers": len(main_frame), "expected_main_answers": len(expected_main),
                "control_answers": len(rows) - len(main_frame), "expected_control_answers": len(expected_controls),
                "question_count": len(questions), "split_counts": dict(Counter(q["split"] for q in questions)),
                "unresolved_grades": unresolved_total, "unresolved_references": unresolved_gold, "primary_scope": "overall", "primary_mean_target": TARGET_SCORE,
                "quality_claim_allowed": quality_claim_allowed, "human_reviewed": False,
                "score_summary_masks_unresolved_grades": True,
                "current_generation_run_id": current_run_id,
                "final_projection_version": projection["version"] if projection else None,
                "new50_source_curation": projection.get("new50_source_curation") if projection else None,
                "serialization_extension": projection.get("serialization_extension") if projection else None,
                "format_only_decoded_selected_answers": projection.get("format_only_decoded_selected_answers", 0) if projection else 0,
                "literal_C0_answer_characters_preserved": True,
                "dataset_provenance_verified": projection_verified,
                "dataset_provenance_status": proof.get("status") if projection else None,
                "exact_grade_cache_provenance_complete": exact_grade_cache,
                "grade_cache_provenance_limitations": grade_cache_limits,
                "exact_m3_cache_provenance_complete": exact_m3_cache,
                "m3_cache_provenance_limitations": m3_cache_limits,
                "execution_concurrency": execution_concurrency,
                "cross_concurrency_speed_winner_claim_allowed": False,
                "fresh_generation_run_id": projection["repeat_run_id"] if projection else None,
                "legacy_baseline_answers": sum(r["method"] in MAIN_METHODS for r in legacy_rows),
                "legacy_control_answers": sum(r["method"] not in MAIN_METHODS for r in legacy_rows),
                "legacy_controls_paired_only_with_legacy_baselines": bool(projection),
                "source_generation_runs": sorted({r["run_id"] for r in rows if r.get("run_id")}),
                "main_answer_generation_mix": generation_mix,
                "archived_development_new_answers_excluded": revisions["archived_new_answers_excluded"],
                "judge_calibration_passed": calibration_passed, "calibration_state": calibration["state"],
                "calibration_failed_diagnostics": calibration.get("failed_diagnostics", []),
                "scores_are_provisional_ai": not calibration_passed,
                "evaluator_version": EVALUATOR_VERSION,
                "answerability_repairs": sum(bool(q.get("answerability_overlay")) for q in questions),
                "scope_confirmations": sum(bool(q.get("reference_scope_confirmation")) for q in questions),
                "initial_flagged_gold_questions": sum(g["initial_audit_needs_review"] for g in gold_changes),
                "original_reference_answers_changed": sum(g["reference_answer_changed"] for g in gold_changes),
                "original_evidence_facets_changed": sum(g["evidence_facets_changed"] for g in gold_changes),
                "method": None, "automatic_web_selection": False, "decision_status": "awaiting_user_choice",
                "grading_change_is_not_method_gain": True, "bootstrap_seed": BOOTSTRAP_SEED,
                "repetition_diagnostic": {"version": REPETITION_VERSION, "heuristic": True, "changes_ai_score": False,
                    "main_by_method": [{"method": s["method"], "answers": s["questions"], "detected": s["repetition_heuristic_count"],
                                        "rate": s["repetition_heuristic_rate"]}
                                       for s in summaries if s["split"] == "overall" and s["method"] in MAIN_METHODS]},
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "methods_meeting_primary_target": [s["method"] for s in summaries if s["split"] == "overall" and s["method"] in MAIN_METHODS and s["meets_mean_3_3"]]}
    write_json(out / "recommendation.json", decision)
    provenance = {"verification_available": False, "inherited_answer_cache_limitations": [],
                  "source_saved_answers_remain_authoritative": True}
    for filename in ("final_projection/verification.json", "final_verification.json", "pilot_verification.json"):
        source_path = out / filename
        if source_path.exists():
            source_verification = read_json(source_path)
            if source_verification.get("status") in {"passed", "passed_structural_with_provenance_limitations"} and "inherited_answer_cache_limitations" in source_verification:
                provenance.update(verification_available=True, source_verification=filename,
                    inherited_answer_cache_limitations=source_verification["inherited_answer_cache_limitations"],
                    inherited_main_answer_cache_mismatches=source_verification.get("inherited_main_answer_cache_mismatches", 0),
                    inherited_control_answer_cache_mismatches=source_verification.get("inherited_control_answer_cache_mismatches", 0))
                break
    provenance["grader_cache_provenance_limitations"] = grade_cache_limits
    provenance["grader_cache_loss_separate_from_historical_answer_cache_mismatch"] = True
    provenance["m3_cache_provenance_limitations"] = m3_cache_limits
    provenance["m3_cache_loss_separate_from_grader_or_answer_cache_mismatch"] = True
    write_json(out / "provenance_limitations.json", provenance)
    profiles = {
        "B0": {"advantages": ["ค้นด้วย cosine และดูแลระบบง่าย", "เป็น baseline สำหรับคะแนน ต้นทุน และเวลา"],
               "limitations": ["อาจจับแนวคิดใกล้เคียงแต่ผิดสูตรหรือศัพท์", "ไม่จัดหลักฐานตามประเด็นโดยตรง"]},
        "M1": {"advantages": ["เพิ่มน้ำหนักศัพท์และสัญลักษณ์ที่ตรวจแล้ว", "ตรวจน้ำหนัก BM25 และ term coverage ย้อนกลับได้"],
               "limitations": ["ต้องดูแลบัญชีศัพท์", "คำพ้องและศัพท์ที่ไม่มีในบัญชีอาจลดประโยชน์"]},
        "M2": {"advantages": ["เลือกหลักฐานให้ครอบคลุมประเด็น", "เชื่อมสูตร ตาราง และบริบทประกอบภายใต้งบเดียวกัน"],
               "limitations": ["แยกคำถามและประเมินหลักฐานเพิ่ม API calls", "AI coverage และ greedy selection ยังอาจคลาดเคลื่อน"]},
        "M3": {"advantages": ["ให้โมเดลจัดอันดับ candidate จาก B1 ตามคำถาม", "แยกผล rerank ด้วยตัวควบคุมที่ใช้ seed เดียวกัน"],
               "limitations": ["มีค่า API และเวลาจัดอันดับเพิ่ม", "ผลขึ้นกับ candidate และอาจจัดอันดับผิด"]}}
    for method, profile in profiles.items():
        profile["overall_metrics"] = next((s for s in summaries if s["split"] == "overall" and s["method"] == method), None)
        profile["test_metrics"] = next((s for s in summaries if s["split"] == "test" and s["method"] == method), None)
        profile["interpretation"] = "พิจารณาผลจริงและคำตอบประกอบ ข้อดีด้านการออกแบบไม่รับประกันคะแนนสูงขึ้น"
    write_json(out / "method_profiles.json", _json_safe(profiles))
    low_rows = sorted([r for r in rows if r["method"] in MAIN_METHODS],
                      key=lambda r: ((r.get("ai_grade") or {}).get(SCORE, -1), -(r.get("ai_grade") or {}).get("unsupported_claims", 0)))[:20]
    write_json(out / "error_examples.json", [{"question_id": r["question_id"], "method": r["method"],
        "question": r["question"], "reference": references[r["question_id"]], "answer": r["answer"],
        "evaluation": r.get("ai_grade"), "old_evaluation": r.get("old_ai_grade"), "grade_needs_review": r.get("grade_needs_review", False),
        "context": r.get("context"), "history": r.get("history_visible"), "grade_rounds": r.get("grade_rounds", [])} for r in low_rows])
    plot(out, summaries)
    if not calibration_passed:
        plot(out, summaries, provisional=True)
    changed_scores = sum(g["score_change"] not in (0, None) for g in grade_changes)
    text = ["# ผลทดลอง RAG study v2", "",
            ("ข้อจำกัดสำคัญ: grader ไม่ผ่านการตรวจโจทย์ dev ที่ทราบว่าคำตอบผิด/ไม่ครบ จึงแสดงคะแนนเฉลี่ยและ CI เฉพาะ provisional AI ไม่สรุปว่าถึง 3.3 หรือวิธีใดชนะ ดู calibration_diagnostics.json; คะแนนดิบทุกข้อคงเดิม"
             if not calibration_passed else "Grader ผ่านชุด diagnostic ใน dev; คะแนน AI ยังต้องใช้การตรวจของมนุษย์ประกอบ"), "",
            f"ชุดคำถาม {len(questions)} ข้อ คำตอบหลัก {len(main_frame)}/{len(expected_main)} ตัวควบคุม {len(rows)-len(main_frame)}/{len(expected_controls)}",
            f"ชุดย่อย: {decision['split_counts']} คะแนนเฉลี่ยรวมทุกข้อเป้าหมาย {TARGET_SCORE}/4",
            f"รายการประเมินที่ต้องตรวจต่อ {unresolved_total} รายการ สถานะผลครบ {complete}", "",
            ("คำตอบหลัก800=saved450 B0/M1/M2คำถามเดิม150 + parent M3เดิม150 + freshใหม่50ทั้ง4วิธี200; controls174จับคู่ saved450ที่อยู่ในผลหลัก และ M3controls68จับคู่ parent M3เดิม150"
             if projection else "ใช้คำตอบจริงจาก B0/M1/M2 รอบเดิมโดยเก็บคำตอบและประวัติไว้เหมือนเดิม คะแนนเก่าและการประเมินใหม่แสดงแยกกัน"),
            f"คำตอบเดิมที่คะแนนเปลี่ยน {changed_scores}/{len(grade_changes)} รายการ การเปลี่ยนเกณฑ์/เฉลยไม่ใช่ผลเพิ่มคุณภาพของ M3",
            "เปรียบเทียบวิธีด้วยคะแนน final v2 ชุดเดียวกัน และ paired cluster bootstrap 5,000 รอบ seed 20261004",
            "รายงานช่วงความเชื่อมั่นคะแนนเฉลี่ยและผลต่างแยก overall/dev/test/new50 ถ้า grading ยังไม่ยุติจะไม่อ้างว่าวิธีใดชนะด้านคุณภาพ",
            "เมื่อมี grade/reference conflict ค่าเฉลี่ย final และ CI ของชุดที่เกี่ยวข้องเว้นว่าง เก็บค่า provisional และคะแนนรายข้อไว้ตรวจ ไม่แทนค่าเฉลี่ย 200 ข้อด้วยค่าเฉลี่ยเฉพาะข้อที่ยุติแล้ว",
            "Recall/nDCG ของ M2/M3 นับตามลำดับ context ที่เลือกแล้ว ตาม convention ที่บันทึกไว้ มี raw seed rankings แยกดูได้ ไม่ถือเป็นคะแนน reranker บน seed โดยตรง",
            "ตัวควบคุมที่ replay คะแนน rerank ใช้ต้นทุนตามที่วัดจริงโดย reuse จึงไม่ใช้ต้นทุนนั้นสรุปว่าจะถูกกว่าเมื่อนำไป deploy",
            "ต้นทุน logical ของคำตอบ reuse ยังเป็นต้นทุนเดิม ค่าใช้จ่ายใหม่ของ v2 แสดงจาก ledger แยกเตรียมข้อมูล สร้างคำถาม audit rerank ตอบ และประเมิน",
            "Fresh answer/rerank แยก namespace ตาม run และวิธี จึงไม่ใช้คำตอบเดิมจาก cache ต่างวิธี; grader ใช้ rubric เดิมและอาจ reuse cache เมื่อ blinded inputตรงกันทุกตัว เก็บ cache hitและต้นทุน logicalตามจริง ไม่ถือเป็นการประเมินใหม่ด้วย APIทุกครั้ง",
            "เวลา p50/p95 เป็นเวลาที่วัดจริงเมื่อสร้างคำตอบนั้น โดยติดป้ายรอบเดิม/รอบใหม่ ค่าประมาณ uncached แสดงแยกจากเวลาวัดจริง", "",
            (f"Concurrency ที่บันทึก: parent {execution_concurrency['parent_workers']} workers / fresh {execution_concurrency['fresh_execution_workers']} workers, M3 rerank {execution_concurrency['m3_rerank_workers_per_question']} workersต่อคำถาม เวลาอาจได้รับผลจาก loadต่างกัน จึงไม่อ้าง speed winnerจากรอบที่ concurrencyต่างกัน ไม่ปรับเวลาให้เหมือนกันย้อนหลัง" if projection else "เวลาอ้างรอบสร้างจริงตาม metadata ไม่ใช้ประมาณ request รวมเป็น wall clock"), "",
            "ข้อความซ้ำแสดงแยกจากคะแนนความถูกต้อง 0–4: heuristic ตรวจข้อความร้อยแก้วซ้ำตรงกันอย่างน้อย 160 อักขระหลัง normalize ตัดสูตร LaTeX/code/citation ออก ไม่ตรวจการพูดซ้ำด้วยถ้อยคำต่างกัน ไม่หักคะแนน AI และต้องดูบริบทก่อนตัดสินว่าซ้ำโดยไม่จำเป็น", "",
            "ผู้ใช้เลือกวิธีสำหรับเว็บเอง ไม่มีการเลือกหรือเผยแพร่ระบบเว็บอัตโนมัติ",
            "ข้อจำกัด: เฉลยและคะแนนใช้ AI อาจมีอคติร่วมกัน gold evidence อาจไม่ครอบคลุมหลักฐานที่ถูกต้องทุกทาง; corpus ยอมรับแบบรวมและยังเก็บประวัติคำเตือน OCR",
            "อ้างข้อเท็จจริงเฉพาะ PDF 10 เล่ม ข้อมูล memory อ้างประวัติผู้ใช้แบบระบุเทิร์น ไม่มีแหล่งภายนอกเติมเฉลย", ""]
    text.extend(["Diagnostic dev ที่ไม่ผ่าน: " + _encoded(d) for d in calibration.get("failed_diagnostics", [])])
    for revision in revisions["revisions"]:
        text.append(f"รอบ dev ที่เก็บไว้: {revision['revision']} — {revision.get('reason', '')}; archived raw {revision['old_raw_trials']} รายการ รวมคำตอบเดิม {revision['archived_reused_original_answers']} และคำตอบใหม่ {revision['archived_new_answers']} ซึ่งไม่นับในผลรอบปัจจุบัน; heldout_opened={revision.get('heldout_opened')}, ไม่แก้คะแนนหรือเฉลย; รายละเอียด development_revisions.json")
    if revisions["revisions"]:
        text.append(f"ต้นทุน generation ที่ตรวจได้จากคำตอบ dev ที่เก็บไว้ ${revisions['known_saved_generation_paid_usd']:.6f} เป็นส่วนหนึ่งของ ledger อยู่แล้ว ไม่บวกซ้ำ และเป็นเพียงขอบล่างของ overhead เพราะ request ที่ถูกปฏิเสธ/ไม่จบอาจไม่มีคำตอบบันทึก; ผลเปรียบเทียบรายวิธีใช้เฉพาะ current generation lock")
    if projection and projection.get("new50_source_curation"):
        curation = projection["new50_source_curation"]
        text.append("New50 source-only curation: " + _encoded(curation["counts"]) + "; known findings21แก้เฉพาะจุดและ n026เป็น optional clarificationที่คงคำถามเดิม ไม่มี human review หรือ blanket semantic certification; source manifest: " + curation["path"])
    text.extend(["", "| วิธี | คำถามเดิม | คำถามใหม่ | คำตอบจริงเดิมที่เก็บไว้ | คำตอบจริงสร้างใหม่ | รวมคำตอบหลัก | คะแนนเดิมแยกไว้ | ประเมิน AI รอบปัจจุบัน |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    text.extend(f"| {mix['method']} | {mix['answers_to_original_questions']} | {mix['answers_to_new_questions']} | {mix['saved_actual_answers']} | {mix['new_actual_answers']} | {mix['all_main_answers']} | {mix['preserved_old_grade_rows']} | {mix['current_ai_grade_rows']} |" for mix in generation_mix)
    text.append("Saved450 อยู่ในผลหลัก800 ร่วมกับ M3เดิม150 และใหม่200; old/current grades624เปรียบเทียบคำตอบเดิมเดียวกัน รวม controls174 ไม่ถือ grading change เป็น M3gain คำตอบ fresh old150ที่รันเกินถูกเก็บแยกและไม่นับผลหลัก/controls/gradecomparison แต่ต้นทุนอยู่ใน ledgerทั้งหมด")
    if grade_cache_limits:
        text.append(f"ข้อจำกัด grader cacheจริง: {grade_cache_limits['affected_round_count']} rounds / {grade_cache_limits['affected_trial_count']} คำตอบ ({grade_cache_limits['affected_main_trial_count']}main, {grade_cache_limits['affected_control_trial_count']}controls) cachekeyเดียวถูกทับจาก APIพร้อมกัน raw responseเดิมเรียกคืนไม่ได้ ตรวจ saved PG typed wire/schema/catalog/canonical/medianและ request/ledger แทนเฉพาะ roundsที่มีใบตรวจ ไม่เปลี่ยนคะแนน/flag/คำตอบ ไม่อ้างว่า cacheปัจจุบันตรงกับraw graderเดิม รายละเอียด grade_cache_provenance_limitations.json")
    if m3_cache_limits:
        text.append(f"ข้อจำกัด M3 rerank cacheจริง: {m3_cache_limits['affected_batch_count']} batches / {m3_cache_limits['affected_trial_count']} คำตอบ ({m3_cache_limits['affected_main_trial_count']}main, {m3_cache_limits['affected_control_trial_count']}controls) raw responseเดิมเรียกคืนไม่ได้ current cacheมี relevanceต่างใน {m3_cache_limits['current_cache_batches_with_relevance_differences']} batches ใช้ saved PG typed batch และ request/schema/span catalog/ledger ตรวจเฉพาะ batchesที่มีใบตรวจ คง relevance/judgments/ranking/คำตอบ/คะแนนเดิมทั้งหมด ไม่อ้างว่า current cacheตรงกับ raw rerankerเดิม รายละเอียด m3_cache_provenance_limitations.json")
    if projection and projection.get("serialization_extension"):
        text.append(f"Format-only decoder มีใบตรวจ {projection.get('format_only_decoded_selected_answers', 0)} คำตอบ: ยอมรับ literal C0ภายในJSON stringโดยไม่แทน/ลบอักขระ รวม LaTeXที่เสียจากprovider ยังคง schema/citation validatorเดิม ไม่แก้ความหมาย/คะแนน Excelแสดงอักขระที่XMLไม่รองรับเป็น escapeแต่raw JSONคงเดิม")
    text.append("Checks ของ grader แยก book truth (supporting_span_ids), หลักฐานที่คำตอบเห็นจริง (visible_support_span_ids/visible_support_status) และหลักฐานที่อ้างจริง (citation_span_ids/cited_source_ids/citation_status); obligation และ claim lists เก็บครบรายรอบ ไม่แก้คะแนนตามชื่อวิธี")
    text.extend([f"ประเมินด้วย rubric {EVALUATOR_VERSION} เก็บคะแนนและเหตุผลเดิมแยกจาก final v2",
                 f"Audit แรกติดธง {decision['initial_flagged_gold_questions']} ข้อ; แก้เฉลยเดิม {decision['original_reference_answers_changed']} ข้อ และแก้ facet/evidence {decision['original_evidence_facets_changed']} ข้อ มีรายละเอียดก่อน/หลังแยกใน gold_audit_changes.json",
                 f"แก้ answerability โดยมีหลักฐาน {decision['answerability_repairs']} ข้อ และยืนยันขอบเขตคำถาม {decision['scope_confirmations']} ข้อ; ประเภทเดิมยังคงเดิม วิเคราะห์ร่วมกับ effective grounding ไม่ถือคำถามที่ซ่อมแล้วว่ายังตอบไม่ได้"])
    if provenance["verification_available"]:
        text.append(f"ข้อจำกัด API cache รอบเดิม: main mismatch {provenance['inherited_main_answer_cache_mismatches']}, control mismatch {provenance['inherited_control_answer_cache_mismatches']}; คำตอบที่บันทึกและตรงกับ PostgreSQL เป็นหลักอ้างอิง ไม่แก้คำตอบเดิมตาม cache")
        for limitation in provenance["inherited_answer_cache_limitations"]:
            text.append("รายละเอียด inherited cache: " + _encoded(limitation))
    for s in summaries:
        if s["split"] == "overall" and s["method"] in MAIN_METHODS:
            formatted = lambda value: "n.a." if value is None else f"{value:.3f}"
            text.append(f"- {s['method']}: mean final={formatted(s[SCORE])}, CI95%=[{formatted(s['score_ci95_low'])}, {formatted(s['score_ci95_high'])}], provisional AI mean={formatted(s['provisional_score_mean'])}, provisional AI CI95%=[{formatted(s['provisional_score_ci95_low'])}, {formatted(s['provisional_score_ci95_high'])}], n={s['questions']}, unresolved={s['unresolved_grades']}; ข้อความซ้ำ heuristic {s['repetition_heuristic_count']}/{s['questions']} ({s['repetition_heuristic_rate']:.1%}) แยกจากคะแนน")
    (out / "report.md").write_text("\n".join(text), encoding="utf-8")
    return decision


def plot(out, summaries, *, provisional=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    items = [s for s in summaries if s["split"] == "overall" and s["method"] in MAIN_METHODS]
    if not items:
        return
    by_method = {s["method"]: s for s in items}
    selected = [by_method[m] for m in MAIN_METHODS if m in by_method]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    positions = np.arange(len(selected))
    labels = [s["method"] for s in selected]
    colors = ["#64748b", "#0891b2", "#8b5cf6", "#e87912"][:len(selected)]
    score_metric = "provisional_score_mean" if provisional else SCORE
    for axis, metric, title in zip(axes, [score_metric, "logical_cost_usd", "latency_p50_seconds"],
                                   ["Provisional AI mean (unvalidated judge)" if provisional else "Final quality mean (0–4)",
                                    "Logical generation cost (USD)", "Measured source/run p50 (seconds)"]):
        axis.bar(positions, [np.nan if s[metric] is None else s[metric] for s in selected], color=colors)
        axis.set_xticks(positions, labels)
        axis.set_xlim(-.5, len(selected) - .5)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=.2)
        for position, result in enumerate(selected):
            if result[metric] is None:
                axis.text(position, .1, "withheld", ha="center", transform=axis.get_xaxis_transform(), fontsize=9)
    if not provisional:
        axes[0].axhline(TARGET_SCORE, color="#b91c1c", linestyle="--", linewidth=1)
    axes[0].set_ylim(0, 4)
    calibration_failed = any(not s.get("judge_calibration_passed") for s in selected)
    fig.suptitle("Judge failed dev calibration: provisional AI scores, no quality/winner claim" if calibration_failed
                 else "Thai textbook RAG study v2 — overall AI evaluation", color="#991B1B" if calibration_failed else "#1E293B")
    fig.subplots_adjust(left=.055, right=.99, bottom=.13, top=.78, wspace=.30)
    fig.savefig(out / ("comparison_provisional_ai.png" if provisional else "comparison.png"), dpi=180)
    plt.close(fig)
