"""Exercise report calibration/review gates offline, preserving raw scores."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import read_json, write_json, write_jsonl
from raglab.study_v2.grading import EVALUATOR_VERSION
from raglab.study_v2.report import discarded_development_revisions, grade_is_unresolved, summarize


def fixture(root, *, calibration_passed, review_flag=False):
    q = {"question_id": "dev-case", "split": "dev", "category": "formula", "grounding": "corpus",
         "question": "State the formula and conditions", "reference_answer": "Correct formula and conditions",
         "expected_behavior": "State both parts", "group_id": "source-cluster",
         "facets": [{"description": "formula and conditions", "evidence": [{"unit_id": "u", "quotes": ["literal formula"]}]}]}
    grade = {"correctness_completeness_0_4": 4, "citation_support_fraction": 1.0, "unsupported_claims": 0,
             "history_accuracy": None, "insufficient_response_correct": None, "reason": "Raw judge score is retained"}
    saved = []
    for method in ["B0", "M1", "M2", "M3"]:
        saved.append({"question_id": q["question_id"], "method": method, "split": q["split"],
                      "question": q["question"], "answer": {"answer": "Formula is omitted but judge still assigned four", "citations": []},
                      "evaluator_version": EVALUATOR_VERSION, "ai_grade": deepcopy(grade), "grade_needs_review": False,
                      "grade_rounds": [{"round": "request_first", "grade": {**grade, "needs_review": False}},
                                       {"round": "evidence_first", "grade": {**grade, "needs_review": review_flag}}],
                      "usage": {"api_calls": 1, "paid_cost_usd": .01, "logical_cost_usd": .01},
                      "metrics": {"recall@5": 1., "recall@10": 1., "ndcg@5": 1., "ndcg@10": 1.,
                                  "context_facet_coverage": 1., "context_evidence_recall": 1., "context_complete_evidence": 1.},
                      "elapsed_seconds": 1., "estimated_uncached_seconds": 1., "conversation_id": None, "turn_index": 1})
    out = root / "outputs/study_v2"
    write_jsonl(out / "results.jsonl", saved)
    if calibration_passed is not None:
        directory = out / "calibration" / EVALUATOR_VERSION
        write_json(directory / "summary.json", {"evaluator_version": EVALUATOR_VERSION, "passed": calibration_passed,
                                                "diagnostic_count": 1, "not_main_answers": True})
        write_json(directory / "known_dev_error.json", {"label": "known_dev_error", "question_id": q["question_id"],
                   "expectation": "below_complete", "actual_candidate": saved[0]["answer"], "passed": calibration_passed,
                   "diagnostic_only": True, "included_in_main_results": False,
                   "grade": {"evaluator_version": EVALUATOR_VERSION, "grade": grade, "needs_review": False}})
    snapshot = {"questions": [q], "control_schedule": []}
    class OfflineStore:
        def ledger(self, batch):
            return [{"phase": "v2_answer", "status": "ok", "cost": .04}]
    before = (out / "results.jsonl").read_bytes()
    with patch("raglab.study_v2.base.load_snapshot", return_value=snapshot), \
         patch("raglab.study_v2.base.load_effective_cases", return_value=[q]), \
         patch("raglab.study_v2.base.original_snapshot", return_value={"questions": []}), \
         patch("raglab.study_v2.report.open_store", return_value=OfflineStore()), \
         patch("raglab.study_v2.report.plot"):
        decision = summarize(root)
    assert before == (out / "results.jsonl").read_bytes(), "Reporting changed raw scores/answers"
    blocked = calibration_passed is not True or review_flag
    assert decision["quality_claim_allowed"] is (not blocked)
    assert decision["method"] is None and not decision["automatic_web_selection"]
    summaries = read_json(out / "summary.json")
    pairs = read_json(out / "comparisons.json")
    for summary in summaries:
        assert summary["provisional_score_mean"] == 4.
        if blocked:
            assert summary["correctness_completeness_0_4"] is None
            assert summary["score_ci95_low"] is None and summary["score_ci95_high"] is None
            assert summary["meets_mean_3_3"] is None
        else:
            assert summary["correctness_completeness_0_4"] == 4.
    for pair in pairs:
        if blocked:
            assert pair["difference"] is None and pair["ci95_low"] is None and pair["ci95_high"] is None
            assert pair["provisional_difference"] == 0.
        else:
            assert pair["difference"] == 0.
    if blocked:
        assert decision["methods_meeting_primary_target"] == []
    if calibration_passed is not True:
        assert all(s["citation_support_fraction"] is None for s in summaries)
        assert all(s["provisional_ai_citation_support_fraction"] == 1. for s in summaries)
    assert grade_is_unresolved(saved[0], q) is review_flag, "Calibration failure changed individual grade flags"


def main():
    for passed, flagged in ((False, False), (None, False), (True, True), (True, False)):
        with TemporaryDirectory(prefix="rag-v2-report-gates-") as folder:
            fixture(Path(folder), calibration_passed=passed, review_flag=flagged)
    with TemporaryDirectory(prefix="rag-v2-discarded-development-") as folder:
        root = Path(folder)
        archive = root / "data/study_v2/development_revisions/old-rejected"
        write_json(archive / "revision_reason.json", {"old_run_id": "old", "old_raw_trials": 2, "old_M3_answers": 2,
                   "reason": "Rejected before held-out evaluation", "heldout_opened": False,
                   "old_postgresql_records_retained": True, "no_score_or_reference_changes": True})
        for index in range(2):
            write_json(archive / f"outputs/raw_trials/M3/q{index}.json", {"question_id": f"q{index}", "method": "M3",
                       "run_id": "old", "answer": {"answer": "Discarded actual answer"},
                       "usage": {"events": [{"response_id": "one-paid-response", "paid_cost_usd": .02}]}})
        revision = discarded_development_revisions(root, "new", [{"run_id": "new"}])
        assert revision["archived_new_answers_excluded"] == 2
        assert revision["known_saved_generation_paid_usd"] == .02, "Repeated saved event was billed twice in report"
        for current_run, rows in (("old", []), ("new", [{"run_id": "old"}])):
            try:
                discarded_development_revisions(root, current_run, rows)
            except ValueError:
                pass
            else:
                raise AssertionError("Discarded generation was accepted into the current run")
    print({"status": "passed", "scenarios": 4, "raw_grade_and_answer_changes": 0,
           "calibration_and_review_gate_checks": True, "discarded_development_exclusion_and_cost_deduplication": True,
           "external_api_calls": 0})


if __name__ == "__main__":
    main()
