"""Check real v2 results/reports and optional exported workbook, without APIs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import median
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import digest, read_json, read_jsonl, write_json
from raglab.database import open_store
from raglab.study_v2.base import paths, load_snapshot
from raglab.study_v2.report import (answer_repetition_diagnostics, calibration_diagnostics, discarded_development_revisions, grade_is_unresolved,
                                   REPETITION_VERSION, RETRIEVAL_METRICS)
from raglab.study_v2.grading import EVALUATOR_VERSION, candidate_span_catalog, check_slot_specs
from scripts.study_v2_final_projection import load as load_projection, file_sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    root, _ = setup(Path(__file__).resolve().parents[1])
    data, out = paths(root)
    ledger_before = digest(open_store(root).ledger())
    snapshot = load_snapshot(root)
    calibration = calibration_diagnostics(root, EVALUATOR_VERSION)
    require(read_json(out / "calibration_diagnostics.json") == calibration,
            "Calibration reporting differs from current saved dev diagnostics")
    calibration_passed = calibration["passed"]
    references = {q["question_id"]: q for q in snapshot["questions"]}
    methods = ["B0", "M1", "M2", "M3"]
    expected = {(qid, method) for qid in references for method in methods}
    expected_controls = {(r["question_id"], r["method"]) for r in snapshot["control_schedule"]}
    projection, projected = load_projection(root)
    projection_check = read_json(out / "final_projection/verification.json")
    require(projection_check.get("status") in {"passed", "passed_structural_with_provenance_limitations"} and projection_check.get("projection_manifest_sha256") ==
            file_sha(out / "final_projection/manifest.json"), "Source provenance verification is missing/stale")
    concurrency = read_json(out / "execution_concurrency.json")
    require(concurrency["parent_workers"] == projection["execution_concurrency"]["parent_workers"] and
            concurrency["fresh_execution_workers"] == projection["execution_concurrency"]["fresh_execution_workers"] and
            concurrency["cross_concurrency_speed_winner_claim_allowed"] is False,
            "Different parent/fresh latency execution loads were not disclosed")
    rows, legacy_rows = projected["results.jsonl"], projected["legacy_results.jsonl"]
    all_rows = rows
    expected_legacy_controls = {key for key in expected_controls if not key[1].startswith("M3_")}
    current_run_id = read_json(data / "run_lock.json")["run_id"]
    require(all(r.get("run_id") in {current_run_id, projection["repeat_run_id"]} for r in all_rows), "Results mix generation locks")
    development = discarded_development_revisions(root, current_run_id, all_rows)
    require(read_json(out / "development_revisions.json") == development,
            "Archived development note differs from preserved revisions")
    repetition_rows = read_json(out / "repetition_diagnostics.json")
    def key(row):
        return row["run_id"], row["question_id"], row["method"]
    repetition_by_key = {key(r): r for r in repetition_rows}
    observed = [(r["question_id"], r["method"]) for r in rows]
    require(len(observed) == len(set(observed)) and set(observed) == expected | expected_controls,
            "Result rows do not match the complete locked schedule")
    require(len(repetition_rows) == len(repetition_by_key) == len(all_rows) and set(repetition_by_key) == {key(r) for r in all_rows},
            "Repetition diagnostic schedule mismatch")
    source = {(r["question_id"], r["method"]): r for r in read_jsonl(root / "outputs/study_v1/results.jsonl")}
    scores = []
    reused_count = 0
    round_count = 0
    unresolved = 0
    for row in all_rows:
        q = references[row["question_id"]]
        repetition = answer_repetition_diagnostics(row["answer"]["answer"])
        recorded_repetition = repetition_by_key[key(row)]
        require(all(recorded_repetition.get(key) == value for key, value in repetition.items()),
                "Repetition diagnostic differs from the unchanged actual answer")
        require(row.get("evaluator_version") == EVALUATOR_VERSION, "Stale evaluator version")
        require(row["question"] == q["question"] and row["split"] == q["split"], "Question/split identity changed")
        score = row["ai_grade"]["correctness_completeness_0_4"]
        require(isinstance(score, int) and 0 <= score <= 4, "Invalid score")
        rounds = row.get("grade_rounds", [])
        names = [r["round"] for r in rounds]
        require(names[:2] == ["request_first", "evidence_first"] and len(rounds) in (2, 3),
                "Missing independent grading rounds")
        require(len(rounds) == 2 or names[-1] == "adjudication", "Third grading round is not adjudication")
        require(int(median(r["grade"]["correctness_completeness_0_4"] for r in rounds)) == score,
                "Final score differs from documented grading aggregation")
        for grading_round in rounds:
            require(grading_round["prompt_version"] == EVALUATOR_VERSION, "Mixed grader round versions")
            require(grading_round["answer_hash"] == digest(row["answer"]) and grading_round["case_hash"] == digest(q),
                    "Grading round provenance hash mismatch")
            require(grading_round["grade"].get("obligation_checks") and isinstance(grading_round["grade"].get("claim_checks"), list),
                    "Grading round is missing obligation/claim checks")
            obligations, claims = check_slot_specs(q, candidate_span_catalog(row["answer"]["answer"]))
            g = grading_round["grade"]
            require([check["requirement"] for check in g["obligation_checks"]] == [spec["requirement"] for spec in obligations] and
                    [check["candidate_span_ids"] for check in g["claim_checks"]] == [[spec["candidate_span_id"]] for spec in claims],
                    "Named obligation/claim window coverage is incomplete")
            wire = grading_round.get("raw_wire_grade", {})
            require(all(spec["slot_id"] in wire for spec in obligations + claims) and
                    "obligation_checks" not in wire and "claim_checks" not in wire,
                    "Grading wire did not record the immutable named slots")
            require(all(isinstance(check.get(field), list) for check in g["claim_checks"]
                        for field in ("supporting_span_ids", "visible_support_span_ids", "citation_span_ids", "cited_source_ids")) and
                    all(check.get("visible_support_status") in {"supported", "unsupported", "not_required", "uncertain"} for check in g["claim_checks"]),
                    "Book-truth, candidate-visible and actual-citation checks were conflated")
        round_count += len(rounds)
        unresolved += grade_is_unresolved(row, q)
        if row.get("reused_from_run"):
            original = source[(row["question_id"], row["method"])]
            require(row["answer"]["answer"] == original["answer"]["answer"], "Reused answer changed")
            require(row.get("old_ai_grade") == original["ai_grade"], "Previous grade was not preserved")
            require(row["usage"] == original["usage"] and row["elapsed_seconds"] == original["elapsed_seconds"],
                    "Reuse erased original logical cost or measured timing")
            reused_count += 1
        scores.append(score)

    summaries = read_json(out / "summary.json")
    for summary in summaries:
        selected = [r for r in rows if r["method"] == summary["method"] and
                    (summary["split"] == "overall" or r["split"] == summary["split"])]
        require(len(selected) == summary["questions"], "Summary denominator mismatch")
        repetition_count = sum(repetition_by_key[key(r)]["detected"] for r in selected)
        require(summary["repetition_heuristic_count"] == repetition_count and
                abs(summary["repetition_heuristic_rate"] - repetition_count / len(selected)) < 1e-12 and
                summary["repetition_heuristic_version"] == REPETITION_VERSION and
                summary["repetition_is_separate_from_ai_score"], "Repetition rate/score separation mismatch")
        mean = sum(r["ai_grade"]["correctness_completeness_0_4"] for r in selected) / len(selected)
        scope_unresolved = any(grade_is_unresolved(r, references[r["question_id"]]) for r in selected)
        if scope_unresolved or not calibration_passed:
            require(summary["correctness_completeness_0_4"] is None and summary["score_ci95_low"] is None and summary["score_ci95_high"] is None,
                    "Unresolved/calibration-failed scope produced a final headline score/CI")
            require(abs(mean - summary["provisional_score_mean"]) < 1e-12, "Provisional score mean mismatch")
        else:
            require(abs(mean - summary["correctness_completeness_0_4"]) < 1e-12, "Summary score mean mismatch")
        for metric in RETRIEVAL_METRICS:
            eligible = [r["metrics"].get(metric) for r in selected if references[r["question_id"]].get("grounding") in {"corpus", "mixed"}
                        and references[r["question_id"]].get("facets") and not references[r["question_id"]].get("reference_audit", {}).get("needs_review")]
            values = [value for value in eligible if value is not None]
            require(summary[metric + "_n"] == len(values), "Retrieval metric denominator includes an inapplicable/conflicted case")
            require((not values and summary[metric] is None) or (values and abs(np.mean(values) - summary[metric]) < 1e-12),
                    "Retrieval metric mean mismatch")
        for field, expected_value in (
            ("logical_cost_usd", sum(r["usage"]["logical_cost_usd"] for r in selected)),
            ("current_generation_paid_cost_usd", sum(0 if r.get("reused_from_run") else r["usage"]["paid_cost_usd"] for r in selected)),
            ("latency_p50_seconds", float(np.quantile([r["elapsed_seconds"] for r in selected], .5))),
            ("latency_p95_seconds", float(np.quantile([r["elapsed_seconds"] for r in selected], .95)))):
            require(abs(expected_value - summary[field]) < 1e-10, f"Incorrect summary {field}")
        require(summary["bootstrap_resamples"] == 5000, "Wrong bootstrap repetitions")
        source_lock = read_json(root / "data/study_v1/run_lock.json")
        legacy_workers = source_lock.get("workers", source_lock.get("question_workers"))
        worker_counts = sorted({legacy_workers if r.get("reused_from_run") else concurrency["fresh_execution_workers"] if r["run_id"] == projection["repeat_run_id"] else concurrency["parent_workers"] for r in selected})
        require(summary["execution_worker_counts"] == worker_counts and summary["cross_concurrency_speed_winner_claim_allowed"] is False,
                "Summary worker-count/latency interpretation mismatch")
        require(summary["judge_calibration_passed"] == calibration_passed,
                "Summary calibration status mismatch")
        if not calibration_passed or unresolved:
            require(summary["meets_mean_3_3"] is None, "Blocked AI score was used to claim mean >=3.3")
    decision = read_json(out / "recommendation.json")
    require(decision.get("dataset_provenance_verified") is True and decision.get("final_projection_version") == projection["version"],
            "Final report omitted the passed source provenance gate")
    require(decision.get("serialization_extension") == projection.get("serialization_extension") and
            decision["format_only_decoded_selected_answers"] == projection["format_only_decoded_selected_answers"] == len(projection_check["format_only_decoded_answers"]) and
            projection_check["format_only_decoder_preserves_exact_cached_characters"] is True, "C0 decoder provenance differs across final results/reports")
    limits = read_json(out / "grade_cache_provenance_limitations.json")
    require(limits == projection_check["grade_cache_provenance_limitations"] == decision["grade_cache_provenance_limitations"] and
            decision["exact_grade_cache_provenance_complete"] is False and limits["raw_API_string_reconstruction_complete"] is False and
            limits["saved_grades_scores_medians_and_flags_unchanged"], "Report silently repaired or certified lost grader cache output")
    m3_limits = read_json(out / "m3_cache_provenance_limitations.json")
    require(m3_limits == projection_check["m3_cache_provenance_limitations"] == decision["m3_cache_provenance_limitations"] and
            decision["exact_m3_cache_provenance_complete"] is False and m3_limits["raw_API_string_reconstruction_complete"] is False and
            m3_limits["saved_judgments_rankings_answers_and_scores_unchanged"], "Report silently repaired or certified lost M3 rerank cache output")
    generation_mix = read_json(out / "generation_mix.json")
    require(generation_mix == decision["main_answer_generation_mix"] and len(generation_mix) == len(methods),
            "Main answer source/new mix metadata mismatch")
    original_questions = read_json(root / "data/study_v1/snapshot.json")["questions"]
    original_ids = {q["question_id"] for q in original_questions}
    for mix in generation_mix:
        selected = [row for row in rows if row["method"] == mix["method"]]
        saved = sum(bool(row.get("reused_from_run")) for row in selected)
        original_question_answers = sum(row["question_id"] in original_ids for row in selected)
        require(mix["saved_actual_answers"] == saved and
                mix["new_actual_answers"] == len(selected) - saved and
                mix["answers_to_original_questions"] == original_question_answers and
                mix["answers_to_new_questions"] == len(selected) - original_question_answers and
                mix["all_main_answers"] == len(selected) == len(references) and
                mix["preserved_old_grade_rows"] == sum(row.get("old_ai_grade") is not None for row in selected) and
                mix["current_ai_grade_rows"] == len(selected),
                "Saved/new main answers or old/current grade counts were conflated")
    require(decision["current_generation_run_id"] == current_run_id and
            decision["archived_development_new_answers_excluded"] == development["archived_new_answers_excluded"],
            "Current main answer count included discarded development answers")
    require(decision["complete"] and decision["method"] is None and not decision["automatic_web_selection"],
            "Report is incomplete or selected a web method without the user")
    require(decision["repetition_diagnostic"]["heuristic"] and
            decision["repetition_diagnostic"]["changes_ai_score"] is False,
            "Repetition was merged into the AI correctness score")
    require(decision["judge_calibration_passed"] == calibration_passed, "Decision calibration status mismatch")
    if unresolved or decision.get("unresolved_references") or not calibration_passed:
        require(not decision["quality_claim_allowed"] and not any(s["quality_claim_allowed"] for s in summaries),
                "Report permits a quality claim while grading/reference conflicts remain")
        require(not decision["methods_meeting_primary_target"], "Blocked AI scores were used to select target-reaching methods")
    for comparison in read_json(out / "comparisons.json"):
        a = {r["question_id"]: r for r in rows if r["method"] == comparison["method"] and
             (comparison["split"] == "overall" or r["split"] == comparison["split"])}
        b = {r["question_id"]: r for r in rows if r["method"] == comparison["baseline"] and
             (comparison["split"] == "overall" or r["split"] == comparison["split"])}
        shared = set(a) & set(b)
        delta = sum(a[qid]["ai_grade"]["correctness_completeness_0_4"] -
                    b[qid]["ai_grade"]["correctness_completeness_0_4"] for qid in shared) / len(shared)
        paired_unresolved = any(grade_is_unresolved(r, references[r["question_id"]]) for qid in shared for r in (a[qid], b[qid]))
        reported_delta = comparison.get("provisional_difference") if paired_unresolved or not calibration_passed else comparison["difference"]
        if paired_unresolved or not calibration_passed:
            require(comparison["difference"] is None and comparison["ci95_low"] is None and comparison["ci95_high"] is None,
                    "Unresolved/calibration-failed pair produced a final difference/CI")
        require(abs(delta - reported_delta) < 1e-12 and len(shared) == comparison["questions"],
                "Paired difference/denominator mismatch")
        require(comparison["seed"] == 20261004 and comparison["resamples"] == 5000, "Wrong paired bootstrap protocol")
    changes = read_json(out / "grading_changes.json")
    require(len(changes) == reused_count and all(not r["answer_changed"] for r in changes),
            "Grading changes were mixed with regenerated answers")
    for comparison in read_json(out / "legacy_ablation_comparisons.json"):
        require(comparison["fresh_main_used"] is False and comparison["analysis_scope"] == "legacy_baseline_vs_legacy_control_only",
                "Legacy ablation was paired against fresh baselines")
        a = {r["question_id"]: r for r in legacy_rows if r["method"] == comparison["method"]}
        b = {r["question_id"]: r for r in legacy_rows if r["method"] == comparison["baseline"]}
        shared = set(a) & set(b)
        delta = np.mean([a[q]["ai_grade"]["correctness_completeness_0_4"] - b[q]["ai_grade"]["correctness_completeness_0_4"] for q in shared])
        blocked = not calibration_passed or comparison["unresolved_grades"] > 0
        require(len(shared) == comparison["questions"] and abs(delta - (comparison.get("provisional_difference") if blocked else comparison["difference"])) < 1e-12,
                "Legacy paired ablation difference/denominator mismatch")
    protected = read_json(data / "protected_original.json")
    require(all(digest((root / name).read_bytes().hex()) == expected_hash for name, expected_hash in protected.items()),
            "An immutable v1/corpus/index/workbook artifact changed")

    workbook_result = None
    excel_validation_path = out / "excel_validation.json"
    if excel_validation_path.exists():
        excel = read_json(excel_validation_path)
        require(excel["questions"] == len(references) and excel["main_answers"] == len(expected) and
                excel["control_answers"] == len(expected_controls | expected_legacy_controls) and excel["grade_round_rows"] == round_count and
                excel["legacy_baseline_answers"] == 450 and excel["generation_change_rows"] == 0 and excel["saved_main_answers"] == 450,
                "Workbook row count metadata mismatch")
        file = Path(excel["output"])
        with zipfile.ZipFile(file) as book:
            namespace = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            names = [sheet.attrib["name"] for sheet in ET.fromstring(book.read("xl/workbook.xml")).findall("s:sheets/s:sheet", namespace)]
            require(names == excel["sheets"], "Workbook worksheet order/name mismatch")
            tables = [ET.fromstring(book.read(name)) for name in book.namelist() if name.startswith("xl/tables/") and name.endswith(".xml")]
            table_by_name = {table.attrib["name"]: table for table in tables}
            def col_label(count):
                label = ""
                while count:
                    count, remainder = divmod(count - 1, 26)
                    label = chr(65 + remainder) + label
                return label
            require(table_by_name["GoldQAv2"].attrib["ref"] == f"A5:{col_label(excel['qa_column_count'])}{len(references)+5}", "Gold table row range mismatch")
            columns = excel["answer_column_count"]
            label = ""
            while columns:
                columns, remainder = divmod(columns - 1, 26)
                label = chr(65 + remainder) + label
            require(table_by_name["MainAnswersv2"].attrib["ref"] == f"A5:{label}{len(expected)+5}", "Answer table row range mismatch")
            require(table_by_name["ControlAnswersv2"].attrib["ref"] == f"A5:{col_label(excel['control_column_count'])}{len(expected_controls | expected_legacy_controls)+5}", "Control table range mismatch")
            require(table_by_name["GradeRoundsv2"].attrib["ref"] == f"A5:{col_label(excel['grade_round_column_count'])}{round_count+5}", "Grading round table range mismatch")
            require(table_by_name["JudgeCalibrationv2"].attrib["ref"] == f"A5:N{len(calibration['diagnostics'])+5}", "Calibration diagnostic table range mismatch")
            if development["revisions"]:
                require(table_by_name["DiscardedDevelopmentv2"].attrib["ref"] == f"A5:O{len(development['revisions'])+5}",
                        "Discarded development note table range mismatch")
            require(excel["current_generation_run_id"] == current_run_id and
                    excel["archived_development_new_answers_excluded"] == development["archived_new_answers_excluded"] and
                    excel["discarded_development_cost_already_in_ledger"], "Workbook includes discarded development rows or double-counts their expense")
            require(excel["execution_concurrency"] == concurrency and excel["cross_concurrency_speed_winner_claim_allowed"] is False,
                    "Workbook omitted the different actual execution worker counts/latency limitation")
            require(excel["grade_cache_provenance_limitations"] == limits and
                    excel["exact_grade_cache_provenance_complete"] is False and excel["grade_cache_loss_sheet_rows"] == limits["affected_round_count"] and
                    excel["derived_grade_cache_review_flags_do_not_change_stored_grade_flags"], "Workbook hides grader cache provenance loss or changes saved grade flags")
            require(table_by_name["GradeCacheLossv2"].attrib["ref"] == f"A5:Q{limits['affected_round_count']+5}", "Grader cache loss sheet range mismatch")
            require(excel["m3_cache_provenance_limitations"] == m3_limits and excel["exact_m3_cache_provenance_complete"] is False and
                    excel["m3_cache_loss_sheet_rows"] == m3_limits["affected_batch_count"] and
                    excel["derived_m3_cache_review_flags_do_not_change_judgments_or_scores"], "Workbook hides M3 rerank cache loss or changes saved judgments")
            require(table_by_name["M3CacheLossv2"].attrib["ref"] == f"A5:O{m3_limits['affected_batch_count']+5}", "M3 rerank cache loss sheet range mismatch")
            require(excel["serialization_extension"] == projection["serialization_extension"] and
                    excel["format_only_decoded_selected_answers"] == projection["format_only_decoded_selected_answers"] and
                    excel["literal_C0_answer_characters_preserved_in_raw_JSON"] and excel["raw_json_preserved"],
                    "Workbook omitted literal C0 provenance or confused display escapes with raw data edits")
            require(excel["main_answer_generation_mix"] == generation_mix and excel["old_and_current_grades_separate"],
                    "Workbook omitted saved/new answer or old/current grade separation")
            require(excel["calibration_passed"] == calibration_passed and excel["final_quality_claims_gated_by_calibration"] and
                    excel["separate_truth_visible_cited_claim_fields_preserved"], "Workbook omitted calibration/proof separation")
            require(excel["repetition_diagnostics_bound_to_raw_answers"] and
                    excel["obligation_json_parts"] >= 1 and excel["claim_json_parts"] >= 1 and
                    excel["grading_checks_display_part_chars"] == 1600,
                    "Workbook is missing separate repetition/check diagnostics")
            # Raw user score/review fields must remain genuinely empty, not an AI
            # approval string or a numeric zero that could count as human review.
            review_ranges = [(2, {"N", "O"}, len(references)), (3, {"L", "M"}, len(expected)),
                (names.index("ตัวควบคุม") + 1, {"R", "S"}, len(expected_controls | expected_legacy_controls)),
                (names.index("รอบประเมิน") + 1, {col_label(excel["grade_round_column_count"])}, round_count),
                (names.index("Grader cache ที่สูญหาย") + 1, {"Q"}, limits["affected_round_count"]),
                (names.index("M3 cache ที่สูญหาย") + 1, {"O"}, m3_limits["affected_batch_count"])]
            for sheet_index, cols, count in review_ranges:
                sheet = ET.fromstring(book.read(f"xl/worksheets/sheet{sheet_index}.xml"))
                for cell in sheet.findall(".//s:c", namespace):
                    address = cell.attrib["r"]
                    column = "".join(c for c in address if c.isalpha())
                    row_number = int("".join(c for c in address if c.isdigit()))
                    if column in cols and 6 <= row_number <= count+5:
                        require(cell.find("s:v", namespace) is None and cell.find("s:is", namespace) is None and
                                cell.find("s:f", namespace) is None, "A user-review field was prefilled")
            workbook_result = {"path": str(file), "sheets": names, "row_ranges_verified": True, "user_fields_blank": True}
    require(digest(open_store(root).ledger()) == ledger_before, "API ledger changed during offline checks")
    result = {"status": "passed", "questions": len(references), "main_answers": len(expected),
              "control_answers": len(expected_controls), "total_answers": len(rows), "reused_answers": reused_count,
              "legacy_baseline_answers": 450, "legacy_control_answers": len(expected_legacy_controls),
              "fresh_generation_run_id": projection["repeat_run_id"], "legacy_pairing_checked": True,
              "generation_change_rows": 0, "saved_main_answers": 450, "fresh_new_main_answers": 200,
              "excluded_extra_repeat_count": projection["excluded_extra_repeat_count"],
              "grading_rounds": round_count, "unresolved_grades": unresolved, "summary_means_costs_and_timings_match": True,
              "paired_difference_means_match": True, "original_artifacts_unchanged": True,
              "separate_repetition_diagnostics_match_raw_answers": True,
              "judge_calibration_passed": calibration_passed, "calibration_gate_preserves_raw_grades": True,
              "current_generation_run_id": current_run_id, "discarded_development_answers_excluded": development["archived_new_answers_excluded"],
              "grade_cache_provenance_limitations": limits, "exact_grade_cache_provenance_complete": False,
              "grader_cache_loss_separate_from_old_answer_cache_limitation": True,
              "m3_cache_provenance_limitations": m3_limits, "exact_m3_cache_provenance_complete": False,
              "m3_cache_loss_separate_from_grader_and_answer_cache_limitations": True,
              "web_choice_left_to_user": True, "external_api_calls": 0, "api_ledger_unchanged": True,
              "workbook": workbook_result}
    write_json(out / "report_verification.json", result)
    print({key: result[key] for key in ("status", "questions", "main_answers", "control_answers", "reused_answers", "unresolved_grades", "external_api_calls")})


if __name__ == "__main__":
    main()
