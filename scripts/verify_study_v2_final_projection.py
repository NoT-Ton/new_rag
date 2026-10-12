"""Read-only PG/cache/gold/history proof checks for isolated final800 + controls.

No network/API calls, score changes or answer edits. Structural provenance is
not semantic judge calibration; calibration failures remain quality gates.
"""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.api import PROMPT_VERSION
from raglab.cli import setup
from raglab.core import Chunk, GoldFacet, TokenCounter, context_text, digest, read_json, read_jsonl, write_json
from raglab.database import connect, open_store
from raglab.evaluation import retrieval_metrics
from raglab.study_v2.base import load_snapshot
from raglab.study_v2.report import calibration_diagnostics
from raglab.study_v2.grading import EVALUATOR_VERSION
from scripts.study_v2_final_projection import load, identity, keyed, require, file_sha
from scripts import verify_study_v2_results as proof
from scripts.study_v2_serialization_proof import check_answer_output, extension_binding


def verify(root, config):
    root = Path(root)
    ledger_before = digest(open_store(root).ledger())
    manifest, files = load(root)
    lock, original, protected = proof.check_locks(root, config, "final")
    snapshot = load_snapshot(root)
    corpus = read_json(root / "data/corpus.json")
    gold_checks = proof.check_gold(root, config, snapshot["questions"], original, corpus, True)
    cases = {q["question_id"]: q for q in snapshot["questions"]}
    chunks, units = ({c["chunk_id"]: c for c in corpus["chunks"]}, {u["unit_id"]: u for u in corpus["units"]})
    typed_chunks = {cid: Chunk(**value) for cid, value in chunks.items()}
    require(manifest["parent_run_id"] == lock["run_id"] and manifest["question_hash"] == digest(snapshot["questions"]),
            "Projection differs from locked sources/questions")
    source_records = {}
    all_raw, all_grades = [], []
    for run_id, expected in ((manifest["parent_run_id"], 842), (manifest["repeat_run_id"], None)):
        raw, grades = proof.load_records(run_id)
        raw_lookup, grade_lookup = keyed(raw), {(g[1], g[0]): g for g in grades}
        require(len(raw) == len(raw_lookup) and len(grades) == len(grade_lookup), "Duplicate source PG inventory")
        if expected is not None:
            require(len(raw) == len(grades) == expected, "Parent PG inventory differs from842")
        else:
            require(len(raw) == manifest["source_fresh_count"] and len(grades) == manifest["source_fresh_graded_count"],
                    "Fresh PG inventory differs from immutable final source exports")
            raw_export = keyed(read_jsonl(root / "outputs/study_v2/fresh_baselines" / run_id / "raw_results.jsonl"))
            require(raw_lookup == raw_export and set(grade_lookup) <= set(raw_lookup), "Fresh PG raw/export identity mismatch")
            old = {q["question_id"] for q in cases.values() if q["split"] != "new50"}
            for extra in manifest["excluded_extra_repeat_rows"]:
                key = extra["question_id"], extra["method"]
                require(key[0] in old and key[1] in {"B0","M1","M2"} and digest(raw_lookup[key]) == extra["raw_row_hash"],
                        "Excluded repeat is unscheduled or differs from preserved PG raw answer")
        source_records[run_id] = (raw_lookup, grade_lookup)
        all_raw += raw
        all_grades += grades
    selected = files["results.jsonl"]
    require(len(selected) == 1042 and len({(r["run_id"], *identity(r)) for r in selected}) == 1042,
            "Projected source records are duplicated or omitted")
    machine_cases = [read_json(root / q["reference_scope_confirmation"]["proof_record_path"])["before_case"]
                     if q.get("reference_scope_confirmation") else q for q in cases.values()]
    resolutions = [read_json(root / "data/study_v2/resolution_checkpoints" / (q["question_id"] + ".json"))
                   for q in machine_cases if q.get("reference_resolution")]
    answerability = [read_json(root / q["answerability_overlay"]["proof_record_path"])
                     for q in cases.values() if q.get("answerability_overlay")]
    proof_paths = {u["proof_record_path"] for q in cases.values() for u in q.get("PDF_literal_sources", [])}
    proof_paths |= {u["proof_record_path"] for r in resolutions for u in r.get("candidate_PDF_literal_sources", [])}
    proofs = [read_json(root / p) for p in sorted(proof_paths)]
    selected_grades = [source_records[r["run_id"]][1][identity(r)] for r in selected]
    cache = proof.cache_records(selected, selected_grades, proofs, resolutions, answerability)
    proof.check_pdf_request_provenance(root, config, proofs, resolutions, list(cases.values()), cache)
    proof.check_answerability_requests(root, config, answerability, original, units, cache)
    originals = keyed(read_jsonl(root / "outputs/study_v1/results.jsonl"))
    old_run = read_json(root / "data/study_v1/run_lock.json")["run_id"]
    with connect() as db:
        old_pg = keyed([r[0] for r in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s", (old_run,)).fetchall()])
    require(len(old_pg) == len(originals) == 624 and set(old_pg) == set(originals), "Protected original PG inventory differs")
    require(all(old_pg[k]["answer"] == r["answer"] for k, r in originals.items()), "Saved original differs from PG answer")
    repeat_protocol = read_json(root / "data/study_v2/fresh_baselines" / manifest["repeat_run_id"] / "manifest.json")
    require(repeat_protocol["parent_lock_hash"] == digest(lock), "Fresh protocol changed parent lock")
    require(repeat_protocol["parent_workers"] == lock["workers"] and type(repeat_protocol["execution_workers"]) is int and
            1 <= repeat_protocol["execution_workers"] <= 12 and repeat_protocol["workers"] == repeat_protocol["execution_workers"],
            "Fresh execution worker count differs from its frozen protocol")
    controller_copy = root / "data/study_v2/fresh_baselines" / manifest["repeat_run_id"] / "source_snapshot/scripts/run_fresh_baselines_v2.py"
    require(digest(controller_copy.read_text(encoding="utf-8")) == repeat_protocol["controller_source_hash"], "Frozen fresh controller copy differs")
    counter = TokenCounter(config.answer_model, root / "data/tokenizers")
    limitations, flagged, rounds, decoded_receipts, grade_cache_receipts, m3_cache_receipts = [], 0, 0, [], [], []
    cache_audit_path = root / "outputs/study_v2/independent_grade_cache_discrepancy_audit.json"
    cache_audit = read_json(cache_audit_path)
    require(cache_audit["summary"]["selected_trial_count"] == len(selected) and
            cache_audit["summary"]["evaluator_version"] == EVALUATOR_VERSION, "Grade cache audit belongs to another selected study")
    m3_audit_path = root / "outputs/study_v2/independent_m3_cache_discrepancy_audit.json"
    m3_audit = read_json(m3_audit_path)
    require(m3_audit["summary"]["selected_trial_count"] == len(selected) and
            m3_audit["selected_results_hash"] == digest(selected), "M3 cache audit belongs to another selected study")
    from collections import defaultdict
    ledger_by_key = defaultdict(list)
    for entry in open_store(root).ledger():
        if entry["status"] == "ok":
            ledger_by_key[entry["cache_key"]].append(entry)
    from scripts.study_v2_grade_cache_proof import historical_grade_cache_view
    from scripts.study_v2_m3_cache_proof import historical_m3_cache_view
    serialization = extension_binding(root, lock)
    require(serialization == manifest.get("serialization_extension"), "Projection decoder protocol binding differs")
    for row in selected:
        key = identity(row)
        raw_lookup, grades = source_records[row["run_id"]]
        raw, case = raw_lookup[key], cases[key[0]]
        label = row["run_id"] + "/" + key[1] + "/" + key[0]
        try:
            require(all(row.get(k) == v for k, v in raw.items()), "Projection/export altered immutable PG raw trial")
            require(row["status"] == "ok" and row["human_reviewed"] is False, "Actual answer status/human label differs")
            for field in ("question", "conversation_id", "turn_index", "category", "split", "group_id"):
                require(row[field] == case[field], "Question identity differs: " + field)
            if row.get("reused_from_run") and case.get("answerability_overlay"):
                require(row["grounding"] == case["answerability_overlay"]["original_grounding"], "Legacy grounding changed")
            else:
                require(row["grounding"] == case["grounding"], "Effective grounding differs")
            require(set(row["context_ids"]) <= set(chunks) and len(row["context_ids"]) == len(set(row["context_ids"])), "Invalid/duplicate context IDs")
            require(row["context"] == context_text([Chunk(**chunks[cid]) for cid in row["context_ids"]]), "Context differs from actual corpus")
            require(counter.count(row["context"]) == row["context_tokens"] <= 4096, "Context token budget differs")
            reference = SimpleNamespace(answerable=case["grounding"] in {"corpus", "mixed"},
                                        facets=[GoldFacet.model_validate(f) for f in case["facets"]])
            actual_metrics = retrieval_metrics(row["ranking"], typed_chunks, [typed_chunks[cid] for cid in row["context_ids"]], reference)
            require(row["metrics"] == actual_metrics, "Retrieval metrics differ from locked gold/ranking/actual context")
            proof.check_answer_prompt(row, counter, cache)
            inherited = bool(row.get("reused_from_run"))
            limitation, decoded_receipt = check_answer_output(row, cache, proof, serialization, inherited=inherited)
            if decoded_receipt:
                decoded_receipts.append(decoded_receipt)
            if limitation:
                limitations.append(limitation)
            # Complete lookup is strictly the row's source run, never final view.
            proof.check_history(row, raw_lookup)
            proof.check_m3_trace(row, chunks)
            m3_view, batch_receipts = historical_m3_cache_view(row, chunks, cache, root, m3_audit, ledger_by_key)
            proof.check_m3_cached_judgments(row, chunks, m3_view)
            m3_cache_receipts.extend(batch_receipts)
            grade_view, cache_receipts = historical_grade_cache_view(row, raw, case, grades[key], units, cache, root, cache_audit, ledger_by_key)
            proof.check_grade(row, raw, case, grades[key], units, grade_view, root=root)
            grade_cache_receipts.extend(cache_receipts)
            if not set(row["answer"]["citations"]) <= set(row["context_ids"]):
                require(row["citation_validation_errors"], "Unseen citation was not flagged")
            if case["grounding"] in {"history", "unanswerable"}:
                require(all(v is None for v in row["metrics"].values()), "Inapplicable retrieval metric counted")
            if inherited:
                old = originals[key]
                require(row["answer"] == old["answer"] and row["old_ai_grade"] == old["ai_grade"], "Saved historical answer/old grade changed")
                for field in ("context", "context_ids", "history_before", "history_visible", "memory", "usage", "elapsed_seconds"):
                    require(row[field] == old[field], "Historical answer changed: " + field)
            elif row["run_id"] == manifest["repeat_run_id"]:
                require(row["generation_source"] == "fresh_baseline_repeat" and row.get("old_ai_grade") is None,
                        "Fresh answer imported old grade/answer")
                expected_namespace = "conversation-study-v2:fresh-baseline-repeat-v1:" + row["run_id"] + ":" + row["method"] + ":answer"
                require(row["answer_namespace"] == expected_namespace, "Fresh answer namespace differs")
                comparison = row.get("legacy_comparison")
                if key in originals:
                    old = originals[key]
                    require(comparison and comparison.get("source_answer_hash") == digest(old["answer"]) and
                            comparison.get("old_ai_grade_for_saved_answer") == old["ai_grade"] and
                            comparison.get("grade_belongs_to_saved_legacy_answer_not_fresh_answer") is True,
                            "Fresh historical comparison metadata changes the old answer/grade attribution")
                else:
                    require(comparison is None, "New50 answer claims a legacy comparison")
                rank_keys = Counter(e["cache_key"] for e in row.get("trace", {}).get("rerank_usage", {}).get("events", []))
                for event in row["usage"].get("events", []):
                    response = cache[event["cache_key"]]
                    request = response["_request"]
                    is_rank = rank_keys[event["cache_key"]] > 0
                    if is_rank:
                        rank_keys[event["cache_key"]] -= 1
                    ns = expected_namespace[:-6] + "rerank" if is_rank else expected_namespace
                    require(event["cache_key"] == digest({"endpoint": request["endpoint"], "payload": request["payload"],
                        "namespace": ns, "config": asdict(config), "prompt_version": PROMPT_VERSION}),
                        "Fresh generation event came from another method/run namespace")
                require(row["generation_paid_usd_this_study"] == row["usage"]["paid_cost_usd"], "Fresh generation accounting differs")
            flagged += bool(row["grade_needs_review"])
            rounds += len(row["grade_rounds"])
        except (ValueError, KeyError) as exc:
            raise ValueError(label + ": " + str(exc)) from exc
    require(len(decoded_receipts) == manifest["format_only_decoded_selected_answers"], "Decoder selected-answer receipt count mismatch")
    require(digest(open_store(root).ledger()) == ledger_before, "API ledger changed during offline verification")
    affected = {(r["run_id"], r["method"], r["question_id"]) for r in grade_cache_receipts}
    require(len(grade_cache_receipts) == len(cache_audit["discrepancies"]) + len(cache_audit["malformed_cache_rounds"]) and
            len(affected) == cache_audit["summary"]["affected_trial_count"], "Unaccounted grade cache mismatch/rounds")
    grade_cache_limits = {"status": "real_historical_raw_cache_provenance_loss", "audit_path": cache_audit_path.relative_to(root).as_posix(),
        "audit_sha256": file_sha(cache_audit_path), "affected_round_count": len(grade_cache_receipts),
        "affected_trial_count": len(affected), "affected_main_trial_count": sum(m in proof.MAIN_METHODS for _,m,_ in affected),
        "affected_control_trial_count": sum(m not in proof.MAIN_METHODS for _,m,_ in affected),
        "affected_unique_cache_keys": len({r["cache_key"] for r in grade_cache_receipts}),
        "raw_API_string_reconstruction_complete": False, "saved_grades_scores_medians_and_flags_unchanged": True,
        "all_other_frozen_grade_checks_enforced": True, "no_cache_or_grade_writes": True,
        "verification_basis": "Affected rounds: immutable saved PG/file typed wire plus fixed request/ledger receipts and schema/catalog/canonical/median validation; exact current-cache content comparison waived ONLY hash-bound51 rounds; all other rounds strict",
        "rounds": grade_cache_receipts}
    write_json(root / "outputs/study_v2/final_projection/grade_cache_provenance_limitations.json", grade_cache_limits)
    m3_affected = {(r["run_id"], r["method"], r["question_id"]) for r in m3_cache_receipts}
    require(len(m3_cache_receipts) == m3_audit["summary"]["affected_batch_count"] and
            len(m3_affected) == m3_audit["summary"]["affected_trial_count"] and
            len({r["cache_key"] for r in m3_cache_receipts}) == m3_audit["summary"]["affected_cache_key_count"],
            "Unaccounted M3 rerank cache mismatch/batches")
    m3_cache_limits = {"status": "real_historical_raw_rerank_cache_provenance_loss",
        "audit_path": m3_audit_path.relative_to(root).as_posix(), "audit_sha256": file_sha(m3_audit_path),
        "affected_batch_count": len(m3_cache_receipts), "affected_trial_count": len(m3_affected),
        "affected_main_trial_count": sum(m in proof.MAIN_METHODS for _,m,_ in m3_affected),
        "affected_control_trial_count": sum(m not in proof.MAIN_METHODS for _,m,_ in m3_affected),
        "affected_unique_cache_keys": len({r["cache_key"] for r in m3_cache_receipts}),
        "current_cache_batches_with_relevance_differences": sum(bool(r["relevance_differences"]) for r in m3_cache_receipts),
        "verification_helper_source_sha256": file_sha(root / "scripts/study_v2_m3_cache_proof.py"),
        "raw_API_string_reconstruction_complete": False, "saved_judgments_rankings_answers_and_scores_unchanged": True,
        "all_other_frozen_M3_checks_enforced": True, "no_cache_or_answer_or_grade_writes": True,
        "verification_basis": "Affected batches: immutable PG/file typed batch plus fixed request/schema/span catalog/ledger checks; exact current-cache content comparison waived ONLY hash-bound15 batches in2controls; all main rerank batches strict",
        "batches": m3_cache_receipts}
    write_json(root / "outputs/study_v2/final_projection/m3_cache_provenance_limitations.json", m3_cache_limits)
    result = {"status": "passed_structural_with_provenance_limitations" if grade_cache_receipts or m3_cache_receipts else "passed", "checked_at": datetime.now(timezone.utc).isoformat(), "version": manifest["version"],
        "projection_manifest_sha256": file_sha(root / "outputs/study_v2/final_projection/manifest.json"),
        "main_trials": 800, "matched_controls": 68, "legacy_baselines": 450, "legacy_controls": 174,
        "verified_source_trials": 1042, "fresh_main_trials": 200, "saved_main_trials": 450, "parent_main_trials": 600,
        "excluded_extra_repeat_count": manifest["excluded_extra_repeat_count"], "parent_m3_main_trials": 150,
        "parent_run_id": manifest["parent_run_id"], "repeat_run_id": manifest["repeat_run_id"],
        "execution_concurrency": manifest["execution_concurrency"],
        "evaluator_version": EVALUATOR_VERSION, "grade_needs_review": flagged, "grade_rounds": rounds,
        "judge_calibration_passed": calibration_diagnostics(root, EVALUATOR_VERSION)["passed"],
        "semantic_judge_certification": False,
        "serialization_extension": serialization, "format_only_decoded_answers": decoded_receipts,
        "format_only_decoder_preserves_exact_cached_characters": True, "own_source_run_history_checked": True,
        "grade_cache_provenance_limitations": grade_cache_limits, "exact_grade_cache_provenance_complete": not bool(grade_cache_receipts),
        "grade_cache_limitation_file_sha256": file_sha(root / "outputs/study_v2/final_projection/grade_cache_provenance_limitations.json"),
        "m3_cache_provenance_limitations": m3_cache_limits, "exact_m3_cache_provenance_complete": not bool(m3_cache_receipts),
        "m3_cache_limitation_file_sha256": file_sha(root / "outputs/study_v2/final_projection/m3_cache_provenance_limitations.json"),
        "retrieval_metrics_recomputed_from_locked_gold_and_actual_context": True,
        "fresh_per_method_run_namespaces_checked": True, "selection_by_score": False,
        "inherited_answer_cache_limitations": limitations,
        "inherited_main_answer_cache_mismatches": sum(r["method"] in proof.MAIN_METHODS for r in limitations),
        "inherited_control_answer_cache_mismatches": sum(r["method"] not in proof.MAIN_METHODS for r in limitations),
        "external_api_calls": 0, "api_ledger_unchanged": True, "protected_original_files": len(protected), **gold_checks}
    write_json(root / "outputs/study_v2/final_projection/verification.json", result)
    return result


if __name__ == "__main__":
    root, config = setup(Path(__file__).resolve().parents[1])
    result = verify(root, config)
    print({k: result[k] for k in ("status", "main_trials", "matched_controls", "legacy_baselines", "legacy_controls", "judge_calibration_passed", "external_api_calls")})
