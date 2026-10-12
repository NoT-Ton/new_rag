"""Snapshot current implementation/locks without APIs or completion claims.

Preserves the prior implementation audit byte-for-byte; current observations
are a dated JSON-file snapshot while experiments continue, not final proof.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import digest, read_json, write_json
from raglab.study_v2.grading import EVALUATOR_VERSION
from raglab.study_v2.m3 import M3_VERSION
from raglab.study_v2.report import calibration_diagnostics


def refresh(root):
    root = Path(root)
    data, out = root / "data/study_v2", root / "outputs/study_v2"
    observed_inputs = {}
    def capture(path):
        value = path.read_bytes()
        observed_inputs[path.relative_to(root).as_posix()] = hashlib.sha256(value).hexdigest()
        return value
    def document(path):
        return json.loads(capture(path).decode("utf-8-sig"))
    def lines(path):
        return [json.loads(line) for line in capture(path).decode("utf-8-sig").splitlines() if line.strip()] if path.exists() else []
    history = []
    for candidate in (data / "implementation_audit.json", out / "implementation_audit.json"):
        if candidate.exists():
            previous_bytes = candidate.read_bytes()
            previous = json.loads(previous_bytes.decode("utf-8-sig"))
            sha = hashlib.sha256(previous_bytes).hexdigest()
            name = "implementation_audit_" + previous.get("scope", {}).get("run_id", "unknown") + "_" + sha[:12] + ".json"
            saved = out / "audit_history" / name
            if saved.exists() and saved.read_bytes() != previous_bytes:
                raise ValueError("Prior audit archive conflicts")
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_bytes(previous_bytes)
            if not any(item["sha256"] == sha for item in history):
                history.append({"path": saved.relative_to(root).as_posix(), "sha256": sha,
                    "prior_run_id": previous.get("scope", {}).get("run_id"), "prior_checked_at": previous.get("checked_at_utc"),
                    "interpretation": "Historical audit only; does not verify current generation/data"})
            for older in previous.get("prior_audits_preserved", []):
                if not any(item["sha256"] == older["sha256"] for item in history):
                    history.append(older)
    lock, test_lock = document(data / "run_lock.json"), document(data / "test_lock.json")
    if test_lock != lock:
        raise ValueError("Current test lock differs from generation lock")
    source_mismatches, snapshot_mismatches = [], []
    for name, expected in lock["source_hashes"].items():
        for base, mismatches in ((root, source_mismatches), (data / "source_snapshot", snapshot_mismatches)):
            path = base / name
            # Frozen source hashes use Path.read_text universal-newline text;
            # SHA256 below deliberately retains original file bytes separately.
            text = capture(path).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            if digest(text) != expected:
                mismatches.append(name)
    protected = document(data / "protected_original.json")
    protected_mismatches = [name for name, expected in protected.items() if digest(capture(root / name).hex()) != expected]
    original = lines(root / "outputs/study_v1/results.jsonl")
    original_by_key = {(r["question_id"], r["method"]): r for r in original}
    raw = lines(out / "raw_results.jsonl")
    graded = lines(out / "results.jsonl")
    if any(row.get("run_id") != lock["run_id"] for row in raw + graded):
        raise ValueError("Current parent artifacts mix archived generations")
    fields = ("answer", "context", "context_ids", "history_before", "history_visible", "memory", "resolution", "ranking", "trace", "usage", "elapsed_seconds", "context_tokens", "history_tokens", "question")
    reused = [r for r in raw if r.get("reused_from_run")]
    changed = [{"question_id": r["question_id"], "method": r["method"], "fields": [f for f in fields if r.get(f) != original_by_key[(r["question_id"], r["method"])].get(f)]}
               for r in reused if any(r.get(f) != original_by_key[(r["question_id"], r["method"])].get(f) for f in fields)]
    calibration = calibration_diagnostics(root, EVALUATOR_VERSION)
    for diagnostic in calibration["diagnostics"]:
        capture(root / diagnostic["source"])
    summary_path = out / "calibration" / EVALUATOR_VERSION / "summary.json"
    if summary_path.exists():
        capture(summary_path)
    corpus = document(root / "data/corpus.json")
    config = lock["config"]
    snapshot_path = data / "snapshot.json"
    snapshot = document(snapshot_path) if snapshot_path.exists() else None
    if snapshot and (snapshot["run_id"] != lock["run_id"] or snapshot["study_hash"] != digest({k:v for k,v in snapshot.items() if k != "study_hash"})):
        raise ValueError("Frozen question snapshot does not belong to the current run")
    authoring_path = out / "new50_authoring_verification.json"
    authoring = document(authoring_path) if authoring_path.exists() else None
    authoring_binding = None
    curation_binding = None
    if snapshot and authoring:
        new_questions = [q for q in snapshot["questions"] if q["split"] == "new50"]
        if not authoring.get("passed") or authoring.get("partial") or authoring["questions_hash"] != digest(new_questions) or authoring["test_lock_hash"] != digest(lock):
            raise ValueError("New50 authoring verification does not bind the current frozen snapshot/test lock")
        authoring_binding = {"path": authoring_path.relative_to(root).as_posix(), "file_sha256": observed_inputs[authoring_path.relative_to(root).as_posix()],
            "passed": authoring["passed"], "questions": authoring["questions"], "approved_jobs": authoring["approved_jobs"],
            "cached_authoring_records": authoring["cached_authoring_records"], "questions_hash": authoring["questions_hash"],
            "test_lock_hash": authoring["test_lock_hash"], "scope": authoring["scope"], "human_reviewed": False,
            "cached_record_verifier_not_rerun_by_this_audit": True, "grader_semantics_certified": False}
    curation_path = data / "new50_source_curation_manifest.json"
    if snapshot and curation_path.exists():
        curation = document(curation_path)
        if curation["parent_run_id"] != lock["run_id"] or curation["frozen_snapshot_file_hash"] != digest(snapshot) or curation["published_new50_hash"] != digest([q for q in snapshot["questions"] if q["split"] == "new50"]):
            raise ValueError("New50 curation binds another current frozen dataset")
        curation_binding = {"path": curation_path.relative_to(root).as_posix(), "sha256": observed_inputs[curation_path.relative_to(root).as_posix()],
            "counts": curation["counts"], "review_status": curation["review_status"], "human_reviewed": curation["human_reviewed"],
            "blanket_semantic_certification": curation["blanket_semantic_certification"], "limitations": curation["limitations"]}
    fresh = None
    active_path = data / "fresh_baselines/active_repeat.json"
    if active_path.exists():
        active = document(active_path)
        repeat = active["repeat_run_id"]
        protocol_path = data / "fresh_baselines" / repeat / "manifest.json"
        completion_path = out / "fresh_baselines" / repeat / "manifest.json"
        protocol = document(protocol_path)
        completion = document(completion_path) if completion_path.exists() else {}
        if protocol["parent_run_id"] != lock["run_id"]:
            raise ValueError("Fresh protocol uses another parent lock")
        if snapshot and (protocol["parent_snapshot_hash"] != digest(snapshot) or protocol["question_hash"] != digest(snapshot["questions"])):
            raise ValueError("Fresh protocol does not bind the current frozen200 snapshot")
        fresh = {"repeat_run_id": repeat, "protocol_hash": digest(protocol), "manifest_path": protocol_path.relative_to(root).as_posix(),
            "manifest_sha256": observed_inputs[protocol_path.relative_to(root).as_posix()],
            "parent_workers": protocol["parent_workers"], "execution_workers": protocol["execution_workers"],
            "latency_comparison_limitation": protocol["latency_comparison_limitation"],
            "observed_raw_count": completion.get("raw_count", 0), "observed_graded_count": completion.get("graded_count", 0),
            "controller_reports_complete": bool(completion.get("complete")), "independent_final_verification_performed_by_this_audit": False}
    selection_path = data / "final_selection.json"
    selection = document(selection_path) if selection_path.exists() else None
    if selection and (selection["parent_run_id"] != lock["run_id"] or selection["snapshot_hash"] != digest(snapshot) or selection["repeat_run_id"] != fresh["repeat_run_id"]):
        raise ValueError("Final user selection binds another frozen run")
    capture(root / "scripts/run_fresh_baselines_v2.py")
    capture(root / "scripts/refresh_study_v2_implementation_audit.py")
    capture(root / "docs/STUDY_V2.md")
    if snapshot and fresh and authoring_binding:
        protocol_metadata = {"version": "final-study-v2-frozen-protocol-binding-v1", "scope": "Immutable methods/questions/protocol only; result completion and semantic grading are not certified by this file",
            "parent_run_id": lock["run_id"], "repeat_run_id": fresh["repeat_run_id"], "parent_lock_hash": digest(lock),
            "fresh_protocol_hash": fresh["protocol_hash"], "fresh_protocol_manifest": fresh["manifest_path"],
            "fresh_protocol_manifest_sha256": fresh["manifest_sha256"], "frozen_snapshot_hash": digest(snapshot),
            "frozen_snapshot_sha256": observed_inputs[snapshot_path.relative_to(root).as_posix()], "question_count": len(snapshot["questions"]),
            "all_question_hash": digest(snapshot["questions"]), "new50_question_hash": authoring_binding["questions_hash"],
            "source_only_authoring_verification": authoring_binding,
            "corpus_hash": corpus["corpus_hash"], "source_document_count": len({u["document_id"] for u in corpus["units"]}),
            "book_only_facts": True, "config": config, "providers": lock["providers"], "evaluator_version": EVALUATOR_VERSION,
            "execution_concurrency": {"parent_workers": lock["workers"], "fresh_workers": protocol["execution_workers"],
                "m3_rerank_workers_per_question": lock["m3_rerank_workers"], "speed_winner_inference_allowed": False,
                "latency_comparison_limitation": protocol["latency_comparison_limitation"]},
            "expected_main": {"fresh_original_baselines": 450, "fresh_new50_all_methods": 200, "parent_original_M3": 150, "total": 800},
            "expected_matched_controls": 68, "expected_legacy_baselines": 450, "expected_legacy_controls": 174,
            "counts_are_protocol_targets_not_result_completion": True, "results_or_scores_verified_by_this_file": False,
            "quality_gate": {"calibration_passed": calibration["passed"], "scores_are_provisional_ai": not calibration["passed"],
                "semantic_grader_quality_certified": False, "winner_or_3_3_claim_allowed": False, "automatic_web_selection": False},
            "selection_policy": "fixed question/method/source IDs, no score-based answer selection", "human_reviewed": False}
        metadata_path = data / "final_protocol_metadata.json"
        if metadata_path.exists() and read_json(metadata_path) != protocol_metadata:
            raise ValueError("Existing frozen final protocol metadata changed; preserve and version it")
        write_json(metadata_path, protocol_metadata)
        write_json(out / "final_protocol_metadata.json", protocol_metadata)
        capture(metadata_path)
    new_metadata_path = data / "final_protocol_metadata_v2.json"
    if new_metadata_path.exists():
        capture(new_metadata_path)
    from scripts.study_v2_serialization_proof import extension_binding
    serialization = extension_binding(root, lock)
    if serialization:
        for name in serialization["source_inputs"]:
            capture(root / name)
    projection_path = out / "final_projection/manifest.json"
    projection = document(projection_path) if projection_path.exists() else None
    checks = {"current_run_id": lock["run_id"], "current_lock_digest": digest(lock), "test_lock_matches_current_generation_lock": True,
        "source_files_checked": len(lock["source_hashes"]), "current_source_mismatches": source_mismatches,
        "source_snapshot_mismatches": snapshot_mismatches, "protected_original_files_checked": len(protected),
        "protected_original_mismatches": protected_mismatches, "observed_parent_raw_rows": len(raw),
        "observed_parent_current_graded_rows": len(graded), "observed_parent_raw_by_method": dict(Counter(r["method"] for r in raw)),
        "observed_current_evaluator_versions": sorted({r.get("evaluator_version", "missing") for r in graded}),
        "observed_legacy_reused_rows": len(reused), "changed_original_generation_fields": changed,
        "compared_original_generation_fields": list(fields), "max_observed_context_tokens": max((r.get("context_tokens", 0) for r in raw), default=0),
        "max_observed_history_tokens": max((r.get("history_tokens", 0) for r in raw), default=0),
        "context_overflow_count": sum(r.get("context_tokens", 0) > 4096 for r in raw),
        "history_overflow_count": sum(r.get("history_tokens", 0) > 2048 for r in raw),
        "frozen200_snapshot_exists": snapshot is not None, "frozen_question_count": len(snapshot["questions"]) if snapshot else None,
        "fresh_protocol_exists": fresh is not None, "final_projection_exists": projection is not None,
        "final_data_complete_verified": False, "scores_semantically_verified": False,
        "observation_scope": "Saved JSON files at checked_at; active workers may advance afterwards. Not a complete/live PostgreSQL inventory."}
    findings = [
        {"id": "current_frozen_methods", "status": "current_source_hashes_checked", "finding": "Current parent lock/source snapshot; M3 named per-candidate span enum and relevance2-4 required literal support; algorithm/settings unchanged after test lock", "sources": ["data/study_v2/run_lock.json", "data/study_v2/test_lock.json", "raglab/study_v2/m3.py"]},
        {"id": "refreshed_baseline_main", "status": "implemented_protocol_pending_data", "finding": "User-confirmed main800=saved450 B0/M1/M2 original150 + parent M3original150 + freshnew50 all4=200. Unnecessary fresh old150 partial repeats are preserved/excluded; cumulative ledger retains their costs. Complete new50 stage200 suffices; full650 fresh completion intentionally unnecessary", "sources": ["scripts/run_fresh_baselines_v2.py", "scripts/study_v2_final_projection.py"]},
        {"id": "legacy_grading_comparison", "status": "implementation_reviewed", "finding": "Saved450 baseline answers are included in main800 and unchanged. Saved450 plus controls174 retain same-answer old/current grades624. No required fresh450 generation comparison or worksheet; unnecessary partial repeats are excluded from all result comparisons", "sources": ["raglab/study_v2/report.py", "outputs/study_v2/excel_authoring/export_review.mjs"]},
        {"id": "control_pairing", "status": "implementation_reviewed", "finding": "M3 controls68 pair with selected parent M3original150; legacy controls174 pair with selected saved450 main baselines using identical question IDs/source histories", "sources": ["scripts/study_v2_final_projection.py", "raglab/study_v2/report.py", "outputs/study_v2/excel_authoring/export_review.mjs"]},
        {"id": "fresh_cache_and_history", "status": "implementation_reviewed_live_proof_pending", "finding": "Fresh answer/rerank namespaces separate repeat run and method; resumes use only same run checkpoints; histories belong to each source run/method. Unchanged blinded judge may reuse exact equal-input cache and records cache hit/logical cost. Parent generation4 versus planned fresh execution12 workers are distinct manifest fields; fresh run ID binds actual concurrency. No speed winner inferred across different execution load", "sources": ["scripts/run_fresh_baselines_v2.py", "scripts/verify_study_v2_final_projection.py", "outputs/study_v2/excel_authoring/export_review.mjs"]},
        {"id": "source_only_and_budget", "status": "locked_contract_reviewed", "finding": "Academic facts from the same ten supplied PDF books and frozen text corpus, no external facts or new OCR/embedding. Personal facts only from actual synthetic user turns. Shared context4096/history2048 and cumulative preparation-v1 capUS$30; cache/source/logical/paid costs distinguishable", "sources": ["data/corpus.json", "data/study_v2/run_lock.json", "raglab/study_v2/report.py"]},
        {"id": "quality_gate", "status": "failed_calibration_preserved", "finding": "Grader v2.8 failed known dev correctness diagnostics. Raw grades/answers preserved; means/CI provisional AI only, final quality claims/3.3/winner gated, no auto web selection. Literal/PG/API proofs do not certify semantic judgment", "sources": [summary_path.relative_to(root).as_posix(), "raglab/study_v2/report.py", "outputs/study_v2/excel_authoring/export_review.mjs"]},
        {"id": "final_proof_requirements", "status": "implemented_not_run_on_complete_data", "finding": "Final projection binds every result/raw/grade hash. Read-only verifier checks exact800 source schedule, original artifacts, actual cache inputs/outputs, own source-run histories, span provenance and retrieval metrics. Complete reports/Excel require passed verifier bound to manifest SHA. No workbook built by this audit", "sources": ["scripts/study_v2_final_projection.py", "scripts/verify_study_v2_final_projection.py", "scripts/verify_study_v2_reports.py"]},
    ]
    if serialization:
        findings.append({"id": "literal_C0_serialization_extension", "status": "frozen_extension_independent_final_receipts_pending",
            "finding": "Explicit runtime amendment outside frozen source lock: JSON literal C0 tolerance only; exact cached characters including provider-damaged LaTeX retained, unchanged ChatAnswer schema and existing citation validators, original checked_call earliest acceptable attempt order; no content repair or score selection",
            "sources": list(serialization["source_inputs"])})
    for finding in findings:
        for source in finding["sources"]:
            path = root / source
            if path.exists():
                capture(path)
    valid_sources = not source_mismatches and not snapshot_mismatches and not protected_mismatches and not changed
    audit = {"audit_version": "offline-implementation-audit-user-confirmed-saved450-v3", "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"root": str(root), "run_id": lock["run_id"], "lock_hash": digest(lock), "type": "offline current source/lock/recorded JSON observation",
                  "evaluator_version": EVALUATOR_VERSION, "m3_version": M3_VERSION, "api_calls_made": 0, "human_reviewed": False,
                  "accepted_plan": "docs/STUDY_V2.md",
                  "locked_source_or_experiment_rows_changed": False,
                  "outside_lock_serialization_extension_explicit": bool(serialization), "workbook_marker_invoked": False, "workbook_built": False,
                  "limitations": "Implementation readiness and dated partial observations only; final200 data, selectednew200 fresh answers, parent842 grading, projection/PG/cache proofs and semantic scores are not certified by this audit."},
        "conclusion": {"current_locked_sources_and_original_artifacts_match": valid_sources,
                       "final_experiment_complete_verified": False, "scores_verified": False,
                       "semantic_judge_calibration_passed": calibration["passed"], "quality_winner_or_target_claim_allowed": False,
                       "status": "current_parent_and_fresh_protocol_in_progress_final_proofs_pending",
                       "frozen200_pending": snapshot is None,
                       "fresh_new50_200_generation_grading_pending": not bool(completion.get("stage_counts", {}).get("new50", {}).get("complete")),
                       "full650_fresh_completion_required": False,
                       "independent_final_projection_proofs_pending": True,
                       "reason": "Current implementation checked, experiment still running; grader calibration failed and provisional scores cannot establish3.3/winner"},
        "prior_audits_preserved": history, "verified_checks": checks,
        "actual_protocol": {"parent_run_id": lock["run_id"], "current_fresh_protocol": fresh, "serialization_extension": serialization,
            "final_protocol_metadata_path": "data/study_v2/final_protocol_metadata_v2.json" if new_metadata_path.exists() else None,
            "prior_protocol_metadata_preserved_path": "data/study_v2/final_protocol_metadata.json",
            "source_only_new50_authoring_verification": authoring_binding,
            "source_only_new50_curation_manifest": curation_binding,
            "parent_generation_workers": lock["workers"], "planned_fresh_execution_workers": 12,
            "fresh_worker_count_not_frozen_until_protocol_exists": fresh is None,
            "cross_concurrency_speed_winner_claim_allowed": False,
            "final_selection_authority": selection, "final_selection_path": "data/study_v2/final_selection.json",
            "frozen_protocol_metadata_selection_superseded_by_user_confirmation": True,
            "planned_main": {"saved_baseline_original150": 450, "fresh_all_methods_new50": 200, "parent_M3_original150": 150, "total": 800},
            "planned_controls": {"matched_parent_M3": 68, "legacy_controls": 174, "legacy_paired_baselines": 450},
            "expected_parent_source_total": 842, "expected_selected_fresh_total": 200,
            "fresh_full_schedule650_preserved_but_not_required": True,
            "unnecessary_fresh_old150_excluded_and_cost_retained": True,
            "planned_counts_are_not_completion_claims": True, "selection_policy": "All fixed scheduled question/method/source identities; never grade-based selection"},
        "plan_compliance": findings, "evaluator_calibration": calibration,
        "book_only_data": {"source_document_count": len({u["document_id"] for u in corpus["units"]}), "corpus_hash": corpus["corpus_hash"],
            "external_facts_allowed": False, "personal_history_is_actual_user_turn_test_data": True, "no_new_ocr_or_embedding_for_v2": True},
        "locked_configuration": {**config, "history_tokens": lock["history_tokens"], "m3_candidates": lock["m3_candidates"],
            "m3_batch_size": lock["m3_batch_size"], "m3_rerank_workers": lock["m3_rerank_workers"], "workers": lock["workers"], "providers": lock["providers"]},
        "artifact_label_review": {"saved450_included_in_main_from_start": True,
            "same_answer_old_current_grades624_separate_from_M3_gain": True, "failed_grader_gate_and_provisional_means_explicit": True,
            "ten_book_source_only_scope_explicit": True, "main_fields_old_grade_blank_for_fresh_answers": True,
            "human_review_fields_default_blank": True, "final_live_dataset_and_workbook_review_pending": True},
        "risks_and_interpretation": [
            {"id": "semantic_calibration", "severity": "material", "finding": "Literal span/API/PG checks confirm provenance, not that a quoted passage supports the claim. The known failed v2.8 dev diagnostic keeps all quality means/CI provisional."},
            {"id": "coverage_and_seed_ceiling", "severity": "limitation", "finding": "M3 pointwise reranks only B1 top50; it does not optimize M2 marginal facet coverage. Large core bundles can be skipped under4096, and unlinked necessary neighbors may be omitted."},
            {"id": "ranking_convention", "severity": "interpretation", "finding": "M2/M3 Recall/nDCG follow selected context order plus remaining candidates/seeds. Raw seed rankings are separate; these are not pure reranker metrics."},
            {"id": "concurrency_and_control_cost", "severity": "interpretation", "finding": "Parent4/fresh12 load can change observed latency; no cross-concurrency speed winner. Reranker replay controls reuse judgments, so their measured expense cannot establish deployment savings. Summed request durations are not wall-clock time."},
            {"id": "inner_queue", "severity": "operational", "finding": "M3 ThreadPoolExecutor.map may finish other submitted batches after a failing batch; shared atomic cap still bounds cumulative reservations. Query-level fail-fast does not remove already-submitted inner work."},
            {"id": "shared_model_and_ocr", "severity": "limitation", "finding": "Generator/reranker/judge share model-family error risks. Frozen OCR corpus may contain residual errors; independent source-only gold proof does not silently repair retrieval corpus for any method."},
            {"id": "population_and_human_review", "severity": "interpretation", "finding": "Overall200 includes dev30; report dev/test120/new50 separately. Human review remains unperformed; same-answer score changes do not establish M3 gain. Extra partial original-question repeats are excluded, their costs retained."}],
        "input_sha256": observed_inputs}
    write_json(data / "implementation_audit.json", audit)
    write_json(out / "implementation_audit.json", audit)
    return audit


if __name__ == "__main__":
    result = refresh(Path(__file__).resolve().parents[1])
    print({"run_id": result["scope"]["run_id"], "current_sources_match": result["conclusion"]["current_locked_sources_and_original_artifacts_match"],
           "parent_raw_observed": result["verified_checks"]["observed_parent_raw_rows"],
           "fresh_protocol_exists": result["verified_checks"]["fresh_protocol_exists"],
           "final_complete_verified": False, "scores_verified": False, "api_calls": 0})
