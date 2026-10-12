"""Execute final Notebook03/04 copies with API/report mutations disabled.

Run only after final projection verification and complete reporting. Original
notebooks and saved study/report artifacts are read-only inputs; executed copies
and this launcher's receipt are the only study outputs written here.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import read_json, write_json

NAMES = ("03_run_experiments_v2.ipynb", "04_analyze_results_v2.ipynb")
PROJECTION_STATUSES = {"passed", "passed_structural_with_provenance_limitations"}
REPORT_INPUTS = (
    "recommendation.json", "final_projection_metadata.json", "summary.csv", "comparison.png",
    "comparisons.json", "gold_audit_changes.json", "provenance_limitations.json", "grading_changes.csv",
    "legacy_ablation_comparisons.json", "calibration_diagnostics.json", "cost_summary.json",
    "method_profiles.json", "cost_by_phase.csv", "error_examples.json", "report.md",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_gates(notebook, name):
    """Reject changed/computed launch gates before starting a kernel."""
    assignments = {}
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for node in ast.walk(ast.parse(cell.source)):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assignments.setdefault(target.id, []).append(node.value)
    expected = {"RUN_API": False}
    if name == NAMES[0]:
        expected.update(BUILD_FINAL_PROJECTION=False, STAGE="new50", WORKERS=12)
    for key, value in expected.items():
        nodes = assignments.get(key, [])
        require(len(nodes) == 1 and isinstance(nodes[0], ast.Constant) and
                type(nodes[0].value) is type(value) and nodes[0].value == value,
                f"{name}: expected exactly one literal {key}={value!r}")


def check_limitations(root, proof, recommendation, report_proof):
    """Bind explicit loss receipts; a structural pass cannot imply raw proof."""
    exact = proof.get("exact_grade_cache_provenance_complete", True)
    if proof["status"] == "passed":
        require(exact is True and recommendation.get("exact_grade_cache_provenance_complete", True) is True and
                report_proof.get("exact_grade_cache_provenance_complete", True) is True,
                "Unqualified pass contradicts incomplete grader cache provenance")
        return set()
    limits = proof.get("grade_cache_provenance_limitations")
    require(exact is False and isinstance(limits, dict) and
            recommendation.get("exact_grade_cache_provenance_complete") is False and
            report_proof.get("exact_grade_cache_provenance_complete") is False and
            recommendation.get("grade_cache_provenance_limitations") == limits and
            report_proof.get("grade_cache_provenance_limitations") == limits,
            "Grader cache provenance limitations are missing or differ across source/report proofs")
    require(limits.get("status") == "real_historical_raw_cache_provenance_loss" and
            limits.get("raw_API_string_reconstruction_complete") is False and
            all(limits.get(key) is True for key in ("saved_grades_scores_medians_and_flags_unchanged",
                "all_other_frozen_grade_checks_enforced", "no_cache_or_grade_writes")),
            "Grader cache limitation must preserve grades and disclose lost raw API strings")
    rounds = limits.get("rounds", [])
    affected = {(r["run_id"], r["method"], r["question_id"]) for r in rounds}
    main = sum(method in {"B0", "M1", "M2", "M3"} for _, method, _ in affected)
    require(len(rounds) > 0 and limits.get("affected_round_count") == len(rounds) and
            limits.get("affected_trial_count") == len(affected) and limits.get("affected_main_trial_count") == main and
            limits.get("affected_control_trial_count") == len(affected) - main and
            limits.get("affected_unique_cache_keys") == len({r["cache_key"] for r in rounds}),
            "Grader cache limitation counts do not match its explicit round receipts")
    output = root / "outputs/study_v2"
    source = output / "final_projection/grade_cache_provenance_limitations.json"
    mirror = output / "grade_cache_provenance_limitations.json"
    provenance = output / "provenance_limitations.json"
    audit = (root / limits["audit_path"]).resolve()
    require(audit.is_relative_to(root) and sha(audit) == limits["audit_sha256"] and
            sha(source) == proof.get("grade_cache_limitation_file_sha256") and
            read_json(source) == read_json(mirror) == limits and
            read_json(provenance).get("grader_cache_provenance_limitations") == limits,
            "Grader cache limitation file, independent audit hash or displayed report provenance differs")
    return {source, mirror, provenance, audit}


def check_m3_limitations(root, proof, recommendation, report_proof):
    exact = proof.get("exact_m3_cache_provenance_complete", True)
    if exact is True:
        require(recommendation.get("exact_m3_cache_provenance_complete", True) is True and
                report_proof.get("exact_m3_cache_provenance_complete", True) is True,
                "M3 exact-cache provenance differs across source/report proofs")
        return set()
    limits = proof.get("m3_cache_provenance_limitations")
    require(proof["status"] == "passed_structural_with_provenance_limitations" and exact is False and
            isinstance(limits, dict) and recommendation.get("exact_m3_cache_provenance_complete") is False and
            report_proof.get("exact_m3_cache_provenance_complete") is False and
            recommendation.get("m3_cache_provenance_limitations") == limits and
            report_proof.get("m3_cache_provenance_limitations") == limits,
            "M3 cache provenance limitations are missing or differ across source/report proofs")
    require(limits.get("status") == "real_historical_raw_rerank_cache_provenance_loss" and
            limits.get("raw_API_string_reconstruction_complete") is False and
            all(limits.get(key) is True for key in ("saved_judgments_rankings_answers_and_scores_unchanged",
                "all_other_frozen_M3_checks_enforced", "no_cache_or_answer_or_grade_writes")),
            "M3 cache limitation must preserve judgments/rankings/answers/scores and disclose lost raw API strings")
    batches = limits.get("batches", [])
    affected = {(r["run_id"], r["method"], r["question_id"]) for r in batches}
    main = sum(method in {"B0", "M1", "M2", "M3"} for _, method, _ in affected)
    require(len(batches) > 0 and limits.get("affected_batch_count") == len(batches) and
            limits.get("affected_trial_count") == len(affected) and limits.get("affected_main_trial_count") == main and
            limits.get("affected_control_trial_count") == len(affected) - main and
            limits.get("affected_unique_cache_keys") == len({r["cache_key"] for r in batches}),
            "M3 cache limitation counts do not match its explicit batch receipts")
    output = root / "outputs/study_v2"
    source = output / "final_projection/m3_cache_provenance_limitations.json"
    mirror = output / "m3_cache_provenance_limitations.json"
    provenance = output / "provenance_limitations.json"
    audit = (root / limits["audit_path"]).resolve()
    require(audit.is_relative_to(root) and sha(audit) == limits["audit_sha256"] and
            sha(source) == proof.get("m3_cache_limitation_file_sha256") and
            read_json(source) == read_json(mirror) == limits and
            read_json(provenance).get("m3_cache_provenance_limitations") == limits,
            "M3 cache limitation file, independent audit hash or displayed report provenance differs")
    return {source, mirror, provenance, audit}


def prerequisites(root):
    from scripts.study_v2_final_projection import load

    root = Path(root).resolve()
    output = root / "outputs/study_v2"
    manifest, projected = load(root)
    proof_path = output / "final_projection/verification.json"
    proof = read_json(proof_path)
    require(proof.get("status") in PROJECTION_STATUSES and proof.get("external_api_calls") == 0 and
            proof.get("projection_manifest_sha256") == sha(output / "final_projection/manifest.json") and
            all(proof.get(key) == manifest.get(key) for key in ("parent_run_id", "repeat_run_id", "evaluator_version")),
            "Current passed final projection verification is required")
    require(len(projected["results.jsonl"]) == 1042 and len(projected["main_results.jsonl"]) == 800,
            "Final selected schedule must contain 1042 rows and 800 main answers")
    for name in REPORT_INPUTS:
        require((output / name).is_file(), "Generate complete report first: " + name)
    require(read_json(output / "final_projection_metadata.json") == manifest,
            "Report metadata belongs to another final projection")
    recommendation = read_json(output / "recommendation.json")
    require(recommendation.get("complete") is True and recommendation.get("dataset_provenance_verified") is True and
            recommendation.get("main_answers") == 800 and recommendation.get("control_answers") == 242 and
            recommendation.get("current_generation_run_id") == manifest["parent_run_id"] and
            recommendation.get("fresh_generation_run_id") == manifest["repeat_run_id"] and
            recommendation.get("evaluator_version") == manifest["evaluator_version"],
            "Complete report with current run identities is required")
    report_proof_path = output / "report_verification.json"
    report_proof = read_json(report_proof_path)
    require(report_proof.get("status") == "passed" and report_proof.get("external_api_calls") == 0 and
            report_proof.get("api_ledger_unchanged") is True and
            report_proof.get("summary_means_costs_and_timings_match") is True and
            report_proof.get("main_answers") == 800 and report_proof.get("control_answers") == 242 and
            report_proof.get("total_answers") == 1042 and report_proof.get("questions") == 200 and
            report_proof.get("current_generation_run_id") == manifest["parent_run_id"] and
            report_proof.get("fresh_generation_run_id") == manifest["repeat_run_id"],
            "Current passed final report verification is required")
    input_paths = {root / name for name in manifest["source_inputs"]}
    input_paths.update(check_limitations(root, proof, recommendation, report_proof))
    input_paths.update(check_m3_limitations(root, proof, recommendation, report_proof))
    input_paths.update(output / name for name in REPORT_INPUTS)
    input_paths.update(output / "final_projection" / name for name in manifest["files"])
    input_paths.update((output / "final_projection/manifest.json", proof_path, report_proof_path, root / "config.json"))
    input_paths.update(path for path in (output / "checkpoint_status.json", output / "forecast.json",
                                       root / "data/study_v2/run_lock.json") if path.exists())
    for name in NAMES:
        path = root / "notebooks/study_v2" / name
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        check_gates(notebook, name)
        mirror = output / "notebooks" / name
        require(mirror.read_bytes() == path.read_bytes(), "Source/output notebook mirror differs: " + name)
        input_paths.update((path, mirror))
    return manifest, {str(path.relative_to(root)): sha(path) for path in sorted(input_paths)}


def guard_code(root):
    # This cell is added to output copies only. It does not rewrite source cells.
    return f'''# Offline verification guard: saved report only; no API or subprocess launch.
import sys
from pathlib import Path
_verification_root = Path({str(Path(root).resolve())!r})
sys.path.insert(0, str(_verification_root))
import raglab.api as _verification_api
def _verification_forbidden(*args, **kwargs):
    raise RuntimeError("Offline notebook verification forbids API/subprocess execution")
_verification_api.OpenRouter._request = _verification_forbidden
import raglab.study_v2.report as _verification_report
from raglab.core import read_json as _verification_read_json
def _verification_saved_summary(root, *, require_complete=True):
    if Path(root).resolve() != _verification_root:
        raise ValueError("Report root changed")
    return _verification_read_json(_verification_root / "outputs/study_v2/recommendation.json")
_verification_report.summarize = _verification_saved_summary
import subprocess as _verification_subprocess
_verification_subprocess.run = _verification_forbidden
print("Offline guard active: saved report displayed; external API and subprocess calls blocked")
_verification_decision = _verification_saved_summary(_verification_root)
_verification_projection = _verification_read_json(_verification_root / "outputs/study_v2/final_projection/manifest.json")
_verification_new50 = _verification_projection["fresh_new50_stage"]
print("คำตอบหลักที่เลือกครบ:", _verification_projection["main_count"],
      "= คำตอบเดิม B0/M1/M2", _verification_projection["saved_main_count"],
      "+ M3 ของคำถามเดิม", _verification_projection["parent_m3_main_count"],
      "+ new50 ทั้ง4วิธี", _verification_projection["fresh_main_count"])
print("new50 stage:", _verification_new50["raw"], "คำตอบ /", _verification_new50["graded"],
      "ประเมินแล้ว จาก", _verification_new50["expected"], "; complete =", _verification_new50["complete"])
print("รวมตัวควบคุม", _verification_decision["control_answers"], "รายการ =",
      _verification_projection["selected_trial_count"],
      "รายการทั้งหมด; Saved answer rows ใน Notebook นับรวมตัวควบคุม")
print("ความครบของงานยึด final projection และ new50 stage200; fresh manifest650 เป็นแผนเก่าที่เก็บไว้ ไม่ใช่จำนวนคำตอบที่ยังขาด")
if _verification_decision.get("exact_grade_cache_provenance_complete") is False:
    _verification_limits = _verification_decision["grade_cache_provenance_limitations"]
    print("Structural verification has grader cache provenance limitations:",
          _verification_limits["affected_round_count"], "rounds /",
          _verification_limits["affected_trial_count"], "trials; original raw API strings unavailable")
if _verification_decision.get("exact_m3_cache_provenance_complete") is False:
    _verification_m3_limits = _verification_decision["m3_cache_provenance_limitations"]
    print("Structural verification has M3 cache provenance limitations:",
          _verification_m3_limits["affected_batch_count"], "batches /",
          _verification_m3_limits["affected_trial_count"], "trials (",
          _verification_m3_limits["affected_main_trial_count"], "main /",
          _verification_m3_limits["affected_control_trial_count"], "controls); original raw API strings unavailable")
print("checkpoint/forecast ด้านล่างเป็นประวัติ stage และประมาณการก่อนรัน; ต้นทุนจริงอ่านจากรายงาน final")
'''


def run(root, *, timeout=1200):
    root = Path(root).resolve()
    manifest, before = prerequisites(root)
    destination = root / "outputs/study_v2/verification_notebooks"
    destination.mkdir(parents=True, exist_ok=True)
    os.environ["IPYTHONDIR"] = str(root / "data/ipython")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(root / "data/jupyter-runtime")
    receipts = []
    for name in NAMES:
        path = root / "notebooks/study_v2" / name
        notebook = nbformat.read(path, as_version=4)
        original_sources = [cell.source for cell in notebook.cells]
        notebook.cells.insert(0, nbformat.v4.new_code_cell(guard_code(root)))
        NotebookClient(notebook, timeout=timeout, kernel_name="thai-rag-lab",
                       resources={"metadata": {"path": str(root)}}).execute()
        require([cell.source for cell in notebook.cells[1:]] == original_sources,
                "Source cell text changed during execution")
        require(not any(output.output_type == "error" for cell in notebook.cells if cell.cell_type == "code"
                        for output in cell.get("outputs", [])), "Notebook contains an error output")
        nbformat.write(notebook, destination / name)
        receipts.append({"name": name, "source_sha256": before[str(path.relative_to(root))],
                         "executed_sha256": sha(destination / name), "cells": len(original_sources)})
        print("PASS " + name, flush=True)
    require(all(sha(root / path) == digest for path, digest in before.items()),
            "A saved study, report, or source notebook input changed during execution")
    proof = read_json(root / "outputs/study_v2/final_projection/verification.json")
    receipt = {"status": "passed", "checked_at": datetime.now(timezone.utc).isoformat(),
               "parent_run_id": manifest["parent_run_id"], "repeat_run_id": manifest["repeat_run_id"],
               "evaluator_version": manifest["evaluator_version"], "selected_trials": 1042, "main_trials": 800,
               "external_api_calls": 0, "api_method_blocked": True, "subprocess_launch_blocked": True,
               "report_mode": "display_existing_artifacts_without_recomputing", "inputs_unchanged": True,
               "projection_verification_status": proof["status"],
               "exact_grade_cache_provenance_complete": proof.get("exact_grade_cache_provenance_complete", True),
               "grade_cache_provenance_limitations": proof.get("grade_cache_provenance_limitations"),
               "exact_m3_cache_provenance_complete": proof.get("exact_m3_cache_provenance_complete", True),
               "m3_cache_provenance_limitations": proof.get("m3_cache_provenance_limitations"),
               "input_sha256": before, "notebooks": receipts,
               "semantic_grading_certification": False, "human_reviewed": False}
    write_json(destination / "verification.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.check_only:
        manifest, inputs = prerequisites(root)
        print(json.dumps({"status": "ready", "main_trials": manifest["main_count"], "input_files": len(inputs)}))
    else:
        result = run(root, timeout=args.timeout)
        print(json.dumps({key: result[key] for key in ("status", "main_trials", "external_api_calls", "inputs_unchanged")}))
