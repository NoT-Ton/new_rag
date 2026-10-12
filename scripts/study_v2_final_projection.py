"""Deterministic, hash-bound final view; never generates or chooses by scores.

Main800 = saved450 + parent M3 original150 + fresh new50 all4 (200).
Unnecessary old-question repeat rows remain preserved and excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.study_v2.grading import EVALUATOR_VERSION

VERSION = "final-main-saved450-parent-m3-150-new50-200-v2"
METHODS = ("B0", "M1", "M2", "M3")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(row):
    return row["question_id"], row["method"]


def keyed(rows):
    result = {identity(row): row for row in rows}
    require(len(result) == len(rows), "Duplicate source trial identity")
    return result


def projection_dir(root):
    return Path(root) / "outputs/study_v2/final_projection"


def build(root, repeat_run_id=None):
    root = Path(root)
    snapshot = read_json(root / "data/study_v2/snapshot.json")
    lock = read_json(root / "data/study_v2/run_lock.json")
    require(read_json(root / "data/study_v2/test_lock.json") == lock, "Parent test lock changed")
    parent_id = lock["run_id"]
    require(snapshot["run_id"] == parent_id, "Snapshot belongs to another parent run")
    if repeat_run_id is None:
        repeat_run_id = read_json(root / "data/study_v2/fresh_baselines/active_repeat.json")["repeat_run_id"]
    protocol_path = root / "data/study_v2/fresh_baselines" / repeat_run_id / "manifest.json"
    fresh_out = root / "outputs/study_v2/fresh_baselines" / repeat_run_id
    protocol = read_json(protocol_path)
    completion = read_json(fresh_out / "manifest.json")
    require(repeat_run_id == digest({k:v for k,v in protocol.items() if k not in {"repeat_run_id", "run_id"}})[:20],
            "Immutable fresh protocol repeat-run identity hash differs")
    require(protocol.get("parent_workers") == lock["workers"] and type(protocol.get("execution_workers")) is int and
            1 <= protocol["execution_workers"] <= 12 and protocol.get("workers") == protocol["execution_workers"] and
            protocol.get("maximum_execution_workers") == 12, "Fresh execution concurrency is not its frozen protocol")
    require(protocol["parent_run_id"] == parent_id and protocol["repeat_run_id"] == repeat_run_id,
            "Fresh protocol belongs to another frozen run")
    require(protocol["parent_snapshot_hash"] == digest(snapshot) and protocol["question_hash"] == digest(snapshot["questions"]),
            "Fresh protocol changed the frozen questions")
    new50_status = completion.get("stage_counts", {}).get("new50", {})
    require(new50_status.get("complete") and new50_status.get("expected") == new50_status.get("raw") == new50_status.get("graded") == 200,
            "Fresh new50 stage200 is not complete; full650 completion is intentionally unnecessary")
    selection_path = root / "data/study_v2/final_selection.json"
    selection = read_json(selection_path)
    require(selection["parent_run_id"] == parent_id and selection["repeat_run_id"] == repeat_run_id and
            selection["snapshot_hash"] == digest(snapshot) and selection["protocol_hash"] == digest(protocol) and
            selection["expected_main"] == {"saved_original_baselines": 450, "parent_original_M3": 150, "fresh_new50_all_methods": 200, "total": 800},
            "Final selection does not bind user-confirmed saved450 policy")
    confirmation_path = root / selection["user_confirmation_path"]
    require(file_sha(confirmation_path) == selection["user_confirmation_sha256"], "Explicit human scope confirmation changed")
    require(all(completion.get(k) == v for k, v in protocol.items()) and completion["protocol_hash"] == digest(protocol),
            "Completion manifest differs from immutable fresh protocol")
    cases = keyed([{**q, "method": "case"} for q in snapshot["questions"]])
    require(len(cases) == 200 and Counter(q["split"] for q in snapshot["questions"]) == {"dev": 30, "test": 120, "new50": 50},
            "Need exact original150 + new50 question schedule")
    originals = {q["question_id"] for q in snapshot["questions"] if q["split"] != "new50"}
    news = {q["question_id"] for q in snapshot["questions"] if q["split"] == "new50"}
    fresh_expected = {(qid, m) for qid in originals for m in METHODS[:3]} | {(qid, m) for qid in news for m in METHODS}
    require({(s["question_id"], s["method"]) for s in protocol["schedule"]} == fresh_expected and len(protocol["schedule"]) == 650,
            "Fresh schedule differs from deterministic650")
    parent_out = root / "outputs/study_v2"
    fresh_path, parent_path = fresh_out / "results.jsonl", parent_out / "results.jsonl"
    fresh, parent = keyed(read_jsonl(fresh_path)), keyed(read_jsonl(parent_path))
    fresh_raw_path = fresh_out / "raw_results.jsonl"
    fresh_raw = keyed(read_jsonl(fresh_raw_path))
    controls = {(c["question_id"], c["method"]) for c in snapshot["control_schedule"]}
    matched = {key for key in controls if key[1].startswith("M3_")}
    legacy_controls = controls - matched
    legacy_baselines = {(qid, m) for qid in originals for m in METHODS[:3]}
    parent_m3 = {(qid, "M3") for qid in originals}
    parent_expected = legacy_baselines | legacy_controls | parent_m3 | matched
    require(len(matched) == 68 and len(legacy_controls) == 174, "Unexpected control schedule")
    selected_fresh = {(qid, m) for qid in news for m in METHODS}
    require(set(fresh) <= set(fresh_raw) <= fresh_expected and selected_fresh <= set(fresh) and set(parent) == parent_expected and len(parent) == 842,
            "Source schedule incomplete, duplicated or contains unintended new50 parent answers")
    require(completion["raw_count"] == len(fresh_raw) and completion["graded_count"] == len(fresh) and
            sum(k in selected_fresh for k in fresh_raw) == sum(k in selected_fresh for k in fresh) == 200,
            "Fresh stage/source inventories disagree")
    status_path = fresh_out / "new50_status.json"
    status = read_json(status_path)
    require(status.get("complete") and status.get("stage") == "new50" and status.get("repeat_run_id") == repeat_run_id and
            status.get("stage_counts", {}).get("new50") == new50_status, "Fresh new50 controller status is incomplete or stale")
    input_paths = [selection_path, confirmation_path, protocol_path, fresh_out / "manifest.json", status_path, fresh_raw_path, fresh_path, parent_path,
                   root / "data/study_v2/snapshot.json", root / "data/study_v2/run_lock.json", root / "data/study_v2/test_lock.json"]
    from scripts.study_v2_serialization_proof import extension_binding
    serialization = extension_binding(root, lock)
    if serialization:
        input_paths.extend(root / name for name in serialization["source_inputs"])
    source_curation = None
    for name in ("data/study_v2/final_protocol_metadata.json", "data/study_v2/final_protocol_metadata_v2.json", "outputs/study_v2/new50_authoring_verification.json",
                 "data/study_v2/new50_source_curation_manifest.json"):
        path = root / name
        if path.exists():
            input_paths.append(path)
    metadata_path = root / "data/study_v2/final_protocol_metadata_v2.json"
    if metadata_path.exists():
        metadata = read_json(metadata_path)
        require(metadata["parent_run_id"] == parent_id and metadata["repeat_run_id"] == repeat_run_id and
                metadata["fresh_protocol_hash"] == digest(protocol) and metadata["frozen_snapshot_hash"] == digest(snapshot),
                "Final protocol metadata binds another frozen experiment")
        require(metadata["expected_main"] == selection["expected_main"] and metadata["final_selection_sha256"] == file_sha(selection_path),
                "Final protocol metadata retains a superseded answer selection")
    curation_path = root / "data/study_v2/new50_source_curation_manifest.json"
    if curation_path.exists():
        curation = read_json(curation_path)
        require(curation["parent_run_id"] == parent_id and curation["test_lock_hash"] == digest(lock) and
                curation["published_new50_hash"] == digest([q for q in snapshot["questions"] if q["split"] == "new50"]) and
                curation["frozen_snapshot_file_hash"] == digest(snapshot) and curation["human_reviewed"] is False and
                curation["blanket_semantic_certification"] is False, "New50 source curation does not bind the frozen source-only question set")
        source_curation = {"path": curation_path.relative_to(root).as_posix(), "sha256": file_sha(curation_path),
            "version": curation["version"], "review_status": curation["review_status"], "counts": curation["counts"],
            "published_new50_hash": curation["published_new50_hash"], "human_reviewed": False,
            "blanket_semantic_certification": False, "limitations": curation["limitations"]}
    def select(source, source_out, source_file, key, run_id, kind, role):
        row = source[key]
        require(row.get("run_id") == run_id and row.get("evaluator_version") == EVALUATOR_VERSION,
                "Source result has another run or stale evaluator")
        require(row.get("status") == "ok" and row.get("ai_grade") is not None and row.get("grade_rounds"),
                "Missing actual answer/current grading")
        raw_path = source_out / "raw_trials" / key[1] / (key[0] + ".json")
        grade_path = source_out / "grades" / key[1] / (key[0] + ".json")
        raw, grade = read_json(raw_path), read_json(grade_path)
        require(identity(raw) == key and raw.get("run_id") == run_id and all(row.get(k) == v for k, v in raw.items()),
                "Result rewrites its immutable source raw trial")
        require(grade.get("evaluator_version") == EVALUATOR_VERSION and row["ai_grade"] == grade["grade"] and
                row["grade_rounds"] == grade["rounds"] and row["judge_usage"] == grade["judge_usage"] and
                row["grade_needs_review"] == grade["needs_review"] and row.get("grade_review_reason") == grade.get("reason") and
                bool(row.get("grade_prior_reference_conflict_resolved")) == bool(grade.get("prior_reference_conflict_resolved")),
                "Result differs from saved source grade/review/resolution labels")
        case = cases[(key[0], "case")]
        require(row["question"] == case["question"] and row["split"] == case["split"], "Source question identity changed")
        if kind == "fresh_repeat":
            require(not row.get("reused_from_run") and row.get("old_ai_grade") is None and
                    row.get("generation_source") == "fresh_baseline_repeat" and
                    row.get("generation_protocol_hash") == digest(protocol) and row.get("case_hash") == digest({k:v for k,v in case.items() if k != "method"}),
                    "Fresh actual answer imported legacy output or has a different protocol/reference")
        elif kind == "legacy_regraded":
            require(bool(row.get("reused_from_run")) and row.get("old_ai_grade") is not None, "Legacy rows lost their historical grade/provenance")
        else:
            require(not row.get("reused_from_run"), "Parent M3 main/control is an imported answer")
        selected = deepcopy(row)
        selected["projection_provenance"] = {
            "version": VERSION, "source_run_id": run_id, "source_kind": kind, "role": role,
            "source_result_path": source_file.relative_to(root).as_posix(), "source_row_hash": digest(row),
            "source_raw_path": raw_path.relative_to(root).as_posix(), "source_raw_sha256": file_sha(raw_path), "source_raw_hash": digest(raw),
            "source_grade_path": grade_path.relative_to(root).as_posix(), "source_grade_sha256": file_sha(grade_path), "source_grade_hash": digest(grade),
            "answer_hash": digest(row["answer"]), "selection_basis": "frozen question/method/source schedule only; never score"}
        return selected
    main = [select(fresh, fresh_out, fresh_path, k, repeat_run_id, "fresh_repeat", "main") for k in sorted(selected_fresh)]
    main += [select(parent, parent_out, parent_path, k, parent_id, "parent_current", "main") for k in sorted(parent_m3)]
    main += [select(parent, parent_out, parent_path, k, parent_id, "legacy_regraded", "main") for k in sorted(legacy_baselines)]
    main.sort(key=identity)
    matched_rows = [select(parent, parent_out, parent_path, k, parent_id, "parent_current", "matched_m3_control") for k in sorted(matched)]
    old_main = [row for row in main if row.get("reused_from_run")]
    old_controls = [select(parent, parent_out, parent_path, k, parent_id, "legacy_regraded", "legacy_control") for k in sorted(legacy_controls)]
    files = {"main_results.jsonl": main, "matched_controls.jsonl": matched_rows, "legacy_baselines.jsonl": old_main,
             "legacy_controls.jsonl": old_controls, "results.jsonl": main + matched_rows + old_controls, "legacy_results.jsonl": old_main + old_controls}
    out = projection_dir(root)
    manifest = {"version": VERSION, "complete": True, "parent_run_id": parent_id, "repeat_run_id": repeat_run_id,
        "evaluator_version": EVALUATOR_VERSION, "question_hash": digest(snapshot["questions"]), "protocol_hash": digest(protocol),
        "source_inputs": {p.relative_to(root).as_posix(): file_sha(p) for p in input_paths},
        "main_count": 800, "fresh_main_count": 200, "saved_main_count": 450, "parent_main_count": 600, "parent_m3_main_count": 150, "matched_control_count": 68,
        "legacy_baseline_count": 450, "legacy_control_count": 174, "legacy_total": 624,
        "source_parent_count": 842, "source_fresh_count": len(fresh_raw), "source_fresh_graded_count": len(fresh),
        "selected_trial_count": 1042, "fresh_new50_stage": new50_status,
        "final_selection": selection,
        "excluded_extra_repeat_count": len(set(fresh_raw) - selected_fresh),
        "excluded_extra_repeat_graded_count": len(set(fresh) - selected_fresh),
        "excluded_extra_repeat_known_generation_paid_usd": sum(float(fresh_raw[k].get("usage", {}).get("paid_cost_usd", 0)) for k in set(fresh_raw) - selected_fresh),
        "excluded_extra_repeat_known_grading_paid_usd": sum(float(fresh[k].get("judge_usage", {}).get("paid_cost_usd", 0)) for k in set(fresh) - selected_fresh),
        "excluded_extra_repeat_cost_interpretation": "Known saved-response cost is a lower bound; failed/incomplete response reservations and other paid overhead remain cumulative ledger; never added again",
        "excluded_extra_repeat_rows": [{"question_id": k[0], "method": k[1], "raw_row_hash": digest(fresh_raw[k]),
            "graded_row_hash": digest(fresh[k]) if k in fresh else None} for k in sorted(set(fresh_raw) - selected_fresh)],
        "excluded_extra_repeats_preserved": True, "excluded_extra_repeat_costs_already_in_ledger": True,
        "new50_source_curation": source_curation,
        "serialization_extension": serialization,
        "format_only_decoded_selected_answers": sum(any(e.get("format_only_decoding") for e in r.get("usage", {}).get("events", [])) for r in main + matched_rows + old_controls),
        "execution_concurrency": {"parent_workers": lock["workers"], "fresh_execution_workers": protocol["execution_workers"],
            "m3_rerank_workers_per_question": lock.get("m3_rerank_workers", 2),
            "latency_comparison_limitation": protocol.get("latency_comparison_limitation"),
            "different_execution_load": lock["workers"] != protocol["execution_workers"],
            "cross_concurrency_speed_winner_claim_allowed": False},
        "selection_policy": "Deterministic schedule only; all selected answers unchanged; no selection by score",
        "legacy_pairing_policy": "174 legacy controls paired with selected saved450 main baselines;68 M3 controls paired with parent M3original150",
        "main_grading_comparison_policy": "Saved450 main plus174 legacy controls retain old/current grades on exactly the same answers; fresh new200 have no old grade",
        "human_reviewed": False, "semantic_acceptance": False,
        "files": {name: {"count": len(values), "rows_hash": digest(values)} for name, values in files.items()}}
    # Do not silently replace a projection already shared for review.
    if (out / "manifest.json").exists():
        saved = read_json(out / "manifest.json")
        require({k:v for k,v in saved.items() if k != "file_sha256"} == manifest, "Existing projection differs; preserve it and version the export")
        return load(root)
    for name, values in files.items():
        write_jsonl(out / name, values)
    manifest["file_sha256"] = {name: file_sha(out / name) for name in files}
    write_json(out / "manifest.json", manifest)
    return load(root)


def load(root):
    root = Path(root)
    out = projection_dir(root)
    manifest = read_json(out / "manifest.json")
    require(manifest.get("version") == VERSION and manifest.get("complete"), "No complete current final projection")
    require(manifest.get("evaluator_version") == EVALUATOR_VERSION, "Projection grades are stale")
    for name, sha in manifest["source_inputs"].items():
        require(file_sha(root / name) == sha, "Projection source input changed: " + name)
    snapshot = read_json(root / "data/study_v2/snapshot.json")
    require(manifest["parent_run_id"] == snapshot["run_id"] and manifest["question_hash"] == digest(snapshot["questions"]),
            "Projection parent/question identity changed")
    protocol = read_json(root / "data/study_v2/fresh_baselines" / manifest["repeat_run_id"] / "manifest.json")
    require(manifest["repeat_run_id"] == digest({k:v for k,v in protocol.items() if k not in {"repeat_run_id", "run_id"}})[:20] and
            manifest["protocol_hash"] == digest(protocol) and protocol["parent_snapshot_hash"] == digest(snapshot),
            "Projection fresh protocol identity/hash differs")
    selection = read_json(root / "data/study_v2/final_selection.json")
    require(selection == manifest["final_selection"] and manifest["saved_main_count"] == 450 and
            manifest["fresh_main_count"] == 200 and manifest["parent_main_count"] == 600, "Final saved450 selection changed")
    require(file_sha(root / selection["user_confirmation_path"]) == selection["user_confirmation_sha256"], "Explicit human scope confirmation changed")
    from scripts.study_v2_serialization_proof import extension_binding
    current_serialization = extension_binding(root, read_json(root / "data/study_v2/run_lock.json"))
    require(current_serialization == manifest.get("serialization_extension"), "Serialization extension binding changed after projection")
    lock = read_json(root / "data/study_v2/run_lock.json")
    require(protocol.get("parent_workers") == lock["workers"] and type(protocol.get("execution_workers")) is int and
            1 <= protocol["execution_workers"] <= 12 and protocol.get("workers") == protocol["execution_workers"] and
            manifest["execution_concurrency"]["parent_workers"] == lock["workers"] and
            manifest["execution_concurrency"]["fresh_execution_workers"] == protocol["execution_workers"],
            "Projection changed parent/fresh execution concurrency")
    old = {q["question_id"] for q in snapshot["questions"] if q["split"] != "new50"}
    new = {q["question_id"] for q in snapshot["questions"] if q["split"] == "new50"}
    expected_main = {(q["question_id"], m) for q in snapshot["questions"] for m in METHODS}
    controls = {(c["question_id"], c["method"]) for c in snapshot["control_schedule"]}
    expected_matched = {k for k in controls if k[1].startswith("M3_")}
    expected_legacy_main = {(qid, m) for qid in old for m in METHODS[:3]}
    expected_by_file = {"main_results.jsonl": expected_main, "matched_controls.jsonl": expected_matched,
        "legacy_baselines.jsonl": expected_legacy_main, "legacy_controls.jsonl": controls - expected_matched,
        "results.jsonl": expected_main | controls, "legacy_results.jsonl": expected_legacy_main | (controls - expected_matched)}
    files = {}
    source_lookups = {}
    for name, info in manifest["files"].items():
        path = out / name
        require(file_sha(path) == manifest["file_sha256"][name], "Projection JSONL file changed: " + name)
        values = read_jsonl(path)
        require(len(values) == info["count"] and digest(values) == info["rows_hash"], "Projection row bindings changed")
        require(set(keyed(values)) == expected_by_file[name], "Projection file has another question/method schedule")
        for row in values:
            p = row["projection_provenance"]
            fresh = row["question_id"] in new
            source_id = manifest["repeat_run_id"] if fresh else manifest["parent_run_id"]
            role = "main" if row["method"] in METHODS else ("matched_m3_control" if row["method"].startswith("M3_") else "legacy_control")
            require(row["run_id"] == p["source_run_id"] == source_id and p["role"] == role,
                    "Projection source/run/role violates deterministic source selection")
            source_path = p["source_result_path"]
            if source_path not in source_lookups:
                source_lookups[source_path] = keyed(read_jsonl(root / source_path))
            source = source_lookups[source_path][identity(row)]
            require(digest(source) == p["source_row_hash"] and {k:v for k,v in row.items() if k != "projection_provenance"} == source,
                    "Projection changed source answer/grade/cost/history")
            for kind in ("raw", "grade"):
                path = root / p[f"source_{kind}_path"]
                require(file_sha(path) == p[f"source_{kind}_sha256"] and digest(read_json(path)) == p[f"source_{kind}_hash"],
                        "Projection immutable raw/grade source changed")
        files[name] = values
    require(len(files["main_results.jsonl"]) == len(keyed(files["main_results.jsonl"])) == 800,
            "Projection does not contain800 unique main answers")
    return manifest, files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat-run-id")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest, _ = load(root) if args.check_only else build(root, args.repeat_run_id)
    print({k: manifest[k] for k in ("version", "main_count", "fresh_main_count", "parent_m3_main_count", "matched_control_count", "legacy_total")})
