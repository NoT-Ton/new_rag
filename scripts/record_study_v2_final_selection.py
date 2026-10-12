"""Record user-confirmed saved450 selection; never alters frozen protocols/data."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import digest, read_json, write_json
from scripts.study_v2_final_projection import file_sha, require

def record(root):
    root = Path(root)
    lock = read_json(root / "data/study_v2/run_lock.json")
    snapshot = read_json(root / "data/study_v2/snapshot.json")
    confirm_path = root / "data/study_v2/scope_confirmations/reuse_saved450_confirmation.json"
    confirmation = read_json(confirm_path)
    repeat = read_json(root / "data/study_v2/fresh_baselines/active_repeat.json")["repeat_run_id"]
    protocol_path = root / "data/study_v2/fresh_baselines" / repeat / "manifest.json"
    protocol = read_json(protocol_path)
    require(confirmation["parent_run_id"] == lock["run_id"] == snapshot["run_id"] and
            confirmation["new50_run_id"] == repeat and confirmation["snapshot_hash"] == digest(snapshot),
            "User confirmation does not bind the current frozen run")
    result = {"version": "user-confirmed-saved450-parent150-fresh-new200-v1",
        "authority": "Latest explicit human clarification: saved450 are included from the start",
        "parent_run_id": lock["run_id"], "repeat_run_id": repeat,
        "saved_original_run_id": confirmation["saved_original_run_id"],
        "snapshot_hash": digest(snapshot), "question_hash": digest(snapshot["questions"]),
        "parent_lock_hash": digest(lock), "protocol_hash": digest(protocol),
        "protocol_manifest_sha256": file_sha(protocol_path),
        "user_confirmation_path": confirm_path.relative_to(root).as_posix(), "user_confirmation_sha256": file_sha(confirm_path),
        "expected_main": {"saved_original_baselines": 450, "parent_original_M3": 150, "fresh_new50_all_methods": 200, "total": 800},
        "expected_controls": {"saved_legacy": 174, "parent_M3": 68, "total": 242},
        "expected_selected_total": 1042, "same_answer_old_current_grade_comparison": 624,
        "fresh_required_stage": "new50", "fresh_required_stage_raw": 200, "fresh_required_stage_graded": 200,
        "full650_fresh_completion_required": False,
        "immutable_fresh650_protocol_unchanged": True,
        "supersedes_selection_in": "data/study_v2/final_protocol_metadata.json",
        "superseded_protocol_metadata_preserved": True,
        "unnecessary_fresh_original150_rows": {"policy": "Preserve all raw/grades/PG records; exclude from main/controls/grade comparison; all paid expense remains cumulative ledger",
            "observed_raw_at_clarification": confirmation["excluded_unnecessary_original_repeat_answers"],
            "cost_already_in_ledger_not_added_again": True},
        "models_prompts_evaluator_retrieval_settings_unchanged": True,
        "execution_concurrency": {"parent_workers": lock["workers"], "fresh_workers": protocol["execution_workers"], "speed_winner_inference_allowed": False},
        "selection_by_score": False, "counts_are_targets_not_completion_claims": True,
        "semantic_grader_certification": False, "human_reviewed": False}
    path = root / "data/study_v2/final_selection.json"
    if path.exists():
        require(read_json(path) == result, "Existing final selection differs; preserve and version it")
    else:
        write_json(path, result)
    write_json(root / "outputs/study_v2/final_selection.json", result)
    previous_path = root / "data/study_v2/final_protocol_metadata.json"
    if previous_path.exists():
        previous = read_json(previous_path)
        metadata = {**previous, "version": "final-study-v2-user-confirmed-saved450-binding-v2",
            "expected_main": result["expected_main"], "expected_selected_fresh_source_total": 200,
            "expected_selected_parent_main_total": 600, "expected_selected_total_including_controls": 1042,
            "fresh_full650_completion_required": False,
            "final_selection_path": path.relative_to(root).as_posix(), "final_selection_sha256": file_sha(path),
            "user_confirmation_path": result["user_confirmation_path"], "user_confirmation_sha256": result["user_confirmation_sha256"],
            "supersedes_previous_selection_metadata_path": previous_path.relative_to(root).as_posix(),
            "previous_selection_metadata_sha256": file_sha(previous_path),
            "unnecessary_fresh_original150_rows": result["unnecessary_fresh_original150_rows"],
            "models_prompts_evaluator_retrieval_settings_unchanged": True,
            "selection_policy": "Human-confirmed saved450 + parent M3original150 + fresh ONLY new50all4=200; no score selection"}
        next_path = root / "data/study_v2/final_protocol_metadata_v2.json"
        if next_path.exists():
            require(read_json(next_path) == metadata, "Current final metadata differs; preserve and version it")
        else:
            write_json(next_path, metadata)
        write_json(root / "outputs/study_v2/final_protocol_metadata_v2.json", metadata)
    return result

if __name__ == "__main__":
    result = record(Path(__file__).resolve().parents[1])
    print({"selection": result["version"], "main_targets": result["expected_main"], "controls": 242, "api_calls": 0})
