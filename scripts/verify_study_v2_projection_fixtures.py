"""Offline final projection guards on a complete200-question/two-run fixture."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.core import digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.study_v2.grading import EVALUATOR_VERSION
from scripts.study_v2_final_projection import build, load, file_sha
from raglab.study_v2.report import summarize


def prepare(root):
    root = Path(root)
    questions = [{"question_id": f"q{i:03}", "question": f"Question{i}", "category": "definition", "grounding": "corpus",
                  "reference_answer": "Literal source answer", "facets": [], "expected_behavior": "State the source definition",
                  "conversation_id": None, "turn_index": 1, "group_id": "g" + str(i // 5),
                  "split": "dev" if i < 30 else "test" if i < 150 else "new50"} for i in range(200)]
    controls = [{"question_id": q["question_id"], "method": "M1_no_weight"} for q in questions[:150]]
    controls += [{"question_id": q["question_id"], "method": "M2_rank"} for q in questions[:24]]
    controls += [{"question_id": q["question_id"], "method": m} for q in questions[:30] for m in ("M3_no_rerank", "M3_seed_context")]
    controls += [{"question_id": q["question_id"], "method": "M3_no_history"} for q in questions[:8]]
    snapshot = {"run_id": "parent", "questions": questions, "control_schedule": controls}
    lock = {"run_id": "parent", "workers": 4, "m3_rerank_workers": 2}
    write_json(root / "data/study_v1/run_lock.json", {"question_workers": 8})
    write_json(root / "data/study_v2/run_lock.json", lock)
    write_json(root / "data/study_v2/test_lock.json", lock)
    write_json(root / "data/study_v2/snapshot.json", snapshot)
    schedule = [{"question_id": q["question_id"], "method": m} for q in questions
                for m in (("B0", "M1", "M2") if q["split"] != "new50" else ("B0", "M1", "M2", "M3"))]
    protocol = {"parent_run_id": "parent",
                "parent_snapshot_hash": digest(snapshot), "question_hash": digest(questions), "schedule": schedule,
                "parent_workers": 4, "workers": 12, "execution_workers": 12, "maximum_execution_workers": 12,
                "latency_comparison_limitation": "Different parent/fresh execution load; no cross-concurrency speed winner"}
    repeat_run_id = digest(protocol)[:20]
    protocol.update(repeat_run_id=repeat_run_id, run_id=repeat_run_id)
    write_json(root / "data/study_v2/fresh_baselines/active_repeat.json", {"repeat_run_id": repeat_run_id})
    write_json(root / "data/study_v2/fresh_baselines" / repeat_run_id / "manifest.json", protocol)
    fresh_out = root / "outputs/study_v2/fresh_baselines" / repeat_run_id
    write_json(fresh_out / "new50_status.json", {"complete": True,"stage":"new50","repeat_run_id":repeat_run_id,"stage_counts":{"new50":{"expected":200,"raw":200,"graded":200,"complete":True}}})
    write_json(fresh_out / "manifest.json", {**protocol, "protocol_hash": digest(protocol), "complete": False, "raw_count": 297, "graded_count": 297, "stage_counts": {"old150": {"expected":450,"raw":97,"graded":97,"complete":False}, "new50": {"expected":200,"raw":200,"graded":200,"complete":True}}})
    by_id = {q["question_id"]: q for q in questions}
    def save(out, key, fresh):
        qid, m = key
        q = by_id[qid]
        legacy = not fresh and not m.startswith("M3")
        # Different score values must never alter source selection.
        score = (int(qid[1:]) + len(m)) % 5
        raw = {"run_id": repeat_run_id if fresh else "parent", "question_id": qid, "method": m,
               "question": q["question"], "split": q["split"], "status": "ok", "answer": {"answer": f"{m}/{qid}/{'fresh' if fresh else 'parent'}"},
               "generation_source": "fresh_baseline_repeat" if fresh else "reused_v1" if legacy else "new_v2",
               "history_visible": [], "history_before": [], "memory": [], "context_ids": [], "context": "",
               "elapsed_seconds": 1., "estimated_uncached_seconds": 1., "conversation_id": None, "turn_index": 1,
               "history_tokens": 0, "context_tokens": 0, "category": q["category"], "grounding": q["grounding"], "group_id": q["group_id"],
               "usage": {"paid_cost_usd": .01, "logical_cost_usd": .01, "api_calls": 1, "cache_hits": 0},
               "metrics": {k: None for k in ["recall@5", "recall@10", "ndcg@5", "ndcg@10", "context_facet_coverage", "context_evidence_recall", "context_complete_evidence"]}}
        if fresh:
            raw.update(case_hash=digest(q), generation_protocol_hash=digest(protocol))
        if legacy:
            raw.update(reused_from_run="original", old_ai_grade={"correctness_completeness_0_4": 4})
        grade = {"grade": {"correctness_completeness_0_4": score, "citation_support_fraction": 1., "unsupported_claims": 0,
                            "history_accuracy": None, "insufficient_response_correct": None, "reason": "Raw fixture grade unchanged"},
                 "rounds": [{"round": "request_first"}, {"round": "evidence_first"}],
                 "judge_usage": {"paid_cost_usd": .001, "logical_cost_usd": .001}, "needs_review": score == 0, "evaluator_version": EVALUATOR_VERSION}
        write_json(out / "raw_trials" / m / (qid + ".json"), raw)
        write_json(out / "grades" / m / (qid + ".json"), grade)
        return {**raw, "ai_grade": grade["grade"], "grade_rounds": grade["rounds"], "judge_usage": grade["judge_usage"],
                "grade_needs_review": grade["needs_review"], "evaluator_version": EVALUATOR_VERSION}
    selected_schedule = schedule[:97] + schedule[450:]
    fresh = [save(fresh_out, (s["question_id"], s["method"]), True) for s in selected_schedule]
    write_jsonl(fresh_out / "raw_results.jsonl", [read_json(fresh_out / "raw_trials" / r["method"] / (r["question_id"] + ".json")) for r in fresh])
    confirmation_path = root / "data/study_v2/scope_confirmations/reuse_saved450_confirmation.json"
    write_json(confirmation_path, {"parent_run_id":"parent","new50_run_id":repeat_run_id,"snapshot_hash":digest(snapshot)})
    write_json(root / "data/study_v2/final_selection.json", {"user_confirmation_path":confirmation_path.relative_to(root).as_posix(),"user_confirmation_sha256":file_sha(confirmation_path),"parent_run_id":"parent", "repeat_run_id":repeat_run_id,"snapshot_hash":digest(snapshot),"protocol_hash":digest(protocol), "expected_main":{"saved_original_baselines":450,"parent_original_M3":150,"fresh_new50_all_methods":200,"total":800}})
    parent_keys = [(q["question_id"], m) for q in questions[:150] for m in ("B0", "M1", "M2", "M3")]
    parent_keys += [(c["question_id"], c["method"]) for c in controls]
    parent_out = root / "outputs/study_v2"
    parent = [save(parent_out, key, False) for key in parent_keys]
    write_jsonl(fresh_out / "results.jsonl", fresh)
    write_jsonl(parent_out / "results.jsonl", parent)
    original_rows = [deepcopy(r) for r in parent if r.get("reused_from_run")]
    for r in original_rows:
        r["ai_grade"] = r["old_ai_grade"]
    write_jsonl(root / "outputs/study_v1/results.jsonl", original_rows)
    write_jsonl(root / "data/study_v2/audited_original.jsonl", questions[:150])
    return fresh_out, parent_out


def main():
    checks = 0
    with TemporaryDirectory(prefix="rag-final-projection-") as directory:
        root = Path(directory)
        fresh_out, parent_out = prepare(root)
        before = {p: p.read_bytes() for p in [fresh_out / "results.jsonl", parent_out / "results.jsonl"]}
        manifest, files = build(root)
        assert [len(files[n]) for n in ("main_results.jsonl", "matched_controls.jsonl", "legacy_baselines.jsonl", "legacy_controls.jsonl")] == [800, 68, 450, 174]
        assert sum(bool(r.get("reused_from_run")) for r in files["main_results.jsonl"]) == 450
        assert len(files["results.jsonl"]) == 1042 and manifest["excluded_extra_repeat_count"] == 97
        assert all(r["split"] == "new50" for r in files["main_results.jsonl"] if r["run_id"] == manifest["repeat_run_id"])
        assert all(r.get("reused_from_run") for r in files["legacy_results.jsonl"])
        assert all(p.read_bytes() == b for p, b in before.items())
        assert build(root) == (manifest, files), "Safe repeated build changed published projection"
        snapshot = read_json(root / "data/study_v2/snapshot.json")
        class OfflineStore:
            def ledger(self, batch):
                return [{"phase": "v2_answer", "status": "ok", "cost": .01}]
        with patch("raglab.study_v2.base.load_snapshot", return_value=snapshot), \
             patch("raglab.study_v2.base.load_effective_cases", return_value=snapshot["questions"]), \
             patch("raglab.study_v2.base.original_snapshot", return_value={"questions": snapshot["questions"][:150]}), \
             patch("raglab.study_v2.report.open_store", return_value=OfflineStore()), \
             patch("raglab.study_v2.report.plot"):
            decision = summarize(root, require_complete=False)
        assert decision["main_answers"] == 800 and decision["control_answers"] == 242
        assert decision["legacy_baseline_answers"] == 450 and decision["legacy_control_answers"] == 174
        assert decision["quality_claim_allowed"] is False and decision["judge_calibration_passed"] is False
        assert len(read_json(parent_out / "grading_changes.json")) == 624
        assert not (parent_out / "generation_changes.json").exists()
        assert len(read_json(parent_out / "repetition_diagnostics.json")) == 1042
        assert all(s["questions"] == 200 and s["correctness_completeness_0_4"] is None for s in read_json(parent_out / "summary.json")
                   if s["split"] == "overall" and s["method"] in ("B0", "M1", "M2", "M3"))
        assert all(c["fresh_main_used"] is False for c in read_json(parent_out / "legacy_ablation_comparisons.json"))
        assert all(p.read_bytes() == b for p, b in before.items())
        checks += 1
        values = read_jsonl(fresh_out / "results.jsonl")
        values[0]["answer"]["answer"] = "Changed after projection"
        write_jsonl(fresh_out / "results.jsonl", values)
        try:
            load(root)
            raise AssertionError("Source mutation was accepted")
        except ValueError:
            checks += 1
    for problem in ("legacy_import", "missing_parent", "changed_raw", "changed_grade"):
        with TemporaryDirectory(prefix="rag-final-projection-") as directory:
            root = Path(directory)
            fresh_out, parent_out = prepare(root)
            if problem == "legacy_import":
                values = read_jsonl(fresh_out / "results.jsonl")
                values[97]["old_ai_grade"] = {"correctness_completeness_0_4": 4}
                write_jsonl(fresh_out / "results.jsonl", values)
            elif problem == "missing_parent":
                write_jsonl(parent_out / "results.jsonl", read_jsonl(parent_out / "results.jsonl")[:-1])
            else:
                path = fresh_out / ("raw_trials" if problem == "changed_raw" else "grades") / "B0/q150.json"
                value = read_json(path)
                if problem == "changed_raw":
                    value["answer"]["answer"] = "Source raw differs"
                else:
                    value["grade"]["correctness_completeness_0_4"] = 0
                write_json(path, value)
            try:
                build(root)
                raise AssertionError(problem + " accepted")
            except ValueError:
                checks += 1
    print({"status": "passed", "scenarios": checks, "main": 800, "matched_controls": 68, "legacy": 624,
           "score_selection": False, "source_changes": 0, "external_api_calls": 0})


if __name__ == "__main__":
    main()
