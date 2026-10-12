"""Isolated fresh main answers using the unchanged, frozen study-v2 methods.

Old150 means the original QUESTIONS, never the previously saved answers.
Fresh650 = B0/M1/M2 original150 plus all four methods new50. Parent M3
original150 is selected separately by the final projection controller.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raglab.cli import setup
from raglab.core import GoldFacet, TokenCounter, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.database import connect
from raglab.evaluation import retrieval_metrics
from raglab.retrieval import load_index
from raglab.study import budget_status, credits
from raglab.study_v2.base import VERSION, client_for, load_snapshot
from raglab.study_v2.execution import bounded_parallel
from raglab.study_v2.grading import EVALUATOR_VERSION, grade_trial
from raglab.study_v2.runner import Runner

PROTOCOL_VERSION = "fresh-baseline-repeat-v1"
METHODS = ("B0", "M1", "M2", "M3")
PROVIDER_KEYS = ("OPENROUTER_PROVIDERS", "OPENROUTER_ANSWER_PROVIDERS", "OPENROUTER_VISION_PROVIDERS")
CONTROLLER_PATH = "scripts/run_fresh_baselines_v2.py"
MAX_EXECUTION_WORKERS = 12


def repeat_paths(root, repeat_run_id):
    return (Path(root) / "data/study_v2/fresh_baselines" / repeat_run_id,
            Path(root) / "outputs/study_v2/fresh_baselines" / repeat_run_id)


def scheduled_cases(cases, stage):
    if stage == "old150":
        return [(q, m) for q in cases if q["split"] != "new50" for m in METHODS[:3]]
    if stage == "new50":
        return [(q, m) for q in cases if q["split"] == "new50" for m in METHODS]
    if stage == "all":
        return scheduled_cases(cases, "old150") + scheduled_cases(cases, "new50")
    raise ValueError("Unknown fresh-answer stage")


def api_namespace(repeat_run_id, method, role="answer"):
    if method not in METHODS or role not in {"answer", "rerank"}:
        raise ValueError("Invalid isolated method/role namespace")
    return f"{PROTOCOL_VERSION}:{repeat_run_id}:{method}:{role}"


def validate_parent(root, config):
    """Read-only verification; never relax or overwrite the parent's locks."""
    root = Path(root)
    lock = read_json(root / "data/study_v2/run_lock.json")
    if read_json(root / "data/study_v2/test_lock.json") != lock:
        raise ValueError("Require the unchanged parent test lock")
    if asdict(config) != lock["config"] or config.max_batch_usd > 30:
        raise ValueError("Fresh answers must use frozen config and the cumulative US$30 cap")
    providers = {k: os.environ.get(k, "") for k in PROVIDER_KEYS}
    if providers != lock["providers"]:
        raise ValueError("Frozen provider routing changed")
    for name, expected in lock["source_hashes"].items():
        if digest((root / name).read_text(encoding="utf-8")) != expected:
            raise ValueError("Parent frozen source changed: " + name)
        if digest((root / "data/study_v2/source_snapshot" / name).read_text(encoding="utf-8")) != expected:
            raise ValueError("Parent source snapshot changed: " + name)
    for name, expected in read_json(root / "data/study_v2/protected_original.json").items():
        if digest((root / name).read_bytes().hex()) != expected:
            raise ValueError("Protected original artifact changed: " + name)
    snapshot = load_snapshot(root)
    cases = snapshot["questions"]
    if snapshot["run_id"] != lock["run_id"] or len(cases) != 200:
        raise ValueError("Freeze the parent's exact original150+new50 dataset before fresh answers")
    if Counter(q["split"] for q in cases) != {"dev": 30, "test": 120, "new50": 50}:
        raise ValueError("Unexpected frozen200 question splits")
    if len({q["question_id"] for q in cases}) != 200:
        raise ValueError("Duplicate frozen question IDs")
    original_cases = [q for q in cases if q["split"] != "new50"]
    if digest(original_cases) != lock["audited_original_hash"]:
        raise ValueError("Original150 effective references changed")
    original_conversations = {q["conversation_id"] for q in original_cases if q["conversation_id"]}
    new_conversations = {q["conversation_id"] for q in cases if q["split"] == "new50" and q["conversation_id"]}
    if original_conversations & new_conversations:
        raise ValueError("New50 conversations must not share original150 history")
    groups = defaultdict(list)
    for case in cases:
        groups[case["conversation_id"] or case["question_id"]].append(case)
    if any(sorted(q["turn_index"] for q in group) != list(range(1, len(group) + 1)) for group in groups.values()):
        raise ValueError("Frozen conversation groups need sequential actual turns")
    return lock, snapshot


def manifest_for(root, config, workers=MAX_EXECUTION_WORKERS):
    lock, snapshot = validate_parent(root, config)
    if type(workers) is not int or not 1 <= workers <= MAX_EXECUTION_WORKERS:
        raise ValueError("Fresh execution workers must be an integer from 1 through 12")
    manifest = {
        "protocol_version": PROTOCOL_VERSION, "parent_run_id": lock["run_id"],
        "parent_lock_hash": digest(lock), "parent_study_hash": snapshot["study_hash"],
        "parent_snapshot_hash": digest(snapshot), "corpus_hash": snapshot["corpus_hash"],
        "question_hash": digest(snapshot["questions"]),
        "case_hashes": {q["question_id"]: digest(q) for q in snapshot["questions"]},
        "config": asdict(config), "providers": lock["providers"], "workers": workers,
        "parent_workers": lock["workers"], "execution_workers": workers,
        "maximum_execution_workers": MAX_EXECUTION_WORKERS,
        "execution_concurrency_difference": "Fresh independent conversation jobs may use more workers than parent; each method/conversation turn remains sequential, M3 rerank workers remain 2, and shared atomic preparation-v1 budget reservations remain unchanged",
        "latency_comparison_limitation": "Parent and fresh response durations can be affected by their different execution load; worker count is reported separately from method algorithms",
        "parent_source_hashes": lock["source_hashes"],
        "controller_source_hash": digest((Path(root) / CONTROLLER_PATH).read_text(encoding="utf-8")),
        "evaluator_version": EVALUATOR_VERSION,
        "expected_stage_counts": {"old150": 450, "new50": 200}, "expected_total": 650,
        "schedule": [{"question_id": q["question_id"], "method": m,
                      "stage": "new50" if q["split"] == "new50" else "old150"}
                     for q, m in scheduled_cases(snapshot["questions"], "all")],
        "generation_policy": "fresh API answers; resume only own repeat-run checkpoints; never import prior answers",
        "cache_policy": "new repeat run and per-method answer/rerank namespaces; resume caches only within that namespace",
        "history_policy": "own actual repeat-run/method/conversation turns; no competitor, gold or judge feedback",
        "grade_cache_policy": "unchanged blinded evaluator; exact equal-input judge caches may be reused and are recorded",
        "api_phases": {"answer": "v2_answer", "rerank": "v2_rerank", "judge": "study_v2_judge_*"},
        "namespace_template": VERSION + ":" + PROTOCOL_VERSION + ":{repeat_run_id}:{method}:{answer|rerank}",
        "selection_policy": "all scheduled answers, no selection or rewriting by score",
        "legacy_controls_policy": "not rerun; paired only with saved legacy main answers",
        "api_batch": "preparation-v1", "forecast_buffer": 1.5, "forecast_margin_usd": .25,
        "human_reviewed": False,
    }
    manifest["repeat_run_id"] = digest(manifest)[:20]
    manifest["run_id"] = manifest["repeat_run_id"]
    return manifest, snapshot["questions"]


def prepare(root, config, workers=MAX_EXECUTION_WORKERS):
    manifest, cases = manifest_for(root, config, workers)
    parent = Path(root) / "data/study_v2/fresh_baselines"
    active = parent / "active_repeat.json"
    identity = {"repeat_run_id": manifest["repeat_run_id"], "protocol_hash": digest(manifest)}
    if active.exists() and read_json(active) != identity:
        raise ValueError("Fresh controller/data changed after freeze; retain the prior repeat and explicitly version the protocol")
    data, out = repeat_paths(root, manifest["repeat_run_id"])
    target = data / "manifest.json"
    source_copy = data / "source_snapshot" / CONTROLLER_PATH
    text = (Path(root) / CONTROLLER_PATH).read_text(encoding="utf-8")
    if target.exists():
        if read_json(target) != manifest or not source_copy.exists() or source_copy.read_text(encoding="utf-8") != text:
            raise ValueError("Frozen repeat manifest/controller snapshot changed")
    else:
        write_json(target, manifest)
        source_copy.parent.mkdir(parents=True, exist_ok=True)
        source_copy.write_text(text, encoding="utf-8")
    write_json(active, identity)
    if not (out / "manifest.json").exists():
        write_json(out / "manifest.json", {**manifest, "protocol_hash": digest(manifest),
                   "complete": False, "raw_count": 0, "graded_count": 0, "stage_counts": {}})
    else:
        saved = read_json(out / "manifest.json")
        if any(saved.get(k) != v for k, v in manifest.items()) or saved.get("protocol_hash") != digest(manifest):
            raise ValueError("Published repeat manifest differs from frozen protocol")
    return manifest, cases


def get_raw(run_id, method=None, qid=None):
    with connect() as db:
        if method is not None:
            row = db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s AND method=%s AND question_id=%s",
                             (run_id, method, qid)).fetchone()
            return row[0] if row else None
        return [r[0] for r in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s ORDER BY question_id,method", (run_id,)).fetchall()]


def get_grades(run_id):
    with connect() as db:
        rows = db.execute("SELECT method,question_id,payload,answer_hash,gold_hash FROM raglab.study_grades WHERE run_id=%s AND evaluator_version=%s",
                          (run_id, EVALUATOR_VERSION)).fetchall()
    return {(r[0], r[1]): {"payload": r[2], "answer_hash": r[3], "gold_hash": r[4]} for r in rows}


def get_grade(run_id, method, qid):
    with connect() as db:
        row = db.execute("SELECT payload,answer_hash,gold_hash FROM raglab.study_grades WHERE run_id=%s AND method=%s AND question_id=%s AND evaluator_version=%s",
                         (run_id, method, qid, EVALUATOR_VERSION)).fetchone()
    return {"payload": row[0], "answer_hash": row[1], "gold_hash": row[2]} if row else None


def validate_raw(row, case, method, manifest):
    expected = {"run_id": manifest["repeat_run_id"], "repeat_run_id": manifest["repeat_run_id"],
                "parent_run_id": manifest["parent_run_id"], "method": method,
                "question_id": case["question_id"], "question": case["question"],
                "case_hash": digest(case), "generation_protocol_hash": digest(manifest),
                "generation_source": "fresh_baseline_repeat",
                "answer_namespace": VERSION + ":" + api_namespace(manifest["repeat_run_id"], method)}
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Fresh-answer checkpoint has different inputs or belongs to another run")
    if row.get("answer_hash") != digest(row["answer"]):
        raise ValueError("Fresh raw answer hash changed")
    return row


def save_raw(root, manifest, row):
    from psycopg.types.json import Jsonb
    key = (manifest["repeat_run_id"], row["method"], row["question_id"])
    with connect() as db:
        db.execute("INSERT INTO raglab.study_trials(run_id,method,question_id,payload) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING", (*key, Jsonb(row)))
        saved = db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s AND method=%s AND question_id=%s", key).fetchone()[0]
    if saved != row:
        raise ValueError("Conflicting fresh raw checkpoint; original saved response retained")
    write_json(repeat_paths(root, key[0])[1] / "raw_trials" / key[1] / (key[2] + ".json"), saved)


def grade_saved(root, config, manifest, case, row, units):
    from psycopg.types.json import Jsonb
    answer_hash = digest({k: row[k] for k in ("answer", "context", "history_visible", "memory", "question")})
    gold_hash = digest(case)
    existing = get_grade(manifest["repeat_run_id"], row["method"], row["question_id"])
    if existing:
        if (existing["answer_hash"], existing["gold_hash"]) != (answer_hash, gold_hash):
            raise ValueError("Answer/reference changed beneath a fresh grading checkpoint")
        result = existing["payload"]
    else:
        result = grade_trial(root, config, case, row, units)
        if result["evaluator_version"] != manifest["evaluator_version"]:
            raise ValueError("Fresh evaluation version differs from frozen protocol")
        key = (manifest["repeat_run_id"], row["method"], row["question_id"], EVALUATOR_VERSION)
        with connect() as db:
            db.execute("INSERT INTO raglab.study_grades(run_id,method,question_id,evaluator_version,answer_hash,gold_hash,payload) VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                       (*key, answer_hash, gold_hash, Jsonb(result)))
            saved = db.execute("SELECT payload,answer_hash,gold_hash FROM raglab.study_grades WHERE run_id=%s AND method=%s AND question_id=%s AND evaluator_version=%s", key).fetchone()
        if saved != (result, answer_hash, gold_hash):
            raise ValueError("Conflicting fresh grade checkpoint; saved evaluation retained")
    if result.get("evaluator_version") != manifest["evaluator_version"] or result.get("answer_hash") != digest(row["answer"]) or result.get("case_hash") != gold_hash:
        raise ValueError("Fresh grading payload provenance differs from its actual answer/reference")
    write_json(repeat_paths(root, manifest["repeat_run_id"])[1] / "grades" / row["method"] / (row["question_id"] + ".json"), result)
    return result


def export_results(root, manifest, cases):
    out = repeat_paths(root, manifest["repeat_run_id"])[1]
    raw, grades = get_raw(manifest["repeat_run_id"]), get_grades(manifest["repeat_run_id"])
    expected = {(m, q["question_id"]): q for q, m in scheduled_cases(cases, "all")}
    if len(raw) != len({(r["method"], r["question_id"]) for r in raw}):
        raise ValueError("Duplicate fresh main records")
    graded = []
    for row in raw:
        key = (row["method"], row["question_id"])
        if key not in expected:
            raise ValueError("Unscheduled row entered fresh650 outputs")
        validate_raw(row, expected[key], key[0], manifest)
        write_json(out / "raw_trials" / key[0] / (key[1] + ".json"), row)
        record = grades.get(key)
        if record:
            if record["answer_hash"] != digest({k: row[k] for k in ("answer", "context", "history_visible", "memory", "question")}) or record["gold_hash"] != digest(expected[key]):
                raise ValueError("Fresh export grade does not match its actual answer/reference")
            g = record["payload"]
            if g.get("evaluator_version") != manifest["evaluator_version"] or g.get("answer_hash") != digest(row["answer"]) or g.get("case_hash") != digest(expected[key]):
                raise ValueError("Fresh export grader payload provenance differs")
            write_json(out / "grades" / key[0] / (key[1] + ".json"), g)
            graded.append({**row, "ai_grade": g["grade"], "judge_usage": g["judge_usage"],
                "grade_rounds": g["rounds"], "grade_needs_review": g["needs_review"],
                "grade_review_reason": g["reason"], "evaluator_version": g["evaluator_version"],
                "grade_prior_reference_conflict_resolved": g.get("prior_reference_conflict_resolved", False)})
    write_jsonl(out / "raw_results.jsonl", raw)
    write_jsonl(out / "results.jsonl", graded)
    stage_counts = {}
    for stage in ("old150", "new50"):
        keys = {(m, q["question_id"]) for q, m in scheduled_cases(cases, stage)}
        nr = sum((r["method"], r["question_id"]) in keys for r in raw)
        ng = sum((r["method"], r["question_id"]) in keys for r in graded)
        stage_counts[stage] = {"expected": len(keys), "raw": nr, "graded": ng, "complete": nr == ng == len(keys)}
    complete = len(raw) == len(graded) == manifest["expected_total"]
    state = {**manifest, "protocol_hash": digest(manifest), "complete": complete,
             "raw_count": len(raw), "graded_count": len(graded), "stage_counts": stage_counts,
             "grade_needs_review": sum(r["grade_needs_review"] for r in graded),
             "completion_is_not_semantic_acceptance": True}
    write_json(out / "manifest.json", state)
    return raw, graded, state


def estimate_remaining(manifest, raw, grades, parent_raw, parent_grades, pilot):
    means, judge = pilot["generation_mean_usd"], float(pilot["grade_mean_usd"])
    if any(not math.isfinite(float(means[m])) or means[m] < 0 for m in METHODS) or not math.isfinite(judge) or judge <= 0:
        raise ValueError("Invalid saved pilot cost estimate")
    done = {(r["method"], r["question_id"]) for r in raw}
    scheduled = {(s["method"], s["question_id"]) for s in manifest["schedule"]}
    if len(done) != len(raw) or not done <= scheduled or not set(grades) <= done:
        raise ValueError("Unexpected fresh checkpoints in the cost forecast")
    remaining = [s for s in manifest["schedule"] if (s["method"], s["question_id"]) not in done]
    fresh_generation = sum(float(means[s["method"]]) for s in remaining)
    fresh_grading = (manifest["expected_total"] - len(grades)) * judge
    parent_original_m3 = [r for r in parent_raw if r["method"] == "M3" and r["split"] != "new50"]
    pending_m3 = max(0, 150 - len(parent_original_m3))
    parent_m3_generation = pending_m3 * float(means["M3"])
    parent_m3_grading = (pending_m3 + sum((r["method"], r["question_id"]) not in parent_grades for r in parent_original_m3)) * judge
    legacy_pending = sum(r.get("generation_source") == "reused_v1" and (r["method"], r["question_id"]) not in parent_grades for r in parent_raw)
    legacy_grading = legacy_pending * judge
    estimate = fresh_generation + fresh_grading + parent_m3_generation + parent_m3_grading + legacy_grading
    return {"fresh_generation_usd": fresh_generation, "fresh_grading_usd": fresh_grading,
            "parent_remaining_m3_original_generation_usd": parent_m3_generation,
            "parent_remaining_m3_original_grading_usd": parent_m3_grading,
            "conservative_optional_legacy_regrading_usd": legacy_grading,
            "conservative_legacy_pending_grades": legacy_pending, "remaining_fresh_answers": len(remaining),
            "remaining_fresh_grades": manifest["expected_total"] - len(grades),
            "estimated_remaining_usd": estimate,
            "remaining_with_50pct_buffer_usd": estimate * manifest["forecast_buffer"] + manifest["forecast_margin_usd"],
            "pilot_checked_at": pilot.get("checked_at"), "estimate_is_not_a_price_guarantee": True}


def preflight(root, config, manifest):
    raw, grades = get_raw(manifest["repeat_run_id"]), get_grades(manifest["repeat_run_id"])
    forecast = estimate_remaining(manifest, raw, grades, get_raw(manifest["parent_run_id"]),
                                  get_grades(manifest["parent_run_id"]), read_json(Path(root) / "outputs/study_v2/forecast.json"))
    balance, budget = credits(), budget_status(root, config)
    safe = forecast["remaining_with_50pct_buffer_usd"]
    result = {**forecast, **balance, "budget": budget,
              "within_cap": budget["remaining_cap_usd"] >= safe,
              "enough_credit": balance["remaining_credits_usd"] >= safe,
              "suggested_topup_usd": round(max(0, safe - balance["remaining_credits_usd"]), 2)}
    write_json(repeat_paths(root, manifest["repeat_run_id"])[1] / "forecast.json", result)
    return result


def run_stage(root, config, manifest, cases, stage):
    out = repeat_paths(root, manifest["repeat_run_id"])[1]
    units = {u["unit_id"]: u for u in read_json(Path(root) / "data/corpus.json")["units"]}
    selected = scheduled_cases(cases, "all" if stage == "grade" else stage)
    if stage == "grade":
        case_map = {q["question_id"]: q for q in cases}
        jobs = [{"job_id": r["method"] + ":" + r["question_id"], "row": r} for r in get_raw(manifest["repeat_run_id"])]
        def work(job):
            row = job["row"]
            validate_raw(row, case_map[row["question_id"]], row["method"], manifest)
            grade_saved(root, config, manifest, case_map[row["question_id"]], row, units)
    else:
        index = load_index(root, config, glossary_path=Path(root) / "data/study_v1/glossary.jsonl", allow_ai_verified=True)
        counter = TokenCounter(config.answer_model, Path(root) / "data/tokenizers")
        groups = defaultdict(list)
        for case, method in selected:
            groups[case["conversation_id"] or case["question_id"]].append((case, method))
        jobs = [{"job_id": key, "pairs": pairs} for key, pairs in sorted(groups.items())]
        legacy = {(r["method"], r["question_id"]): r for r in read_jsonl(Path(root) / "outputs/study_v1/results.jsonl")}
        legacy_run_id = read_json(Path(root) / "data/study_v1/run_lock.json")["run_id"]
        def work(job):
            order = sorted({method for _, method in job["pairs"]})
            random.Random(config.seed + int(digest(job["job_id"])[:8], 16)).shuffle(order)
            for method in order:
                for case in sorted((q for q, m in job["pairs"] if m == method), key=lambda q: q["turn_index"]):
                    row = get_raw(manifest["repeat_run_id"], method, case["question_id"])
                    if row is None:
                        # This call receives only the question and its own actual prior turns.
                        client = client_for(root, config, "v2_answer", api_namespace(manifest["repeat_run_id"], method))
                        ranker = client_for(root, config, "v2_rerank", api_namespace(manifest["repeat_run_id"], method, "rerank")) if method == "M3" else None
                        runner = Runner(index, client, counter, config, manifest["repeat_run_id"], rerank_client=ranker)
                        raw = runner.ask(job["job_id"], case["question"], method, turn_index=case["turn_index"])
                        reference = SimpleNamespace(answerable=case["grounding"] in {"corpus", "mixed"}, facets=[GoldFacet.model_validate(f) for f in case["facets"]])
                        old = legacy.get((method, case["question_id"]))
                        row = {**raw, "question_id": case["question_id"], "conversation_id": case["conversation_id"],
                            "method": method, "split": case["split"], "category": case["category"], "group_id": case["group_id"],
                            "grounding": case["grounding"], "metrics": retrieval_metrics(raw["ranking"], index.by_id, [index.by_id[c] for c in raw["context_ids"]], reference),
                            "verification_status": "ai_evaluated", "human_reviewed": False, "status": "ok",
                            "run_id": manifest["repeat_run_id"], "repeat_run_id": manifest["repeat_run_id"], "parent_run_id": manifest["parent_run_id"],
                            "study_hash": manifest["parent_study_hash"], "case_hash": digest(case),
                            "generation_source": "fresh_baseline_repeat", "generation_protocol_hash": digest(manifest),
                            "answer_hash": digest(raw["answer"]), "answer_namespace": VERSION + ":" + api_namespace(manifest["repeat_run_id"], method),
                            "rerank_namespace": VERSION + ":" + api_namespace(manifest["repeat_run_id"], method, "rerank") if method == "M3" else None,
                            "generation_paid_usd_this_study": raw["usage"]["paid_cost_usd"], "source_generation_paid_usd": raw["usage"]["paid_cost_usd"],
                            "legacy_comparison": {"source_run_id": legacy_run_id, "source_answer_hash": digest(old["answer"]),
                                                  "old_ai_grade_for_saved_answer": old["ai_grade"], "grade_belongs_to_saved_legacy_answer_not_fresh_answer": True} if old else None}
                        save_raw(root, manifest, row)
                    validate_raw(row, case, method, manifest)
                    result = grade_saved(root, config, manifest, case, row, units)
                    print(f"Fresh {method}/{case['question_id']} grade={result['grade']['correctness_completeness_0_4']} review={result['needs_review']}", flush=True)
    try:
        bounded_parallel(jobs, work, manifest["workers"])
    finally:
        _, _, state = export_results(root, manifest, cases)
    if stage != "grade" and not state["stage_counts"][stage]["complete"]:
        raise ValueError("Fresh stage still has missing raw answers or current grades")
    if stage == "grade" and not state["complete"]:
        raise ValueError("Fresh grade stage requires all650 scheduled raw answers and current grades")
    write_json(out / (stage + "_status.json"), {"complete": True, "stage": stage, "repeat_run_id": manifest["repeat_run_id"], "stage_counts": state["stage_counts"]})
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "preflight", "old150", "new50", "grade", "export", "all"])
    parser.add_argument("--workers", type=int, default=MAX_EXECUTION_WORKERS)
    args = parser.parse_args()
    root, config = setup(Path(__file__).resolve().parents[1])
    manifest, cases = prepare(root, config, args.workers)
    out = repeat_paths(root, manifest["repeat_run_id"])[1]
    print("Fresh repeat run " + manifest["repeat_run_id"], flush=True)
    if args.stage == "prepare":
        print("Frozen protocol; no API requests made", flush=True)
        return
    if args.stage == "export":
        _, _, state = export_results(root, manifest, cases)
        print(state["complete"], flush=True)
        return
    try:
        write_json(out / "status.json", {"status": "running", "stage": args.stage, "repeat_run_id": manifest["repeat_run_id"]})
        # Local schema already exists; this additive initializer never alters saved trials.
        from raglab.study_v2.experiment import initialize
        initialize(root)
        forecast = preflight(root, config, manifest)
        print(forecast, flush=True)
        if not forecast["within_cap"] or not forecast["enough_credit"]:
            write_json(out / "status.json", {"status": "budget_or_credit_checkpoint", "stage": args.stage, "repeat_run_id": manifest["repeat_run_id"], "forecast": forecast})
            return
        if args.stage == "preflight":
            write_json(out / "status.json", {"status": "complete", "stage": args.stage, "repeat_run_id": manifest["repeat_run_id"]})
            return
        for stage in (("old150", "new50", "grade") if args.stage == "all" else (args.stage,)):
            # Revalidate frozen sources, inputs and routing before each paid stage.
            current, _ = prepare(root, config, args.workers)
            if current != manifest:
                raise ValueError("Fresh protocol changed before execution")
            run_stage(root, config, manifest, cases, stage)
        write_json(out / "status.json", {"status": "complete", "stage": args.stage, "repeat_run_id": manifest["repeat_run_id"]})
    except Exception as exc:
        write_json(out / "status.json", {"status": "checkpointed_error", "stage": args.stage, "repeat_run_id": manifest["repeat_run_id"], "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
