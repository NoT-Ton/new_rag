from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import os
from pathlib import Path
import random
from types import SimpleNamespace

from ..core import GoldFacet, TokenCounter, digest, read_json, read_jsonl, write_json, write_jsonl
from ..database import connect
from ..evaluation import retrieval_metrics
from ..retrieval import load_index
from ..study import budget_status, credits, initialize_study, pilot_ids
from .execution import bounded_parallel as parallel
from .base import (VERSION, MAIN_METHODS, M3_CONTROLS, client_for, load_effective_cases,
                   original_snapshot, paths, protect_original)
from .runner import Runner


def initialize(root):
    initialize_study(root)
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS raglab.study_grades (
            run_id text NOT NULL, method text NOT NULL, question_id text NOT NULL,
            evaluator_version text NOT NULL, answer_hash text NOT NULL, gold_hash text NOT NULL,
            payload jsonb NOT NULL, created_at timestamptz DEFAULT now(),
            PRIMARY KEY(run_id,method,question_id,evaluator_version))""")


GENERATION_LOCK_FILES = (
    "raglab/api.py", "raglab/core.py", "raglab/conversation.py",
    "raglab/retrieval.py", "raglab/study_types.py", "raglab/evaluation.py", "raglab/database.py",
    "raglab/study_v2/base.py", "raglab/study_v2/runner.py", "raglab/study_v2/m3.py",
    "raglab/study_v2/execution.py",
)


def validate_development_origin(root, lock):
    """Verify an explicit pre-test revision that preserves generated answers.

    Grader/authoring fixes during dev get a new full lock hash and cache version.
    They may retain the generation run ID only when the archived original lock
    proves every generation source, provider, setting and reference is unchanged.
    ensure_lock still rejects any unrecorded live source change.
    """
    identity = lock["development_origin"]
    if identity["version"] != "pretest-generation-preserving-revision-v1":
        raise ValueError("Unknown development revision protocol")
    archive = (Path(root) / identity["initial_lock_path"]).resolve()
    revisions = (paths(root)[0] / "development_revisions").resolve()
    if not archive.is_relative_to(revisions):
        raise ValueError("Development origin must be an archived local lock")
    initial = read_json(archive)
    if digest(initial) != identity["initial_lock_hash"]:
        raise ValueError("Archived development origin changed")
    if initial["run_id"] != digest({k: v for k, v in initial.items() if k != "run_id"})[:20]:
        raise ValueError("Initial generation lock identity is invalid")
    if initial["run_id"] != identity["run_id"]:
        raise ValueError("Development revision changed the generation identity")
    for name in ("version", "original_study_hash", "audited_original_hash", "config", "workers",
                 "providers", "history_tokens", "m3_rerank_workers", "m3_batch_size", "m3_candidates"):
        if initial[name] != lock[name]:
            raise ValueError("Development revision changed generation protocol: " + name)
    for name in GENERATION_LOCK_FILES:
        if initial["source_hashes"][name] != lock["source_hashes"][name]:
            raise ValueError("Development revision changed generation source: " + name)
    return identity["run_id"]


def source_lock(root, config, workers):
    original = original_snapshot(root)
    cases = load_effective_cases(root)[:150]
    if not (paths(root)[0] / "audited_original.jsonl").exists():
        raise ValueError("Audit original gold before generation")
    source_files = sorted((root / "raglab/study_v2").glob("*.py"))
    source_files = [p for p in source_files if p.name != "report.py"]
    source_files += [root / "raglab" / n for n in
                     ("api.py", "core.py", "conversation.py", "retrieval.py", "study_types.py", "evaluation.py", "database.py")]
    for name in ("audit.py", "grading.py", "questions.py"):
        if not (root / "raglab/study_v2" / name).exists():
            raise ValueError("Complete v2 implementation before lock: " + name)
    if config.candidate_k != 50 or config.rrf_constant != 60 or config.context_tokens != 4096:
        raise ValueError("Study fixes candidate50/RRF60/context4096")
    lock = {"version": VERSION, "original_study_hash": original["study_hash"],
            "audited_original_hash": digest(cases), "config": asdict(config), "workers": workers,
            "providers": {k: os.environ.get(k, "") for k in
                          ("OPENROUTER_PROVIDERS", "OPENROUTER_ANSWER_PROVIDERS", "OPENROUTER_VISION_PROVIDERS")},
            "source_hashes": {p.relative_to(root).as_posix(): digest(p.read_text(encoding="utf-8")) for p in source_files},
            "history_tokens": 2048, "m3_rerank_workers": 2, "m3_batch_size": 5, "m3_candidates": 50}
    identity_path = paths(root)[0] / "generation_identity.json"
    if identity_path.exists():
        lock["development_origin"] = read_json(identity_path)
        run_id = validate_development_origin(root, lock)
        lock["lock_hash"] = digest(lock)
        lock["run_id"] = run_id
    else:
        lock["run_id"] = digest(lock)[:20]
    return lock


def ensure_lock(root, config, workers=4):
    data, _ = paths(root)
    protect_original(root)
    lock = source_lock(root, config, workers)
    target = data / "run_lock.json"
    if target.exists():
        if read_json(target) != lock:
            raise ValueError("v2 code/config/gold changed after lock; preserve prior run and start explicit new development revision")
    else:
        write_json(target, lock)
        for name in lock["source_hashes"]:
            dst = data / "source_snapshot" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((root / name).read_text(encoding="utf-8"), encoding="utf-8")
    return lock


def trial_get(run_id, method, qid):
    with connect() as db:
        row = db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s AND method=%s AND question_id=%s",
                         (run_id, method, qid)).fetchone()
    return row[0] if row else None


def trial_save(root, run_id, row):
    from psycopg.types.json import Jsonb
    key = (run_id, row["method"], row["question_id"])
    with connect() as db:
        db.execute("INSERT INTO raglab.study_trials(run_id,method,question_id,payload) VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                   (*key, Jsonb(row)))
        saved = db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s AND method=%s AND question_id=%s", key).fetchone()[0]
        if saved != row:
            raise ValueError("Conflicting trial checkpoint; previous response retained")
    write_json(paths(root)[1] / "raw_trials" / row["method"] / (row["question_id"] + ".json"), saved)


def all_raw(run_id):
    with connect() as db:
        return [r[0] for r in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s ORDER BY question_id,method", (run_id,)).fetchall()]


def reuse_original(root, config, workers=4):
    initialize(root)
    lock = ensure_lock(root, config, workers)
    old_lock = read_json(root / "data/study_v1/run_lock.json")
    cases = {q["question_id"]: q for q in load_effective_cases(root)}
    index = load_index(root, config, glossary_path=root / "data/study_v1/glossary.jsonl", allow_ai_verified=True)
    originals = read_jsonl(root / "outputs/study_v1/results.jsonl")
    if len(originals) != 624:
        raise ValueError("Original completed run must contain 624 trials")
    for old in originals:
        if trial_get(lock["run_id"], old["method"], old["question_id"]):
            continue
        row = copy.deepcopy(old)
        row["old_ai_grade"] = row.pop("ai_grade")
        row["original_judge_usage"] = row.pop("judge_usage")
        row.update(reused_from_run=old_lock["run_id"], source_answer_hash=digest(old["answer"]),
                   generation_paid_usd_this_study=0., source_generation_paid_usd=old["usage"]["paid_cost_usd"],
                   study_hash=lock["run_id"], run_id=lock["run_id"], generation_source="reused_v1")
        case = cases[row["question_id"]]
        reference = SimpleNamespace(answerable=case["grounding"] in {"corpus", "mixed"},
                                    facets=[GoldFacet.model_validate(f) for f in case["facets"]])
        row["metrics"] = retrieval_metrics(row["ranking"], index.by_id, [index.by_id[c] for c in row["context_ids"]], reference)
        trial_save(root, lock["run_id"], row)
    return export_results(root, lock["run_id"])


def grade_row(root, config, case, row, units):
    from .grading import grade_trial, EVALUATOR_VERSION
    from psycopg.types.json import Jsonb
    # Each evaluation version is separate from immutable raw answer records.
    answer_hash = digest({k: row[k] for k in ("answer", "context", "history_visible", "memory", "question")})
    gold_hash = digest(case)
    with connect() as db:
        existing = db.execute("SELECT payload,answer_hash,gold_hash FROM raglab.study_grades WHERE run_id=%s AND method=%s AND question_id=%s AND evaluator_version=%s",
                              (row["run_id"], row["method"], row["question_id"], EVALUATOR_VERSION)).fetchone()
    if existing:
        if existing[1:] != (answer_hash, gold_hash):
            raise ValueError("Answer/gold changed beneath a grading checkpoint")
        return existing[0]
    result = grade_trial(root, config, case, row, units)
    with connect() as db:
        db.execute("INSERT INTO raglab.study_grades(run_id,method,question_id,evaluator_version,answer_hash,gold_hash,payload) VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                   (row["run_id"], row["method"], row["question_id"], result["evaluator_version"], answer_hash, gold_hash, Jsonb(result)))
    write_json(paths(root)[1] / "grades" / row["method"] / (row["question_id"] + ".json"), result)
    return result


def export_results(root, run_id):
    from .grading import EVALUATOR_VERSION
    _, out = paths(root)
    rows = all_raw(run_id)
    with connect() as db:
        grades = {(r[0], r[1]): r[2] for r in db.execute("SELECT method,question_id,payload FROM raglab.study_grades WHERE run_id=%s AND evaluator_version=%s", (run_id, EVALUATOR_VERSION)).fetchall()}
    graded = []
    for raw in rows:
        row = copy.deepcopy(raw)
        result = grades.get((row["method"], row["question_id"]))
        if result:
            row.update(ai_grade=result["grade"], judge_usage=result["judge_usage"],
                       grade_rounds=result["rounds"], grade_needs_review=result["needs_review"],
                       grade_review_reason=result["reason"], evaluator_version=result["evaluator_version"])
            row["grade_prior_reference_conflict_resolved"] = result.get("prior_reference_conflict_resolved", False)
            graded.append(row)
    write_jsonl(out / "raw_results.jsonl", rows)
    write_jsonl(out / "results.jsonl", graded)
    write_jsonl(out / "main_results.jsonl", [r for r in graded if r["method"] in MAIN_METHODS])
    return graded


def run_stage(root, config, stage, workers=4):
    initialize(root)
    lock = ensure_lock(root, config, workers)
    cases = load_effective_cases(root)
    original_cases = cases[:150]
    if stage == "pilot":
        ids = pilot_ids(original_cases)
        selected, methods = [q for q in original_cases if q["question_id"] in ids], ["M3"]
    elif stage in {"dev", "ablations", "history-off"}:
        selected = [q for q in original_cases if q["split"] == "dev"]
        methods = M3_CONTROLS if stage == "ablations" else ["M3_no_history"] if stage == "history-off" else ["M3"]
        if stage == "history-off":
            selected = [q for q in selected if q["conversation_id"] and q["turn_index"] > 1]
    elif stage == "test":
        require_test_lock(root, lock)
        selected, methods = [q for q in original_cases if q["split"] == "test"], ["M3"]
    elif stage == "new50":
        require_test_lock(root, lock)
        selected, methods = [q for q in cases if q["split"] == "new50"], MAIN_METHODS
        if len(selected) != 50:
            raise ValueError("Freeze exactly 50 new cases first")
    else:
        raise ValueError(stage)
    index = load_index(root, config, glossary_path=root / "data/study_v1/glossary.jsonl", allow_ai_verified=True)
    counter = TokenCounter(config.answer_model, root / "data/tokenizers")
    units = {u["unit_id"]: u for u in read_json(root / "data/corpus.json")["units"]}
    groups = defaultdict(list)
    for q in selected:
        groups[q["conversation_id"] or q["question_id"]].append(q)
    jobs = [{"job_id": key, "cases": sorted(value, key=lambda q: q["turn_index"])} for key, value in sorted(groups.items())]
    def work(job):
        order = list(methods)
        random.Random(20261004 + int(digest(job["job_id"])[:8], 16)).shuffle(order)
        for method in order:
            for case in job["cases"]:
                existing = trial_get(lock["run_id"], method, case["question_id"])
                if existing:
                    row = existing
                else:
                    main = None
                    if method not in MAIN_METHODS:
                        main = trial_get(lock["run_id"], "M3", case["question_id"])
                        if not main:
                            raise ValueError("Run M3 main dev before controls")
                    client = client_for(root, config, "v2_answer", lock["run_id"])
                    ranker = client_for(root, config, "v2_rerank", lock["run_id"] + ":rerank")
                    runner = Runner(index, client, counter, config, lock["run_id"], rerank_client=ranker,
                                    replay_trace=main["trace"] if main and method != "M3_no_history" and "judgments" in main["trace"] else None,
                                    replay_resolution=main["resolution"] if main and method != "M3_no_history" else None)
                    raw = runner.ask(job["job_id"], case["question"], "M3" if method == "M3_no_history" else method,
                                     turn_index=case["turn_index"], replay_history=main["history_before"] if main else None,
                                     history_enabled=method != "M3_no_history", persist=main is None)
                    reference = SimpleNamespace(answerable=case["grounding"] in {"corpus", "mixed"},
                                                facets=[GoldFacet.model_validate(f) for f in case["facets"]])
                    metrics = retrieval_metrics(raw["ranking"], index.by_id, [index.by_id[c] for c in raw["context_ids"]], reference)
                    row = {**raw, "question_id": case["question_id"], "conversation_id": case["conversation_id"],
                           "method": method, "split": case["split"], "category": case["category"], "group_id": case["group_id"],
                           "grounding": case["grounding"], "metrics": metrics, "verification_status": "ai_evaluated",
                           "human_reviewed": False, "status": "ok", "study_hash": lock["run_id"], "run_id": lock["run_id"],
                           "generation_source": "new_v2", "generation_paid_usd_this_study": raw["usage"]["paid_cost_usd"],
                           "source_generation_paid_usd": raw["usage"]["paid_cost_usd"], "control_replays_main_history": main is not None}
                    trial_save(root, lock["run_id"], row)
                result = grade_row(root, config, case, row, units)
                print(f"Trial {method}/{case['question_id']} grade={result['grade']['correctness_completeness_0_4']} review={result['needs_review']}", flush=True)
    try:
        parallel(jobs, work, workers)
    finally:
        results = export_results(root, lock["run_id"])
    expected = {(q["question_id"], m) for q in selected for m in methods}
    if not expected <= {(r["question_id"], r["method"]) for r in results}:
        raise ValueError("Stage contains missing answers or grades")
    write_json(paths(root)[1] / (stage + "_status.json"), {"complete": True, "trials": len(expected), "budget": budget_status(root, config)})
    return results


def regrade(root, config, workers=4, *, pilot_only=False):
    initialize(root)
    lock = ensure_lock(root, config, workers)
    cases = {q["question_id"]: q for q in load_effective_cases(root)}
    units = {u["unit_id"]: u for u in read_json(root / "data/corpus.json")["units"]}
    selected = all_raw(lock["run_id"])
    if pilot_only:
        ids = pilot_ids(list(cases.values())[:150])
        selected = [r for r in selected if r["question_id"] in ids and r["method"] in MAIN_METHODS]
    jobs = [{"job_id": r["method"] + ":" + r["question_id"], "row": r} for r in selected]
    def work(job):
        r = job["row"]
        value = grade_row(root, config, cases[r["question_id"]], r, units)
        return {"method": r["method"], "question_id": r["question_id"], "grade": value["grade"]["correctness_completeness_0_4"]}
    try:
        parallel(jobs, work, workers)
    finally:
        rows = export_results(root, lock["run_id"])
    return rows


def require_test_lock(root, lock):
    if read_json(paths(root)[0] / "test_lock.json") != lock:
        raise ValueError("Test lock missing or changed")


def seal_development(root, config, workers=4):
    lock = ensure_lock(root, config, workers)
    cases = [q for q in load_effective_cases(root)[:150] if q["split"] == "dev"]
    expected = {(q["question_id"], m) for q in cases for m in ["M3"] + M3_CONTROLS}
    expected |= {(q["question_id"], "M3_no_history") for q in cases if q["conversation_id"] and q["turn_index"] > 1}
    observed = {(r["question_id"], r["method"]) for r in export_results(root, lock["run_id"])}
    if not expected <= observed:
        raise ValueError("Finish dev and all 68 M3 controls before locking")
    write_json(paths(root)[0] / "test_lock.json", lock)
    return lock


def freeze_questions(root, config, workers=4):
    lock = ensure_lock(root, config, workers)
    require_test_lock(root, lock)
    cases = load_effective_cases(root)
    if len(cases) != 200 or Counter(q["split"] for q in cases) != {"dev": 30, "test": 120, "new50": 50}:
        raise ValueError("Expected original150 plus exactlynew50")
    if len({q["question_id"] for q in cases}) != 200:
        raise ValueError("Duplicate question ID")
    old_rows = read_jsonl(root / "outputs/study_v1/results.jsonl")
    controls = [{"question_id": r["question_id"], "method": r["method"]} for r in old_rows if r["method"] not in MAIN_METHODS]
    controls += [{"question_id": q["question_id"], "method": m} for q in cases if q["split"] == "dev" for m in M3_CONTROLS]
    controls += [{"question_id": q["question_id"], "method": "M3_no_history"} for q in cases if q["split"] == "dev" and q["conversation_id"] and q["turn_index"] > 1]
    snapshot = {"version": VERSION, "questions": cases, "corpus_hash": original_snapshot(root)["corpus_hash"],
                "original_study_hash": original_snapshot(root)["study_hash"], "run_id": lock["run_id"],
                "main_methods": MAIN_METHODS, "control_schedule": controls, "seed": 20261004,
                "human_reviewed": False, "primary_population": "all200_including_dev", "primary_target": 3.3}
    snapshot["study_hash"] = digest(snapshot)
    target = paths(root)[0] / "snapshot.json"
    if target.exists() and read_json(target) != snapshot:
        raise ValueError("Frozen v2 dataset changed")
    write_json(target, snapshot)
    write_jsonl(paths(root)[1] / "questions.jsonl", [{**q, "Question": q["question"], "Answer": q["reference_answer"]} for q in cases])
    from psycopg.types.json import Jsonb
    with connect() as db:
        db.execute("INSERT INTO raglab.study_snapshots(study_hash,payload) VALUES(%s,%s) ON CONFLICT DO NOTHING", (snapshot["study_hash"], Jsonb(snapshot)))
    return snapshot


def forecast(root, config, workers=4):
    lock = ensure_lock(root, config, workers)
    rows = export_results(root, lock["run_id"])
    ids = pilot_ids(load_effective_cases(root)[:150])
    samples = {m: [r for r in rows if r["method"] == m and r["question_id"] in ids] for m in MAIN_METHODS}
    if any(len(rs) != 9 for rs in samples.values()):
        raise ValueError("Grade 36 four-method pilot responses before forecast")
    means = {m: sum(r["usage"]["logical_cost_usd"] for r in rs) / 9 for m, rs in samples.items()}
    grade_mean = sum(r["judge_usage"]["logical_cost_usd"] for rs in samples.values() for r in rs) / 36
    done_raw = Counter(r["method"] for r in all_raw(lock["run_id"]))
    remaining_generation = sum(max(0, 200 - done_raw[m]) * means[m] for m in MAIN_METHODS)
    remaining_generation += sum(max(0, 30 - done_raw[m]) * means["M3"] for m in M3_CONTROLS)
    remaining_generation += max(0, 8 - done_raw["M3_no_history"]) * means["B0"]
    remaining_grading = max(0, 1042 - len(rows)) * grade_mean
    question_allowance = 1.0 if not (paths(root)[0] / "new_questions.jsonl").exists() else 0.
    estimate = remaining_generation + remaining_grading + question_allowance
    safe = estimate * 1.5 + .25
    balance, budget = credits(), budget_status(root, config)
    result = {"pilot_answers": 36, "generation_mean_usd": means, "grade_mean_usd": grade_mean,
              "estimated_remaining_usd": estimate, "remaining_with_50pct_buffer_usd": safe,
              **balance, "budget": budget, "within_cap": budget["remaining_cap_usd"] >= safe,
              "enough_credit": balance["remaining_credits_usd"] >= safe,
              "suggested_topup_usd": round(max(0., safe - balance["remaining_credits_usd"]), 2)}
    write_json(paths(root)[1] / "forecast.json", result)
    return result
