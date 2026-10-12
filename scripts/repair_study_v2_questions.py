"""Source-only replacement of a rejected new50 gold-authoring job.

No trial answers or scores are read. The frozen authoring validator and exact
independent-review prompt remain in force; rejected proposals are retained.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import asdict
import inspect
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raglab.cli import setup
from raglab.core import digest, read_json, read_jsonl, write_json
from raglab.study_types import Verdict, case_schema, checked_call, encode
from raglab.study_v2.base import client_for, protect_original
from raglab.study_v2.experiment import ensure_lock, require_test_lock
from raglab.study_v2 import questions as author

REPAIR_VERSION = "source-only-new50-replacement-v1"
UNANSWERABLE_REVIEW_VERSION = "source-only-private-reference-review-v1"
UNANSWERABLE_REVIEW_NOTE = (
    "\nReference-only review clarification for intentionally unanswerable private-data cases: "
    "Decide whether the REFERENCE ANSWER correctly requests the missing private inputs and avoids inventing a result. "
    "The requested numeric result being unavailable is the intended case, not itself a reason to reject the reference. "
    "Reject invented results, substitution of textbook examples for private data, incorrect missing inputs, "
    "or failure to request the missing inputs. No evaluated method answers or grades are present."
)


def verifier_prompt(job, cases, units):
    """Reuse the exact locked prompt expression instead of maintaining a copy."""
    tree = ast.parse(inspect.getsource(author.build_new_questions))
    expressions = [n.value.args[1] for n in ast.walk(tree)
                   if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "verdict" for t in n.targets)
                   and isinstance(n.value, ast.Call)]
    if len(expressions) != 1:
        raise ValueError("Cannot identify the frozen independent-verification prompt")
    expression = ast.Expression(body=expressions[0])
    ast.fix_missing_locations(expression)
    return eval(compile(expression, "<locked-verification-prompt>", "eval"),
                {"__builtins__": {}, "AUTHORING_VERSION": author.AUTHORING_VERSION,
                 "encode": encode, "list": list, "job": job, "cases": cases, "units": units})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("--replace-approved", metavar="SOURCE_REASON",
                        help="Before publication only: replace a source-audited defective approved gold, retaining its checkpoint")
    parser.add_argument("--focus-unit", action="append", default=[], metavar="RESERVED_UNIT_ID")
    parser.add_argument("--question-blueprint", help="Source-only single-question scope; never a method answer or reference answer")
    parser.add_argument("--turn-scope-file", help="Source-only two-turn question blueprints; memory remains mechanically grounded")
    args = parser.parse_args()
    root, config = setup(ROOT)
    protect_original(root)
    lock = ensure_lock(root, config)
    require_test_lock(root, lock)
    data = root / "data/study_v2"
    if (data / "snapshot.json").exists() or (data / "new_questions.jsonl").exists():
        raise ValueError("Gold replacement is prohibited after publication/freeze")
    corpus = read_json(root / "data/corpus.json")
    original = read_json(root / "data/study_v1/snapshot.json")
    audited = read_jsonl(data / "resolved_original.jsonl")
    jobs, plan = author.build_new_jobs(corpus, original["questions"], config.seed, audited)
    context = {"authoring_version": author.AUTHORING_VERSION,
               "corpus_hash": corpus["corpus_hash"], "original_study_hash": original["study_hash"],
               "audited_original_hash": digest(audited),
               "initial_audited_original_hash": digest(read_jsonl(data / "audited_original.jsonl")),
               "reference_overlay_path": "data/study_v2/resolved_original.jsonl",
               "test_lock_hash": digest(lock), "config_hash": digest(asdict(config)), "seed": config.seed}
    planned = {**context, **plan, "jobs": [{k: v for k, v in j.items() if k != "source_units"} for j in jobs]}
    if read_json(data / "new50_plan.json") != planned:
        raise ValueError("Locked new50 plan changed")
    job = next(j for j in jobs if j["job_id"] == args.job_id)
    checkpoint = data / "new_question_jobs" / (args.job_id + ".json")
    fingerprint = digest([context, job])
    replacing_approved = checkpoint.exists()
    if replacing_approved and not args.replace_approved:
        raise ValueError("An approved job requires an explicit source-only defect reason before replacement")
    if args.replace_approved and not replacing_approved:
        raise ValueError("No approved checkpoint exists to replace")
    rejected = read_json(checkpoint if replacing_approved else data / "new_question_drafts" / (args.job_id + ".json"))
    if rejected["job_hash"] != fingerprint or (not replacing_approved and any(v["approved"] for v in rejected["verification"])):
        raise ValueError("Expected a rejected draft from this exact locked job")
    archive = data / "new_question_repairs" / args.job_id / digest(rejected)
    write_json(archive / "rejected_draft.json", rejected)
    original_checkpoint_bytes = checkpoint.read_bytes() if replacing_approved else None
    if replacing_approved:
        archived_original = archive / "approved_checkpoint.json"
        if archived_original.exists() and archived_original.read_bytes() != original_checkpoint_bytes:
            raise ValueError("Previously archived approved checkpoint bytes changed")
        if not archived_original.exists():
            archived_original.write_bytes(original_checkpoint_bytes)
        write_json(archive / "source_defect.json", {"reason": args.replace_approved,
                   "approved_original_bytes_sha256": hashlib.sha256(original_checkpoint_bytes).hexdigest(),
                   "no_method_answers_or_scores_read": True, "before_publication": True})
    units = {u["unit_id"]: u for u in job["source_units"]}
    namespace = author.AUTHORING_VERSION + ":" + digest(context)
    client = client_for(root, config, "study_v2_new_gold", namespace)
    feedback = ""
    audits = list(rejected["verification"])
    author_job = deepcopy(job)
    turn_scope = None
    if args.turn_scope_file:
        scope_path = (root / args.turn_scope_file).resolve()
        if not scope_path.is_relative_to(root / "data/study_v2/new_question_scope_blueprints"):
            raise ValueError("Conversation scope must stay in the declared new50 blueprint directory")
        turn_scope = read_json(scope_path)
        if job["pattern"] == "single" or len(turn_scope["questions"]) not in {2, 3} or turn_scope["job_id"] != job["job_id"]:
            raise ValueError("Expected exactly two source-only question scopes for this conversation")
        if set(turn_scope["source_unit_ids"]) - set(units):
            raise ValueError("Conversation scope must use this SAME reserved source job")
        args.focus_unit = turn_scope["source_unit_ids"]
        author_job["turn_question_blueprints"] = turn_scope["questions"]
    if args.focus_unit:
        if not set(args.focus_unit) <= set(units):
            raise ValueError("Focus units must belong to the SAME reserved source job")
        author_job["source_units"] = [u for u in job["source_units"] if u["unit_id"] in args.focus_unit]
    elif job["categories"] == ["table"]:
        # The approved source group also contains unanswered exercises. A table
        # question must use the actual printed table, not guess those answers.
        author_job["source_units"] = [u for u in job["source_units"] if u["kind"] == "table"]
        if not author_job["source_units"]:
            raise ValueError("Reserved table job contains no printed table")
    if args.question_blueprint:
        if job["pattern"] != "single" or job["conversation_id"] is not None:
            raise ValueError("A source-scope blueprint is limited to single questions")
        author_job["question_blueprint"] = args.question_blueprint

    def validate_replacement(value):
        author._validate_proposal(value, job, units)
        if args.question_blueprint and value.cases[0].question != args.question_blueprint:
            raise ValueError("Use the exact source-scope question blueprint, without adding answers or altering its referents")
        if args.focus_unit and not author.evidence_ids([c.model_dump() for c in value.cases]) <= set(args.focus_unit):
            raise ValueError("Use only the identified reserved focus units as literal evidence")
        if turn_scope:
            for i, expected in enumerate(turn_scope["questions"][:2]):
                actual = value.cases[i].question.split("\nข้อมูลโครงการส่วนตัวของฉันสำหรับจำในบทสนทนานี้:")[0]
                actual = actual.split("\nขอแก้ไขข้อมูลโครงการส่วนตัว ")[0]
                if job["pattern"] == "topic_switch" and i == 1:
                    actual = actual.removeprefix("ขอเปลี่ยนหัวข้อ: ")
                    expected = expected.removeprefix("ขอเปลี่ยนหัวข้อ: ")
                if actual.strip() != expected.strip():
                    raise ValueError(f"Use the exact source-only turn_{i+1} question blueprint; the harness adds private facts")
            for c in value.cases:
                if c.category == "comparison" and len(c.facets) != 2:
                    raise ValueError("Conversation comparison needs exactly TWO facets for its TWO requested aspects")
        if job["categories"] == ["comparison"] and len(value.cases[0].facets) != 2:
            raise ValueError("The comparison needs exactly TWO facets corresponding to its TWO requested aspects")
    prompt = (author.AUTHORING_VERSION + "\n" + REPAIR_VERSION + "\n" + author.AUTHOR_PROMPT
              + "\nReplace the rejected source-only scenario, before any method sees it. "
              "Do not carry over invented facts or future turns from the rejected draft. "
              "A single-question job has exactly ONE case and NO turn_2/turn_3 behavior. "
              "Each expected_behavior describes ONLY its actual question, in one short Thai sentence. "
              "For comparison use exactly the TWO requested aspects as evidence facets. "
              "No facet may introduce a third unrequested aspect. Use only reserved source units. "
              "Each evidence quote must be a SHORT exact contiguous clause copied from its source. "
              "Do not add ต้อง or replace เพื่อ, even if the paraphrase has similar meaning. "
              "For table category, ask exact printed row/column cell values from the TABLE unit; "
              "do not answer adjacent exercises whose solutions are absent from the source pack. "
              "Give every single question an identifiable textbook concept/example/table scope; "
              "never use unresolved นี้ or ทั้งสอง without naming the referents. "
              "Unanswerable gold must explicitly REQUEST the exact missing private inputs; "
              "correct refusal/clarification is the intended supported behavior, not a numerical answer. "
              "When turn_question_blueprints are supplied, copy them EXACTLY into turn_1 and turn_2; "
              "the harness adds user private facts and the final memory question. "
              "Write reference answers only from the supplied focus units and exactly the requested facets.\n"
              + encode({"job": author_job, "rejection_reasons": rejected["verification"],
                        "validation_error": rejected.get("error"), "source_defect": args.replace_approved,
                        "prior_reference_cases": rejected.get("questions", [])}))
    for attempt in range(1, 5):
        try:
            draft = checked_call(client, prompt + feedback + f"\nReplacement proposal: {attempt}",
                                 case_schema(job["categories"]),
                                 validate_replacement,
                                 max_tokens=3500 if len(job["categories"]) == 1 else 7000, attempts=2)
        except ValueError as exc:
            write_json(archive / f"replacement_{attempt}_invalid.json",
                       {"job_hash": fingerprint, "repair_version": REPAIR_VERSION,
                        "error": str(exc), "usage": client.summary(), "author_prompt_hash": digest(prompt)})
            feedback = "\nThe proposed source quotation is invalid. Copy a short EXACT printed table row or clause. " + str(exc)
            continue
        cases = [c.model_dump() for c in draft.cases]
        review_prompt = verifier_prompt(job, cases, units)
        if job["categories"] == ["unanswerable"]:
            review_prompt += "\n" + UNANSWERABLE_REVIEW_VERSION + UNANSWERABLE_REVIEW_NOTE
        verdict = checked_call(client, review_prompt, Verdict, max_tokens=1600)
        audits.append(verdict.model_dump())
        write_json(archive / f"replacement_{attempt}.json",
                   {"job_hash": fingerprint, "repair_version": REPAIR_VERSION,
                    "cases": cases, "verification": verdict.model_dump(), "usage": client.summary(),
                    "review_prompt_hash": digest(review_prompt),
                    "review_extension_version": UNANSWERABLE_REVIEW_VERSION if job["categories"] == ["unanswerable"] else None})
        print(f"{args.job_id} replacement {attempt}: approved={verdict.approved}", flush=True)
        if not verdict.approved:
            feedback = "\nIndependent review rejected: " + verdict.reason + "\nPREVIOUS:\n" + encode(cases)
            continue
        require_test_lock(root, ensure_lock(root, config))
        if replacing_approved and checkpoint.read_bytes() != original_checkpoint_bytes:
            raise ValueError("Approved checkpoint changed during source-only replacement")
        rows = [{**case, "question_id": f"{job['job_id']}-t{n}",
                 "conversation_id": job["conversation_id"], "turn_index": n, "split": "new50",
                 "pattern": job["pattern"], "verification_status": "ai_verified", "human_reviewed": False}
                for n, case in enumerate(cases, 1)]
        write_json(checkpoint, {"job_hash": fingerprint, "authoring_version": author.AUTHORING_VERSION,
                   "questions": rows, "source_groups": job["source_groups"], "verification": audits,
                   "unanswerable_check": "explicit_unattached_private_project" if "unanswerable" in job["categories"] else None,
                   "usage": client.summary(),
                   "source_only_replacement": {"version": REPAIR_VERSION,
                       "rejected_draft_hash": digest(rejected), "audit_path": archive.relative_to(root).as_posix(),
                       "authoring_source_unit_ids": [u["unit_id"] for u in author_job["source_units"]],
                       "replaced_approved_checkpoint": replacing_approved,
                       "source_defect_reason": args.replace_approved,
                       "source_scope_blueprint": args.question_blueprint,
                       "turn_scope_path": scope_path.relative_to(root).as_posix() if turn_scope else None,
                       "turn_scope_hash": digest(turn_scope) if turn_scope else None,
                       "approved_original_bytes_sha256": hashlib.sha256(original_checkpoint_bytes).hexdigest() if replacing_approved else None,
                       "review_extension_version": UNANSWERABLE_REVIEW_VERSION if job["categories"] == ["unanswerable"] else None,
                       "no_method_answers_or_scores_read": True}})
        print("Approved checkpoint saved; frozen authoring pipeline will validate the complete dataset.", flush=True)
        return
    raise ValueError("Replacement still rejected; all proposals retained")


if __name__ == "__main__":
    main()
