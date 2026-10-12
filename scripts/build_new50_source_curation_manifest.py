"""Link targeted source-only QA findings to frozen new50 curation proofs.

Reads only book/gold-authoring/provenance files. It does not read trial answers,
method scores, experiment result tables, or make API calls.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from raglab.core import digest,read_json,read_jsonl,write_json

VERSION="targeted-new50-source-curation-manifest-v1"
FINDING_FILES=("new50_semantic_findings.json","new50_chat_semantic_findings.json",
    "new50_followup_semantic_findings.json")
ARCHIVES=("new_question_jobs","new_question_drafts","new_question_repairs",
    "new_question_behavior_audits","new_question_gold_normalizations")


def require(value,message):
    if not value:
        raise ValueError(message)


def source_path(root,name,directory):
    path=(root/name).resolve()
    require(path.is_relative_to((root/directory).resolve()),"Source-curation proof path escapes its authoring directory")
    return path


def proof_file(root,path):
    return {"path":path.relative_to(root).as_posix(),"hash":digest(read_json(path)),
        "bytes_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def curation_chain(root,saved):
    """Return chronological source curation steps, following archived originals."""
    if "source_only_gold_normalization" in saved:
        tag=saved["source_only_gold_normalization"]
        path=source_path(root,tag["audit_path"],"data/study_v2/new_question_gold_normalizations")
        record=read_json(path)
        original_path=source_path(root,record["original_path"],"data/study_v2/new_question_gold_normalizations")
        original=read_json(original_path)
        require(digest(record)==tag["audit_hash"] and digest(original)==tag["original_checkpoint_hash"]
            and hashlib.sha256(original_path.read_bytes()).hexdigest()==record["original_bytes_sha256"],
            "Gold-normalization archive/hash changed since authoring verification")
        require(record["verification"]["approved"] and record["before_publication"] is True
            and record["no_method_answers_or_scores_read"] is True and record["human_reviewed"] is False,
            "Gold normalization lacks its source-only independent approval labels")
        return [*curation_chain(root,original),{"kind":"deterministic_gold_normalization",
            "version":tag["version"],"before_checkpoint_hash":digest(original),"after_checkpoint_hash":digest(saved),
            "original":proof_file(root,original_path),"record":proof_file(root,path),
            "turn_index":record.get("turn_index",1),"changed_fields":record["changed_fields"],
            "field_diff":record["field_diff"],"rule_hash":record["rule_hash"],"inputs_hash":record["inputs_hash"],
            "independent_review":record["verification"],"review_prompt_hash":record["frozen_review_prompt_hash"],
            "review_cache_keys":[e["cache_key"] for e in record["review_usage"]["events"]],
            "phase":record["phase"],"batch":record["batch"],"human_reviewed":False}]
    if "source_only_behavior_audit" in saved:
        tag=saved["source_only_behavior_audit"]
        path=source_path(root,tag["audit_path"],"data/study_v2/new_question_behavior_audits")
        record=read_json(path)
        original_path=source_path(root,record["original_path"],"data/study_v2/new_question_behavior_audits")
        original=read_json(original_path)
        require(digest(record)==tag["audit_hash"] and digest(original)==tag["original_checkpoint_hash"]
            and hashlib.sha256(original_path.read_bytes()).hexdigest()==record["original_bytes_sha256"],
            "Behavior-only archive/hash changed since authoring verification")
        return [*curation_chain(root,original),{"kind":"single_behavior_metadata_correction",
            "version":tag["version"],"before_checkpoint_hash":digest(original),"after_checkpoint_hash":digest(saved),
            "original":proof_file(root,original_path),"record":proof_file(root,path),
            "changed_fields":["expected_behavior"],"independent_review":record["verification"],
            "review_prompt_hash":record["frozen_review_prompt_hash"],"human_reviewed":False}]
    if "source_only_replacement" in saved:
        tag=saved["source_only_replacement"]
        archive=source_path(root,tag["audit_path"],"data/study_v2/new_question_repairs")
        original_path=archive/("approved_checkpoint.json" if tag.get("replaced_approved_checkpoint") else "rejected_draft.json")
        original=read_json(original_path)
        require(digest(original)==tag["rejected_draft_hash"],"Replacement original archive hash changed")
        approved=[p for p in archive.glob("replacement_*.json") if read_json(p).get("verification",{}).get("approved")]
        require(len(approved)==1,"Replacement needs exactly one approved retained source proposal")
        record_path=approved[0];record=read_json(record_path)
        require(record["verification"]==saved["verification"][-1] and tag["no_method_answers_or_scores_read"] is True,
            "Replacement source-review verdict/labels changed")
        step={"kind":"Qwen_source_only_replacement","version":tag["version"],
            "before_checkpoint_hash":digest(original),"after_checkpoint_hash":digest(saved),
            "original":proof_file(root,original_path),"record":proof_file(root,record_path),
            "replaced_approved_checkpoint":bool(tag.get("replaced_approved_checkpoint")),
            "source_defect_reason":tag.get("source_defect_reason"),
            "authoring_source_unit_ids":tag.get("authoring_source_unit_ids"),
            "independent_review":record["verification"],"review_prompt_hash":record.get("review_prompt_hash"),
            "human_reviewed":False}
        if tag.get("replaced_approved_checkpoint"):
            defect_path=archive/"source_defect.json";defect=read_json(defect_path)
            require(defect["before_publication"] is True and defect["no_method_answers_or_scores_read"] is True,
                "Replacement defect reason was not a source-only pre-publication audit")
            step["source_defect_record"]=proof_file(root,defect_path)
        if tag.get("turn_scope_path"):
            scope_path=source_path(root,tag["turn_scope_path"],"data/study_v2/new_question_scope_blueprints")
            require(digest(read_json(scope_path))==tag["turn_scope_hash"],"Question-only turn scope hash changed")
            step["question_scope"]=proof_file(root,scope_path)
        prior=curation_chain(root,original) if tag.get("replaced_approved_checkpoint") else []
        return [*prior,step]
    return []


def build(root):
    root=Path(root).resolve();data=root/"data/study_v2";output=root/"outputs/study_v2"
    published=read_jsonl(data/"new_questions.jsonl")
    snapshot=read_json(data/"snapshot.json")
    report_path=output/"new50_authoring_verification.json";report=read_json(report_path)
    require(len(published)==50 and report["passed"] is True and report["partial"] is False
        and report["questions"]==50 and report["approved_jobs"]==40 and not report["missing_jobs"]
        and report["questions_hash"]==digest(published),"Current published50 lacks its exact passed authoring provenance")
    require(snapshot["study_hash"]==digest({k:v for k,v in snapshot.items() if k!="study_hash"})
        and [q for q in snapshot["questions"] if q["split"]=="new50"]==published,
        "Frozen snapshot differs from current published new50")
    plan=read_json(data/"new50_plan.json");test_lock=read_json(data/"test_lock.json")
    require(report["plan_hash"]==digest(plan) and report["test_lock_hash"]==digest(test_lock),
        "Authoring provenance belongs to another source plan or test lock")
    proof_by_job={p["job_id"]:p for p in report["job_proofs"]}
    cases={q["question_id"]:q for q in published}
    checkpoints={jid:read_json(data/"new_question_jobs"/(jid+".json")) for jid in proof_by_job}
    chains={jid:curation_chain(root,saved) for jid,saved in checkpoints.items()}
    for jid,saved in checkpoints.items():
        require(digest(saved)==proof_by_job[jid]["checkpoint_hash"],"An approved authoring checkpoint changed after final provenance verification")
        for row in saved["questions"]:
            require(all(cases[row["question_id"]].get(k)==v for k,v in row.items()),
                "Published QA fields differ from the approved source checkpoint")
    original_lookup={}
    for directory in ARCHIVES:
        for path in (data/directory).rglob("*.json"):
            value=read_json(path)
            original_lookup.setdefault(digest(value),[]).append(path)
    units={u["unit_id"]:u for u in read_json(root/"data/corpus.json")["units"]}
    finding_files=[];resolutions=[]
    for name in FINDING_FILES:
        path=output/name;document=read_json(path)
        require(document["test_lock_hash"]==report["test_lock_hash"] and document["plan_hash"]==report["plan_hash"],
            "A semantic finding belongs to another held-out source plan")
        finding_files.append(proof_file(root,path))
        for index,finding in enumerate(document["findings"],1):
            jid=finding["job_id"]
            original_hash=finding.get("audited_checkpoint_hash",finding.get("checkpoint_hash",finding.get("draft_hash")))
            require(original_hash in original_lookup,"A finding has no retained exact source-authoring original")
            old_paths=sorted(original_lookup[original_hash],key=lambda p:p.as_posix())
            chain=chains[jid]
            hashes={digest(checkpoints[jid])}|{s["before_checkpoint_hash"] for s in chain}|{s["after_checkpoint_hash"] for s in chain}
            require(original_hash in hashes,"A finding's retained original is outside its current approved curation chain")
            literal_proofs=finding.get("literal_source_proof",finding.get("literal_proofs",[]))
            for proof in literal_proofs:
                if proof.get("origin")=="actual_user_question":
                    require(proof["quote"]==finding["question"],"Private missing-input proof differs from the actual audited question")
                else:
                    unit=units[proof["unit_id"]]
                    require(digest(unit)==proof["unit_hash"] and ("quote" not in proof or proof["quote"] in unit["text"]),
                        "A preserved finding's literal book source proof changed")
            optional="not_confirmed_defect" in finding["status"]
            if not optional:
                require(chain and original_hash!=digest(checkpoints[jid]),"A targeted confirmed finding has no subsequent retained source curation")
            targets=[finding["question_id"]] if finding.get("question_id") else (
                [jid+"-t1",jid+"-t2"] if jid=="nc04" else [jid+"-t1"])
            relevant=[];started=False
            for step in chain:
                if step["before_checkpoint_hash"]==original_hash:
                    started=True
                if started:
                    relevant.append(step)
                elif step["after_checkpoint_hash"]==original_hash:
                    started=True
            resolutions.append({"finding_id":name+":"+str(index),"job_id":jid,"question_ids":targets,
                "finding_document_hash":digest(document),"finding_hash":digest(finding),"original_status":finding["status"],
                "finding":finding.get("source_only_reason",finding.get("finding")),
                "original_checkpoint_or_draft_hash":original_hash,"retained_originals":[proof_file(root,p) for p in old_paths],
                "current_checkpoint_hash":digest(checkpoints[jid]),
                "published_question_hashes":{qid:digest(cases[qid]) for qid in targets},
                "current_questions":{qid:cases[qid]["question"] for qid in targets},
                "current_reference_answers":{qid:cases[qid]["reference_answer"] for qid in targets},
                "resolution_status":"optional_clarification_considered_no_confirmed_defect" if optional else "resolved_by_targeted_source_curation",
                "resolution_steps":relevant,"literal_proofs":literal_proofs,"human_reviewed":False})
    required=[r for r in resolutions if r["resolution_status"]=="resolved_by_targeted_source_curation"]
    return {"version":VERSION,"published_new50_hash":digest(published),"frozen_snapshot_study_hash":snapshot["study_hash"],
        "frozen_snapshot_file_hash":digest(snapshot),"corpus_hash":snapshot["corpus_hash"],"parent_run_id":snapshot["run_id"],
        "test_lock_hash":digest(test_lock),"plan_hash":digest(plan),"authoring_provenance":proof_file(root,report_path),
        "literal_authoring_provenance_passed":True,"targeted_known_findings_resolved":True,
        "counts":{"preserved_finding_documents":len(finding_files),"known_findings":len(resolutions),
            "targeted_findings_resolved":len(required),"optional_clarifications":len(resolutions)-len(required),
            "approved_authoring_jobs":40,"published_questions":50,"cached_authoring_records":report["cached_authoring_records"]},
        "finding_documents":finding_files,"finding_resolutions":resolutions,
        "curation_job_chains":{jid:chain for jid,chain in chains.items() if chain},
        "review_status":"targeted_source_only_AI_curation_with_independent_AI_review",
        "human_reviewed":False,"blanket_semantic_certification":False,
        "limitations":["This records targeted known source/scope corrections and passed literal/API authoring provenance; it does not certify semantic correctness of every question or reference.",
            "Independent AI reviewers previously approved some source-scope errors. Their approval alone is not evidence of complete semantic correctness.",
            "No human reference review is claimed. Uninspected ambiguities or OCR limitations may remain in the frozen source corpus.",
            "This artifact neither reads nor certifies candidate method answers, grading quality, comparative scores or research conclusions."],
        "no_method_answers_or_scores_read":True,"no_API_calls":True,"finding_files_preserved":True,
        "created_at":datetime.now(timezone.utc).isoformat()}


def main():
    report=build(ROOT)
    for directory in ("data/study_v2","outputs/study_v2"):
        write_json(ROOT/directory/"new50_source_curation_manifest.json",report)
    print({k:report[k] for k in ("version","published_new50_hash","counts","human_reviewed","blanket_semantic_certification")})


if __name__=="__main__":
    main()
