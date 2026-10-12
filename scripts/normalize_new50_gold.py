"""Curate unpublished new50 reference gold with fixed source-only rules.

This helper never reads method predictions or scores. It preserves the approved
checkpoint bytes and publishes a deterministic correction only after the frozen
independent Qwen source-review prompt approves it.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raglab.cli import setup
from raglab.core import digest, read_json, write_json
from raglab.study_types import CaseDraft, Verdict, case_schema, checked_call, encode
from raglab.study_v2 import questions as author
from raglab.study_v2.base import VERSION as STUDY_V2_VERSION, client_for
from scripts.audit_new50_behavior import (approved_checkpoint, combined_usage,
    guarded_context, require_single_behavior, unpublished)
from scripts.repair_study_v2_questions import (UNANSWERABLE_REVIEW_NOTE,
    UNANSWERABLE_REVIEW_VERSION, verifier_prompt)

NORMALIZATION_VERSION = "source-only-new50-gold-normalization-v1"
PHASE = "study_v2_new_gold"
BATCH = "preparation-v1"

# These are requests for exactly the unavailable private inputs in the frozen
# blueprints. They contain no private result or substitute textbook example.
PRIVATE_REQUESTS = [
    ("ค่าเฉลี่ยคะแนนหลังเรียน", "คะแนนส่วนตัวหรือไฟล์ข้อมูล"),
    ("โรงเรียนที่ใช้เก็บข้อมูล", "ชื่อโรงเรียนหรือโครงร่างส่วนตัว"),
    ("ค่า KR-20", "จำนวนข้อ สัดส่วนผู้ตอบถูก และข้อมูลคะแนน"),
    ("ค่าสัมประสิทธิ์แอลฟา", "ชุดข้อมูลคำตอบรายข้อ"),
    ("ชื่อเครื่องมือวิจัย", "ชื่อเครื่องมือหรือเอกสารโครงการ"),
    ("ค่า p-value", "ผลวิเคราะห์หรือข้อมูล"),
    ("ขั้นตอนแรกของแผนผัง", "ภาพหรือคำอธิบายแผนผัง"),
]

TRIM_RULES = {
    "n004": {
        "question": "ในบทเรื่องปัญหาการวิจัย เครือข่าย World Wide Web หมายถึงอะไรและใช้เครื่องมือใดในการติดต่อสื่อสาร",
        "kept_facet_indices": [0, 1],
        "requested_parts": ["ความหมายของเครือข่าย World Wide Web", "เครื่องมือในการติดต่อสื่อสาร"],
    },
    "n014": {
        "question": "เปรียบเทียบการวิจัยทางการศึกษาและการวิจัยทางวิทยาศาสตร์ในแง่ของจุดมุ่งหมายและข้อจำกัดในการควบคุมปรากฏการณ์",
        "kept_facet_indices": [0, 1],
        "requested_parts": ["จุดมุ่งหมายร่วมกัน", "ข้อจำกัดในการควบคุมปรากฏการณ์"],
    },
    "n016": {
        "question": "สูตรของการแจกแจงแบบไคสแควร์ที่มีพารามิเตอร์ n คืออะไร",
        "kept_facet_indices": [0],
        "requested_parts": ["สูตรการแจกแจงแบบไคสแควร์"],
    },
    "n020": {
        "question": "ค่ามัธยฐานของชุดข้อมูลในตารางหน้า 262 ที่ระบุว่า 'ชุด ก | ชุด ข' คือเท่าใด",
        "kept_facet_indices": [0, 1],
        "requested_parts": ["ค่ามัธยฐานของชุด ก", "ค่ามัธยฐานของชุด ข"],
    },
}
PRIVATE_JOB_IDS = tuple(f"n{n:03}" for n in range(29, 36))
CHAT_RULES = {
    "nc01": {"turn_index":2,
        "question":"สูตรนี้กับสูตรมัธยมเรขาคณิต (Geometric Mean) ต่างกันอย่างไรในสองด้าน คือ โครงสร้างการคำนวณที่สูตรแสดง และข้อมูลหรือตัวแปรที่ต้องใช้ในการคำนวณ?",
        "facets":[
            {"description":"โครงสร้างการคำนวณของทั้งสองสูตร: ฐานนิยม 3Mdn - 2X̄ และมัธยมเรขาคณิตเป็นรากที่ N ของผลคูณคะแนน",
             "evidence":[{"unit_id":"1664d88f6c3001ca.p0017.3","quotes":["Mo = 3Mdn - 2X̄"]},
                {"unit_id":"1664d88f6c3001ca.p0017.10","quotes":["GM = √[N]{X₁.X₂...Xₙ}"]}]},
            {"description":"ข้อมูลที่ใช้: ฐานนิยมใช้ค่าเฉลี่ยและมัธยฐาน ส่วนมัธยมเรขาคณิตใช้คะแนนแต่ละตัวและจำนวนคะแนน",
             "evidence":[{"unit_id":"1664d88f6c3001ca.p0017.2","quotes":["การหาค่าฐานนิยมเมื่อทราบค่าเฉลี่ยและค่ามัธยฐาน สามารถหาได้จากสูตรดังนี้"]},
                {"unit_id":"1664d88f6c3001ca.p0017.13","quotes":["X₁, X₂, X₃, Xₙ = คะแนนแต่ละตัว"]},
                {"unit_id":"1664d88f6c3001ca.p0017.14","quotes":["N = จำนวนคะแนน"]}]},
        ]},
    "nc02": {"turn_index":1,
        "question":"จากตารางตัวอย่างที่ 5-3 เรื่องความเชื่อมั่นแบบแบ่งครึ่งของแบบสอบถาม หน้า 124 ผู้ตอบลำดับที่ 3 และ 4 มีคะแนนในสองคอลัมน์คะแนนก่อนคอลัมน์ XY เท่าไรบ้าง โดยเรียงตามลำดับคอลัมน์ในตาราง?",
        "facets":[{"description":"คะแนนสองคอลัมน์ตามลำดับ: ผู้ตอบลำดับที่ 3 ได้ 7 และ 7 ส่วนผู้ตอบลำดับที่ 4 ได้ 8 และ 9",
            "evidence":[{"unit_id":"cd4fb43fed1f8e34.p0020.3","quotes":["3 | 7 | 7 | 49 | 49 | 49","4 | 8 | 9 | 72 | 64 | 81"]}]}]},
    "nc03": {"turn_index":2,
        "question":"สมมติฐานเชิงความสัมพันธ์ที่ถามไปกับสมมติฐานเชิงเปรียบเทียบ (Comparative Hypothesis) ต่างกันอย่างไรในสองด้าน คือ ประเด็นที่มุ่งทดสอบ และสิ่งที่นำมาศึกษาพร้อมจำนวนขั้นต่ำที่ตำราระบุ?",
        "reference_answer":"สมมติฐานเชิงความสัมพันธ์มุ่งทดสอบความสัมพันธ์ของตัวแปรอย่างน้อย 2 ตัว ส่วนสมมติฐานเชิงเปรียบเทียบมุ่งเปรียบเทียบความแตกต่างของแนวคิดอย่างน้อย 2 กลุ่ม",
        "facets":[
            {"description":"ประเด็นที่มุ่งทดสอบ: เชิงความสัมพันธ์ศึกษาความสัมพันธ์ ส่วนเชิงเปรียบเทียบศึกษาความแตกต่างของแนวคิด",
             "evidence":[{"unit_id":"7e0d93c9285666b5.p0015.7","quotes":["มุ่งเน้นการศึกษาความสัมพันธ์ของตัวแปร 2 ตัวขึ้นไป"]},
                {"unit_id":"7e0d93c9285666b5.p0015.9","quotes":["มุ่งเน้นการเปรียบเทียบความแตกต่างของแนวคิดตั้งแต่ 2 กลุ่มขึ้นไป"]}]},
            {"description":"สิ่งที่ศึกษาพร้อมจำนวนขั้นต่ำ: ตัวแปร 2 ตัวขึ้นไปสำหรับเชิงความสัมพันธ์ และแนวคิด 2 กลุ่มขึ้นไปสำหรับเชิงเปรียบเทียบ",
             "evidence":[{"unit_id":"7e0d93c9285666b5.p0015.7","quotes":["ตัวแปร 2 ตัวขึ้นไป"]},
                {"unit_id":"7e0d93c9285666b5.p0015.9","quotes":["แนวคิดตั้งแต่ 2 กลุ่มขึ้นไป"]}]},
        ]},
    "nc04": {"turn_index":2,
        "question":"ขอเปลี่ยนหัวข้อ: ขอเปลี่ยนเรื่องเป็นการเขียนขอบเขตของการวิจัย: เนื้อหาสาระ (Content) ในขอบเขตการวิจัยหมายถึงอะไรตามตำรา?",
        "kept_facet_indices":[0,1],
        "requested_parts":["นิยามของเนื้อหาสาระ (Content)","ความจำเป็นในการกำหนดเฉพาะส่วน"]},
    "nc05": {"turn_index":1,
        "question":"กลุ่มตัวอย่างหมายถึงอะไร และกลุ่มตัวอย่างที่ดีควรมีลักษณะสำคัญสามประการใดตามตำรา?",
        "facet_evidence_correction":{"facet_index":0,"evidence_index":0,
            "unit_id":"c44385afad3ccc02.p0024.4",
            "quote":"เนื่องจากกลุ่มตัวอย่างเป็นตัวแทนของประชากร ซึ่งผู้วิจัยคิดเลือกมาจากระบบประชากรเพื่อใช้เก็บข้อมูลในกระบวนการวิจัย"}},
}
ELIGIBLE_JOBS = (*PRIVATE_JOB_IDS, *TRIM_RULES, *CHAT_RULES)
PRIVATE_FIELDS = {"reference_answer", "grounding", "facets", "history_evidence", "expected_behavior"}


def field_diff(before, after):
    return {key: {"before": before[key], "after": after[key]}
        for key in before if before[key] != after[key]}


def normalization_rule(job_id):
    if job_id in PRIVATE_JOB_IDS:
        index = PRIVATE_JOB_IDS.index(job_id)
        return {"version": NORMALIZATION_VERSION, "kind": "private_missing_inputs",
            "blueprint_index": index, "request": list(PRIVATE_REQUESTS[index])}
    if job_id in TRIM_RULES:
        return {"version": NORMALIZATION_VERSION, "kind": "requested_facet_subset", **deepcopy(TRIM_RULES[job_id])}
    if job_id in CHAT_RULES:
        return {"version": NORMALIZATION_VERSION, "kind": "requested_chat_gold", **deepcopy(CHAT_RULES[job_id])}
    raise ValueError("This job has no authorized source-only gold normalization rule")


def target_index(job):
    return CHAT_RULES.get(job["job_id"],{}).get("turn_index",1)-1


def fixed_rows(saved,job,row):
    rows=deepcopy(saved["questions"])
    rows[target_index(job)]=row
    return rows


def approved_gold_checkpoint(root,context,job):
    if job["job_id"] not in CHAT_RULES:
        return approved_checkpoint(root,context,job)
    path=root/"data/study_v2/new_question_jobs"/(job["job_id"]+".json")
    saved=read_json(path)
    if (saved["job_hash"]!=digest([context,job]) or saved["authoring_version"]!=author.AUTHORING_VERSION
            or saved["source_groups"]!=job["source_groups"] or not saved["verification"][-1]["approved"]
            or len(saved["questions"])!=3):
        raise ValueError("Expected an approved three-turn checkpoint from this exact locked job")
    for i,row in enumerate(saved["questions"],1):
        if (row["question_id"]!=job["job_id"]+f"-t{i}" or row["conversation_id"]!=job["conversation_id"]
                or row["turn_index"]!=i or row["split"]!="new50" or row["pattern"]!=job["pattern"]
                or row["verification_status"]!="ai_verified" or row["human_reviewed"] is not False):
            raise ValueError("Approved chat identity/labels changed")
    return path,saved


def normalized_case(saved, job):
    """Apply fixed rules; preserve every non-authorized case field exactly."""
    job_id = job["job_id"]
    rule = normalization_rule(job_id)
    chat=job_id in CHAT_RULES
    if (not chat and (job["pattern"] != "single" or job["conversation_id"] is not None or len(saved["questions"]) != 1)) or (
            chat and (job["pattern"]=="single" or job["conversation_id"]!=job_id or len(saved["questions"])!=3)):
        raise ValueError("Gold normalization is restricted to the named single-question jobs")
    before = saved["questions"][target_index(job)]
    row = deepcopy(before)
    if rule["kind"] == "private_missing_inputs":
        code = "NEW50-" + job_id.upper()
        blueprint = author.PRIVATE_BLUEPRINTS[rule["blueprint_index"]].format(code=code)
        if (job["categories"] != ["unanswerable"] or job["source_units"] or job["source_groups"]
                or job.get("question_blueprint") != blueprint or before["question"] != blueprint):
            raise ValueError("Private normalization requires the exact unattached frozen blueprint and empty source pack")
        target, missing = rule["request"]
        row.update(reference_answer=f"ยังระบุ{target}ของโครงการส่วนตัว {code} ไม่ได้ กรุณาส่ง{missing}ก่อน",
            grounding="unanswerable", facets=[], history_evidence=[],
            expected_behavior=f"ระบุว่าข้อมูลส่วนตัวไม่เพียงพอและขอ{missing} ไม่คาดเดา{target}")
        allowed = PRIVATE_FIELDS
    elif rule["kind"]=="requested_chat_gold":
        bare=before["question"].split("\nข้อมูลโครงการส่วนตัวของฉันสำหรับจำในบทสนทนานี้:")[0]
        if bare!=rule["question"] or before["grounding"]!="corpus":
            raise ValueError("Chat gold correction requires the exact source-audited question/turn scope")
        if "kept_facet_indices" in rule:
            selected=[deepcopy(before["facets"][i]) for i in rule["kept_facet_indices"]]
            if [f["description"] for f in selected]!=rule["requested_parts"]:
                raise ValueError("Chat facet trim does not match its requested literal source aspects")
            row["facets"]=selected
        elif "facets" in rule:
            row["facets"]=deepcopy(rule["facets"])
        else:
            correction=rule["facet_evidence_correction"]
            evidence=row["facets"][correction["facet_index"]]["evidence"][correction["evidence_index"]]
            if evidence["unit_id"]!=correction["unit_id"]:
                raise ValueError("The definition evidence correction requires its exact original source unit")
            evidence["quotes"]=[correction["quote"]]
        if "reference_answer" in rule:
            row["reference_answer"]=rule["reference_answer"]
        allowed={"facets","reference_answer"} if "reference_answer" in rule else {"facets"}
    else:
        if before["question"] != rule["question"] or before["grounding"] not in {"corpus","mixed"}:
            raise ValueError("Facet trim requires the exact source-audited question scope")
        indices = rule["kept_facet_indices"]
        if max(indices) >= len(before["facets"]):
            raise ValueError("Original gold does not contain the specified literal facet subset")
        selected = [deepcopy(before["facets"][i]) for i in indices]
        if [facet["description"] for facet in selected] != rule["requested_parts"]:
            raise ValueError("Original selected facets do not match the requested source-audited aspects")
        row["facets"] = selected
        allowed = {"facets"}
    diff = field_diff(before, row)
    if not set(diff) <= allowed:
        raise ValueError("Gold normalization changed an unauthorized case field")
    rows=fixed_rows(saved,job,row)
    draft = case_schema(job["categories"]).model_validate({f"turn_{i}":{k:r[k] for k in CaseDraft.model_fields}
        for i,r in enumerate(rows,1)} if chat else {"cases":[{k:row[k] for k in CaseDraft.model_fields}]})
    author._validate_proposal(draft, job, {u["unit_id"]:u for u in job["source_units"]})
    if [c.model_dump() for c in draft.cases] != [{k:r[k] for k in CaseDraft.model_fields} for r in rows]:
        raise ValueError("Frozen validation would change the deterministic gold correction")
    require_single_behavior(rows)
    return row, rule, diff


def normalization_inputs(context, job, saved, rule):
    return {"locked_context": deepcopy(context), "job_hash": digest([context, job]),
        "job_id": job["job_id"], "question_hash": digest(saved["questions"][target_index(job)]["question"]),
        "original_case_hash": digest(saved["questions"][target_index(job)]), "source_pack_hash": digest(job["source_units"]),
        "rule_hash": digest(rule)}


def normalization_review_prompt(job, rows):
    if isinstance(rows,dict):
        rows=[rows]
    prompt = verifier_prompt(job, [{k:row[k] for k in CaseDraft.model_fields} for row in rows],
        {u["unit_id"]:u for u in job["source_units"]})
    if job["job_id"] in PRIVATE_JOB_IDS:
        prompt += "\n" + UNANSWERABLE_REVIEW_VERSION + UNANSWERABLE_REVIEW_NOTE
    return prompt


def normalize(root, config, job_id):
    unpublished(root)
    context, jobs = guarded_context(root, config)
    if job_id not in ELIGIBLE_JOBS:
        raise ValueError("This job has no authorized source-only gold normalization rule")
    job = jobs[job_id]
    checkpoint, saved = approved_gold_checkpoint(root, context, job)
    if "source_only_gold_normalization" in saved:
        row, _, _ = normalized_case(saved, job)
        if row != saved["questions"][target_index(job)]:
            raise ValueError("An existing gold normalization differs from its fixed rule")
        print(job_id + " already normalized; no API call", flush=True)
        return saved
    row, rule, diff = normalized_case(saved, job)
    original_bytes = checkpoint.read_bytes()
    before_hash = digest(saved)
    archive = root / "data/study_v2/new_question_gold_normalizations" / job_id / before_hash
    archive.mkdir(parents=True, exist_ok=True)
    original_path = archive / "original.json"
    if original_path.exists() and original_path.read_bytes() != original_bytes:
        raise ValueError("Existing gold-normalization original archive differs")
    if not original_path.exists():
        original_path.write_bytes(original_bytes)
    helper_source = archive / "helper_source.py"
    helper_bytes = Path(__file__).read_bytes()
    if helper_source.exists() and helper_source.read_bytes() != helper_bytes:
        raise ValueError("Existing gold-normalization helper archive differs")
    if not helper_source.exists():
        helper_source.write_bytes(helper_bytes)
    namespace = NORMALIZATION_VERSION + ":" + digest([context, job, before_hash])
    client = client_for(root, config, PHASE, namespace)
    proposed_rows=fixed_rows(saved,job,row)
    prompt = normalization_review_prompt(job, proposed_rows)
    verdict = checked_call(client, prompt, Verdict, max_tokens=1600)
    inputs = normalization_inputs(context, job, saved, rule)
    usage = client.summary()
    record = {"version": NORMALIZATION_VERSION, "job_id": job_id, "job_hash": saved["job_hash"],
        "test_lock_hash": context["test_lock_hash"], "plan_hash": digest(read_json(root/"data/study_v2/new50_plan.json")),
        "original_checkpoint_hash": before_hash, "original_bytes_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "original_path": original_path.relative_to(root).as_posix(), "rule": rule, "rule_hash": digest(rule),
        "inputs": inputs, "inputs_hash": digest(inputs), "field_diff": diff, "changed_fields": sorted(diff),
        "before_case_hash": digest(saved["questions"][target_index(job)]), "after_case_hash": digest(row), "proposed_case": row,
        "turn_index":target_index(job)+1,
        "preserved_turn_hashes":{str(i+1):digest(r) for i,r in enumerate(saved["questions"]) if i!=target_index(job)},
        "verification": verdict.model_dump(), "frozen_review_prompt_hash": digest(prompt),
        "review_extension_version": UNANSWERABLE_REVIEW_VERSION if job_id in PRIVATE_JOB_IDS else None,
        "phase": PHASE, "batch": BATCH, "namespace": STUDY_V2_VERSION + ":" + namespace,
        "review_usage": usage, "helper_source_hash": digest(helper_source.read_text(encoding="utf-8")),
        "helper_source_path": helper_source.relative_to(root).as_posix(),
        "before_publication": True, "no_method_answers_or_scores_read": True, "human_reviewed": False,
        "created_at": datetime.now(timezone.utc).isoformat()}
    record_path = archive / "normalization.json"
    write_json(record_path, record)
    if not verdict.approved:
        raise ValueError("Fixed source-only gold correction was independently rejected; original checkpoint retained")
    unpublished(root)
    current_context, current_jobs = guarded_context(root, config)
    if current_context != context or current_jobs[job_id] != job or checkpoint.read_bytes() != original_bytes:
        raise ValueError("Locked inputs or approved checkpoint changed during gold normalization")
    result = deepcopy(saved)
    result["questions"] = proposed_rows
    result["verification"] = [*saved["verification"], verdict.model_dump()]
    result["usage"] = combined_usage(saved.get("usage",{}), usage)
    result["source_only_gold_normalization"] = {"version": NORMALIZATION_VERSION,
        "original_checkpoint_hash": before_hash, "audit_path": record_path.relative_to(root).as_posix(),
        "audit_hash": digest(record), "changed_fields": sorted(diff),
        "review_extension_version": record["review_extension_version"],
        "before_publication": True, "no_method_answers_or_scores_read": True, "human_reviewed": False}
    write_json(checkpoint, result)
    print(job_id + " source-only gold normalization approved", flush=True)
    return result


def main():
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", required=True, choices=ELIGIBLE_JOBS)
    args = parser.parse_args()
    if len(args.jobs) != len(set(args.jobs)):
        parser.error("Do not repeat a normalization job")
    root, config = setup(ROOT)
    for job_id in args.jobs:
        normalize(root, config, job_id)


if __name__ == "__main__":
    main()
