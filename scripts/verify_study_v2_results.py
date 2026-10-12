"""Verify v2 saved answers, grades, locked sources and API provenance; no API calls."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raglab.cli import setup
from raglab.conversation import history_tokens, transcript
from raglab.core import Chunk, TokenCounter, context_text, digest, read_json, read_jsonl, write_json
from raglab.database import connect
from raglab.study import pilot_ids
from raglab.study_data import source_partition
from raglab.study_types import AnswerGrade, ChatAnswer
from raglab.study_v2.base import MAIN_METHODS, M3_CONTROLS, decode_structured, load_effective_cases, load_snapshot, original_snapshot, paths
from raglab.study_v2.audit import PDFConflictCheck, gold_audit_schema
from raglab.study_v2.answerability import (ANSWERABILITY_PROMPT, ANSWERABILITY_VERSION, SCOPE_VERSION,
    AnswerabilityVerdict, _validate as validate_answerability, verify_answerability_overlay, verify_reference_scope_confirmation)
from raglab.study_v2.grading import (EVALUATOR_VERSION, ROUND_GUIDANCE, RUBRIC, RoundGrade,
    _grade_only, _retrieved_sources, _unit_id, _validate_spans, _visible_user_sources, consistency_issues,
    candidate_citation_ids, candidate_span_catalog, check_slot_specs, decode_span_grade, grade_schema,
    literal_span_catalog, proof_span_ids, wire_grade_schema)
from raglab.study_v2.questions import CHAT_TARGETS, SINGLE_TARGETS, _used_pages
from raglab.study_v2.resolutions import RESOLUTION_PROMPT, RESOLUTION_VERSION, verified_pdf_sources
from raglab.study_v2.m3 import M3_VERSION, decode_rank_batch, rank_batch_schema, rank_span_catalog


def require(value, message):
    if not value:
        raise ValueError(message)


def original_json(prompt, marker):
    """Decode the actual request string, retaining its insertion order for tokens."""
    require(isinstance(prompt, str) and marker in prompt, "Recorded prompt lacks its structured input")
    payload, _ = json.JSONDecoder().raw_decode(prompt[prompt.index(marker):])
    return payload


def transport_schema(response_type):
    """Reproduce OpenRouter's wire normalization without changing local constraints."""
    schema = response_type.model_json_schema()
    def require_all(node):
        if isinstance(node,dict):
            node.pop("default",None)
            if node.get("maxItems")==0:
                node.pop("maxItems")
            if "properties" in node:
                node["required"]=list(node["properties"])
                node["additionalProperties"]=False
            for value in node.values():
                require_all(value)
        elif isinstance(node,list):
            for value in node:
                require_all(value)
    require_all(schema)
    return schema


def check_locks(root, config, stage):
    data, _ = paths(root)
    protected = read_json(data / "protected_original.json")
    for name, expected in protected.items():
        require(digest((root/name).read_bytes().hex()) == expected, f"Protected original changed: {name}")
    lock = read_json(data / "run_lock.json")
    require(lock["config"] == asdict(config), "Current configuration differs from frozen v2 configuration")
    require(lock["history_tokens"] == 2048 and lock["config"]["context_tokens"] == 4096, "Locked token budgets differ")
    require(lock["m3_candidates"] == 50 and lock["m3_batch_size"] == 5 and lock["m3_rerank_workers"] == 2,
            "Locked M3 protocol differs")
    for name, expected in lock["source_hashes"].items():
        require(digest((root/name).read_text(encoding="utf-8")) == expected, f"Live frozen source changed: {name}")
        require(digest((data/"source_snapshot"/name).read_text(encoding="utf-8")) == expected, f"Source snapshot changed: {name}")
    for name, value in lock["providers"].items():
        require(os.environ.get(name, "") == value, f"Frozen provider routing changed: {name}")
    if lock.get("development_origin"):
        from raglab.study_v2.experiment import validate_development_origin
        require(validate_development_origin(root,lock)==lock["run_id"], "Development revision changed the preserved generation run ID")
        require(lock["lock_hash"]==digest({k:v for k,v in lock.items() if k not in {"run_id","lock_hash"}}), "Revised development lock hash changed")
    else:
        require(digest({k:v for k,v in lock.items() if k != "run_id"})[:20] == lock["run_id"], "v2 run lock hash changed")
    original = original_snapshot(root)
    require(lock["original_study_hash"] == original["study_hash"], "Original snapshot differs from v2 lock")
    require(lock["audited_original_hash"] == digest(load_effective_cases(root)[:150]), "Original reference audit changed after lock")
    if stage == "final":
        require(read_json(data/"test_lock.json") == lock, "v2 test protocol differs from the development lock")
    return lock, original, protected


def check_gold(root, config, questions, original, corpus, final):
    data, _ = paths(root)
    units = {u["unit_id"]:u for u in corpus["units"]}
    require(corpus["corpus_hash"] == digest({k:v for k,v in corpus.items() if k != "corpus_hash"}), "Frozen corpus hash changed")
    require(len(units) == len(corpus["units"]), "Duplicate corpus unit")
    require(len({u["document_id"] for u in units.values()}) == 10, "The corpus must contain the ten supplied books")
    prior, quotes, pdf_sources_count, resolution_spans = defaultdict(dict), 0, 0, 0
    for q in sorted(questions, key=lambda x:(x["conversation_id"] or x["question_id"], x["turn_index"])):
        pdf_sources = verified_pdf_sources(root,q)
        require(len({u["unit_id"] for u in pdf_sources})==len(pdf_sources), "Duplicate authoritative PDF source")
        pdf_sources_count += len(pdf_sources)
        resolved_sources = {**units,**{u["unit_id"]:u for u in pdf_sources}}
        answerability_overlay = verify_answerability_overlay(root,q)
        scope_confirmation = verify_reference_scope_confirmation(root,q)
        machine_case = read_json(root/scope_confirmation["proof_record_path"])["before_case"] if scope_confirmation else q
        for facet in q["facets"]:
            for evidence in facet["evidence"]:
                require(evidence["unit_id"] in units, f"Unknown gold unit: {q['question_id']}")
                for quote in evidence["quotes"]:
                    require(quote.strip() and quote in units[evidence["unit_id"]]["text"], f"Nonliteral gold span: {q['question_id']}/{evidence['unit_id']}")
                    quotes += 1
        resolution = machine_case.get("reference_resolution")
        if resolution:
            record = read_json(data/"resolution_checkpoints"/(q["question_id"]+".json"))
            require(record["resolved_case_hash"]==digest(record["resolved_case"]), "Original source-only resolution checkpoint hash changed")
            if machine_case.get("answerability_overlay"):
                allowed = {"grounding","facets","reference_answer","effective_expected_behavior","answerability_overlay","reference_audit","audited_source_references"}
                require(all(machine_case.get(k)==v for k,v in record["resolved_case"].items() if k not in allowed)
                    and set(machine_case)-set(record["resolved_case"])<=allowed, "Answerability exception changed fields outside its dedicated scope")
            else:
                require(record["resolved_case"]==machine_case, "Effective source-only reference resolution changed")
            require(record["input_hash"]==resolution["input_hash"] and record["initial_audit_hash"]==resolution["initial_audit_hash"], "Reference-resolution provenance hash differs")
            machine_pdf_sources = verified_pdf_sources(root,machine_case)
            require(record["PDF_literal_sources"]==machine_pdf_sources and resolution["human_reviewed"] is False, "PDF resolution source/review label differs")
            require(machine_case["reference_audit"]["PDF_literal_sources"]==machine_pdf_sources and machine_case["reference_audit"]["corpus_transcription_unchanged"], "Reference resolution changed source transcription or hid PDF proof")
            for evidence in resolution["supporting_evidence"]:
                require(evidence["unit_id"] in resolved_sources, "Unknown reference-resolution supporting source")
                for quote in evidence["quotes"]:
                    require(quote.strip() and quote in resolved_sources[evidence["unit_id"]]["text"], "Nonliteral reference-resolution book/PDF span")
                    resolution_spans += 1
        cid = q["conversation_id"]
        for h in q.get("history_evidence", []):
            require(cid and h["turn_id"] in prior[cid] and h["quote"] in prior[cid][h["turn_id"]],
                    f"Gold history span is not a literal prior user turn: {q['question_id']}")
        if cid:
            prior[cid][f"t{q['turn_index']}:user"] = q["question"]
        require(q.get("human_reviewed") is False, "AI references must not claim human review")
    if not final:
        return {"literal_gold_spans":quotes, "confirmed_pdf_sources":pdf_sources_count,
                "literal_resolution_spans":resolution_spans,"new50_source_groups":None}
    require(len(questions) == 200 and len({q["question_id"] for q in questions}) == 200, "Need exactly 200 distinct gold IDs")
    require(Counter(q["split"] for q in questions) == {"dev":30,"test":120,"new50":50}, "Frozen split counts differ")
    new = [q for q in questions if q["split"] == "new50"]
    require(new == read_jsonl(data/"new_questions.jsonl"), "Frozen new50 differs from authored questions")
    require(Counter(q["category"] for q in new if not q["conversation_id"]) == SINGLE_TARGETS, "New50 single quotas differ")
    require(Counter(q["category"] for q in new if q["conversation_id"]) == CHAT_TARGETS, "New50 chat quotas differ")
    expected_ids = {f"n{n:03}-t1" for n in range(1,36)} | {f"nc{n:02}-t{t}" for n in range(1,6) for t in range(1,4)}
    require({q["question_id"] for q in new} == expected_ids, "New50 fixed IDs differ")
    groups, _ = source_partition(corpus, config.seed)
    group_for = {u["unit_id"]:gid for gid, us in groups.items() for u in us}
    def sources(cases):
        return {e["unit_id"] for q in cases for f in q["facets"] for e in f["evidence"]}
    used_pages = _used_pages(original["questions"]+questions[:150],units)
    excluded = {gid for gid,us in groups.items() if any((u["document_id"],u["pdf_page"]) in used_pages for u in us)}
    owners, books, chats = {}, set(), defaultdict(list)
    for q in new:
        owner = q["conversation_id"] or q["question_id"]
        if q["conversation_id"]:
            chats[q["conversation_id"]].append(q)
        for source_id in sources([q]):
            gid = group_for[source_id]
            require(gid not in excluded, "New50 gold shares an original or audited original source page/dependency group")
            require(gid not in owners or owners[gid] == owner, "New50 jobs share a source page/dependency group")
            owners[gid] = owner
            books.add(units[source_id]["document_id"])
    require(len(books) == 10, "Book-grounded new50 does not represent all ten books")
    require(set(chats) == {f"nc{n:02}" for n in range(1,6)} and all(sorted(q["turn_index"] for q in qs)==[1,2,3] for qs in chats.values()),
            "New50 conversations must each contain all three turns")
    manifest = read_json(data/"new_questions_manifest.json")
    require(manifest["questions_hash"] == digest(new), "New50 authoring manifest hash changed")
    require(manifest["test_lock_hash"] == digest(read_json(data/"test_lock.json")), "New50 authoring did not use the frozen test lock")
    return {"literal_gold_spans":quotes,"confirmed_pdf_sources":pdf_sources_count,
            "literal_resolution_spans":resolution_spans,"new50_source_groups":len(owners), "new50_books":len(books)}


def load_records(run_id):
    with connect() as db:
        raw = [r[0] for r in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s", (run_id,)).fetchall()]
        grades = db.execute("SELECT method,question_id,evaluator_version,answer_hash,gold_hash,payload FROM raglab.study_grades WHERE run_id=%s AND evaluator_version=%s", (run_id,EVALUATOR_VERSION)).fetchall()
    return raw, grades


def cache_records(rows, grades, proof_records=(), resolution_records=(), answerability_records=()):
    keys = {e["cache_key"] for r in rows for e in r.get("usage",{}).get("events",[])}
    keys |= {e["cache_key"] for g in grades for round_ in g[5].get("rounds",[]) for e in round_.get("usage",{}).get("events",[])}
    keys |= {e["cache_key"] for r in list(proof_records)+list(resolution_records)+list(answerability_records) for e in r.get("usage",{}).get("events",[])}
    cache = {}
    with connect() as db:
        ordered = sorted(keys)
        for start in range(0,len(ordered),1000):
            cache.update(db.execute("SELECT key,response FROM raglab.cache WHERE key=ANY(%s)", (ordered[start:start+1000],)).fetchall())
    require(set(cache)==keys, f"Missing {len(keys-set(cache))} recorded API cache entries")
    return cache


def check_pdf_request_provenance(root,config,proof_records,resolution_records,questions,cache):
    """Retain raw VL findings; truth comes from independently confirmed images."""
    data,_ = paths(root)
    pages = {p["page_id"]:p for p in read_jsonl(root/"data/prepared/pages.jsonl")}
    documents = {d["document_id"]:d for d in read_json(root/"data/prepared/manifest.json")["documents"]}
    for record in proof_records:
        page = pages[record["page_id"]]
        require((record["filename"],record["pdf_page"])==(page["filename"],page["pdf_page"]), "PDF inspection references another original book/page")
        doc = documents[page["document_id"]]
        require(hashlib.sha256((root/"book"/doc["filename"]).read_bytes()).hexdigest()==doc["sha256"], "Original PDF bytes changed beneath an image proof")
        original_image = (root/page["image_path"]).read_bytes()
        require(hashlib.sha256(original_image).hexdigest()==record["source_image_sha256"], "PDF inspection image differs from original page")
        require(record["corpus_modified"] is False and record.get("gold_modified",False) is False and record["human_reviewed"] is False, "Image inspection falsely claims source/gold mutation or human review")
        validation = record["independent_visual_validation"]
        require(validation["status"]=="confirmed" and validation.get("reviewer") and validation.get("human_reviewed",False) is False, "PDF truth lacks independent AI visual confirmation")
        require(validation["source_image_sha256"]==record["source_image_sha256"] and validation["literal_visible_text"], "Independent PDF proof source or literal text differs")
        evidence_path = (root/validation["evidence_image_path"]).resolve()
        require(evidence_path.is_relative_to(root.resolve()) and evidence_path.suffix.lower() in {".jpg",".jpeg",".png",".webp"}, "Independent image proof escaped the workspace")
        require(hashlib.sha256(evidence_path.read_bytes()).hexdigest()==validation["evidence_image_sha256"], "Independent visual evidence pixels changed")
        events = record.get("usage",{}).get("events",[])
        if record["version"]=="independent-source-image-check-v1":
            require(not events and "verdict" not in record and validation.get("reviewed_at"), "Direct AI image proof falsely claims a vision API result")
            continue
        require(bool(events), "PDF proof lacks recorded vision API provenance")
        actual = cache[events[-1]["cache_key"]]
        request = actual["_request"]["payload"]
        require(request["model"]==config.vision_model and request["response_format"]["json_schema"]["name"]=="PDFConflictCheck", "PDF proof cache contains another model/schema")
        content = request["messages"][1]["content"]
        texts = [p["text"] for p in content if p["type"]=="text"]
        supplied = original_json(texts[-1],'{"page_id":')
        require((supplied["page_id"],supplied["filename"],supplied["pdf_page"])==(record["page_id"],record["filename"],record["pdf_page"]), "Recorded vision request read another page")
        image_url = "data:image/jpeg;base64,"+base64.b64encode(original_image).decode("ascii")
        expected_marker = "<image sha256="+digest(image_url)+">"
        require([p["image_url"]["url"] for p in content if p["type"]=="image_url"]==[expected_marker], "Recorded vision pixels differ from original PDF page pixels")
        require(decode_structured(PDFConflictCheck,actual["choices"][0]["message"]["content"]).model_dump()==record["verdict"], "Raw VL finding was rewritten after independent visual confirmation")
    cases = {q["question_id"]:q for q in questions}
    audited = {q["question_id"]:q for q in read_jsonl(data/"audited_original.jsonl")}
    initial_records = {r["question_id"]:r for r in read_jsonl(data/"audit_records.jsonl")}
    corpus_units = {u["unit_id"]:u for u in read_json(root/"data/corpus.json")["units"]} if resolution_records else {}
    for record in resolution_records:
        case = record["resolved_case"]
        require(record["initial_case_hash"]==digest(audited[record["question_id"]]), "Initial audit changed beneath source-only resolution")
        require(record["initial_audit_hash"]==digest(initial_records[record["question_id"]]), "Original audit checkpoint changed beneath source-only resolution")
        events = record["usage"].get("events",[])
        if not events:
            require(record["needs_review"] and record["verdict"]["status"]=="needs_review", "A successful source-only resolution lacks independent API provenance")
            continue
        actual = cache[events[-1]["cache_key"]]
        request = actual["_request"]["payload"]
        supplied = original_json(request["messages"][1]["content"],'{"question":')
        require(set(supplied)=={"question","reference_answer","facets","grounding","category","expected_behavior","history_evidence","prior_user_turns","initial_audit","corpus_sources","PDF_literal_sources"}, "Competitor answer/score entered source-only reference resolution")
        require(supplied["question"]==case["question"] and supplied["reference_answer"]==audited[record["question_id"]]["reference_answer"], "Source-only resolution changed its initial question/reference input")
        for key in ("facets","grounding","category","expected_behavior","history_evidence"):
            require(supplied[key]==audited[record["question_id"]].get(key,[] if key=="history_evidence" else None), f"Source-only resolution initial input differs: {key}")
        require(supplied["initial_audit"]==initial_records[record["question_id"]]["verdict"], "Source-only resolution received another initial verdict")
        require(supplied["PDF_literal_sources"]==record["candidate_PDF_literal_sources"], "Recorded resolution PDF truth inputs differ")
        verified_pdf_sources(root,{"PDF_literal_sources":supplied["PDF_literal_sources"]})
        require(all(u in supplied["PDF_literal_sources"] for u in case["PDF_literal_sources"]), "Resolved PDF truth was absent from its actual request")
        require(digest({u["unit_id"]:u for u in supplied["corpus_sources"]})==record["source_units_hash"], "Source-only resolution corpus-source hash differs")
        require({u["unit_id"]:u for u in supplied["corpus_sources"]}==record["candidate_sources"], "Recorded resolution source text differs")
        require(all(u["unit_id"] in corpus_units and u==corpus_units[u["unit_id"]] for u in supplied["corpus_sources"]), "Source-only resolution used altered corpus text")
        require(request["model"]==config.answer_model and request["response_format"]["json_schema"]["name"]==gold_audit_schema(
            {**record["candidate_sources"],**{u["unit_id"]:u for u in supplied["PDF_literal_sources"]}}).__name__, "Source-only resolution used another model/schema")
        require(record["version"]==RESOLUTION_VERSION and record["input_hash"]==digest({
            "version":RESOLUTION_VERSION,"prompt":RESOLUTION_PROMPT,"payload":supplied,"config":asdict(config),
            "providers":{k:os.environ.get(k,"") for k in ("OPENROUTER_PROVIDERS","OPENROUTER_ANSWER_PROVIDERS")},
            "initial_audit_hash":record["initial_audit_hash"]}), "Source-only resolution request fingerprint differs")
        response_type = gold_audit_schema({**record["candidate_sources"],**{u["unit_id"]:u for u in supplied["PDF_literal_sources"]}})
        require(decode_structured(response_type,actual["choices"][0]["message"]["content"]).model_dump()==record["raw_verdict"], "Raw source-only resolution response changed")
        for turn in supplied["prior_user_turns"]:
            require(turn["role"]=="user" and any(q["conversation_id"]==case["conversation_id"] and q["turn_index"]<case["turn_index"]
                and turn["turn_id"]==f"t{q['turn_index']}:user" and turn["content"]==q["question"] for q in questions), "Source-only resolution received invented/gold assistant history")
        expected_prior = [{"turn_id":f"t{q['turn_index']}:user","role":"user","content":q["question"]}
            for q in sorted(questions,key=lambda q:q["turn_index"]) if case["conversation_id"]
            and q["conversation_id"]==case["conversation_id"] and q["turn_index"]<case["turn_index"]]
        require(supplied["prior_user_turns"]==expected_prior, "Source-only resolution omitted an actual earlier user turn")


def check_answerability_requests(root,config,records,original,units,cache):
    originals = {q["question_id"]:q for q in original["questions"]}
    for record in records:
        case = originals[record["question_id"]]
        require(record["original_case"]==case and record["original_case_hash"]==digest(case), "Answerability proof changed the protected original question")
        require(record["human_reviewed"] is False and record["corpus_modified"] is False, "Answerability proof falsely claims human/source changes")
        sources = {uid:units[uid] for uid in sorted(record["source_unit_ids"])}
        require(digest(sources)==record["source_units_hash"], "Answerability input source hash changed")
        events = record["usage"]["events"]
        require(bool(events), "Answerability exception lacks independent API provenance")
        response = cache[events[-1]["cache_key"]]
        request = response["_request"]["payload"]
        require(request["model"]==config.answer_model and request["response_format"]["json_schema"]["name"]=="AnswerabilityVerdict", "Answerability repair used another model/schema")
        supplied = original_json(request["messages"][1]["content"],'{"original_question":')
        prior = [{"turn_id":f"t{q['turn_index']}:user","role":"user","content":q["question"]}
            for q in original["questions"] if case["conversation_id"] and q["conversation_id"]==case["conversation_id"] and q["turn_index"]<case["turn_index"]]
        expected = {"original_question":case["question"],"original_grounding":case["grounding"],
            "original_reference_answer":case["reference_answer"],"original_facets":case["facets"],"prior_user_turns":prior,"source_units":list(sources.values())}
        require(supplied==expected, "Answerability exception saw invented history, gold methods or altered sources")
        require(record["version"]==ANSWERABILITY_VERSION and record["input_hash"]==digest({
            "version":ANSWERABILITY_VERSION,"prompt":ANSWERABILITY_PROMPT,"payload":supplied,
            "original_case_hash":digest(case),"config":asdict(config),
            "providers":{k:os.environ.get(k,"") for k in ("OPENROUTER_PROVIDERS","OPENROUTER_ANSWER_PROVIDERS")}}), "Answerability repair fingerprint differs")
        result = decode_structured(AnswerabilityVerdict,response["choices"][0]["message"]["content"])
        validate_answerability(result,sources)
        require(result.model_dump()==record["verdict"], "Answerability repair differs from actual cached output")


def _requests(row, cache, schema_prefix):
    found = []
    for event in row.get("usage",{}).get("events",[]):
        response = cache[event["cache_key"]]
        payload = response.get("_request",{}).get("payload",{})
        name = payload.get("response_format",{}).get("json_schema",{}).get("name","")
        if name.startswith(schema_prefix):
            found.append((payload,response,event))
    return found


def check_answer_prompt(row, counter, cache):
    requests = _requests(row, cache, "ChatAnswer")
    require(bool(requests), "No recorded ChatAnswer request in this trial")
    request, _, _ = requests[-1]
    supplied = original_json(request["messages"][1]["content"], '{"question":')
    require(set(supplied)=={"question","current_user_turn_id","resolution","history","memory","textbook_evidence"}, "Gold fields entered the answer input")
    for key, rowkey in (("question","question"),("current_user_turn_id","current_user_turn_id"),("resolution","resolution"),
                         ("history","history_visible"),("memory","memory"),("textbook_evidence","context")):
        require(supplied[key]==row[rowkey], f"Recorded answer input differs: {key}")
    require(history_tokens(supplied["history"],supplied["memory"],counter)==row["history_tokens"]<=2048,
            "Actual serialized answer history exceeds/differs from token budget")
    # Reranking is allowed source text/query only, never a gold answer/facet.
    for payload, _, _ in _requests(row,cache,"M3RankBatch_"):
        ranked = original_json(payload["messages"][1]["content"], '{"query":')
        require(set(ranked)=={"query","candidates"} and ranked["query"]==row["resolved_query"], "Gold or a different query entered the M3 reranker")
    return request


def check_answer_output(row,cache,allow_immutable_reuse=False):
    _,response,event = _requests(row,cache,"ChatAnswer")[-1]
    # Answer generation uses the original strict decoder for all methods.
    actual = ChatAnswer.model_validate_json(response["choices"][0]["message"]["content"])
    original_citations = {"citations":list(actual.citations),"history_citations":list(actual.history_citations)}
    actual.citations = sorted(set(re.findall(r"\[([^\[\]\s]+\.c\d+)\]",actual.answer)))
    actual.history_citations = sorted(set(re.findall(r"\[(t\d+:(?:user|assistant))\]",actual.answer)))
    expected_repair = original_citations if original_citations!={"citations":actual.citations,"history_citations":actual.history_citations} else None
    changed = [k for k,v in actual.model_dump().items() if row["answer"].get(k)!=v]
    if row.get("citation_metadata_repair")!=expected_repair:
        changed.append("citation_metadata_repair")
    if changed and allow_immutable_reuse:
        return {"question_id":row["question_id"],"method":row["method"],"changed_fields":changed,
            "cache_key":event["cache_key"],"immutable_source_answer_hash":digest(row["answer"]),
            "current_cached_answer_hash":digest(actual.model_dump()),
            "limitation":"Protected original JSON and original PostgreSQL agree; current cache cannot establish the historical API output."}
    require(row.get("citation_metadata_repair")==expected_repair, "Citation metadata repair differs from the actual cached answer")
    require(not changed, "Saved answer text/abstention differs from actual cached ChatAnswer output")
    return None


def check_history(row, lookup):
    cid, method = row["conversation_id"], row["method"]
    if method in MAIN_METHODS:
        prior = sorted([r for r in lookup.values() if cid and r["conversation_id"]==cid and r["method"]==method and r["turn_index"]<row["turn_index"]], key=lambda r:r["turn_index"])
        require([r["turn_index"] for r in prior]==list(range(1,row["turn_index"])), "Main conversation is missing a prior turn")
        require(row["history_before"]==transcript(prior), "Main history contains another method's or gold assistant answers")
    else:
        base = next((m for m in MAIN_METHODS if method.startswith(m)),None)
        require(base is not None and (row["question_id"],base) in lookup, "Control has no matching main trial")
        main = lookup[(row["question_id"],base)]
        expected = [] if method.endswith("_no_history") else main["history_before"]
        require(row["history_before"]==expected, "Control failed to replay its main's fixed actual history")
        if method.endswith("_no_history"):
            require(row["history_visible"]==[] and row["memory"]==[] and not row["history_enabled"], "History-off control saw dialogue memory")
        elif method in {"M2_rank","M2_mmr","M2_no_dependencies"} and "seed_candidates" in main["trace"]:
            require(row["trace"]["seed_candidates"]==main["trace"]["seed_candidates"] and row["trace"]["facets"]==main["trace"]["facets"], "M2 control candidates/facets differ")
        elif method in M3_CONTROLS and "seed_candidates" in main["trace"]:
            for key in ("version","query","seed_candidates","rrf_scores","bundle_hash","judgments","candidate_core","candidate_neighbors","rerank_batches"):
                require(row["trace"][key]==main["trace"][key], f"M3 control did not share main {key}")
            require(row["trace"]["replayed_main_ranking"], "M3 control did not replay main judgments")
            desired = main["trace"]["seed_candidates"] if method=="M3_no_rerank" else main["trace"]["reranked_seeds"]
            require(row["trace"]["reranked_seeds"]==desired, "M3 control ranking differs from specified control")
    require(row["history_hash"]==digest(row["history_before"]), "History integrity hash differs")
    prior_by_id = {m["turn_id"]:m for m in row["history_before"]}
    for message in row["history_visible"]:
        require(message["turn_id"] in prior_by_id and message==prior_by_id[message["turn_id"]], "Visible history contains a fabricated/foreign/future turn")
    for memory in row["memory"]:
        original = prior_by_id.get(memory["source_turn_id"])
        require(original is not None and memory["role"]==original["role"] and memory["quote"] and memory["quote"] in original["content"], "Memory is not a literal actual prior-turn quote")


def check_m3_trace(row, chunks):
    trace = row["trace"]
    if not row["method"].startswith("M3") or "seed_candidates" not in trace:
        return
    require(trace["version"]==M3_VERSION, "M3 trace uses another wire version")
    ids = trace["seed_candidates"]
    require(len(ids)<=50 and len(ids)==len(set(ids)) and set(ids)<=set(chunks), "Invalid M3 candidates")
    require(ids==sorted(trace["rrf_scores"],key=lambda x:(-trace["rrf_scores"][x],x)), "M3 seed order differs from weighted RRF scores")
    bundles = {cid:{"core":trace["candidate_core"][cid],"neighbors":trace["candidate_neighbors"][cid]} for cid in ids}
    require(trace["bundle_hash"]==digest(bundles), "M3 candidate bundle hash changed")
    require(set(trace["judgments"])==set(ids), "M3 omitted a reranking judgment")
    expected_batches = [ids[i:i+5] for i in range(0,len(ids),5)]
    require([batch["candidate_ids"] for batch in trace["rerank_batches"]]==expected_batches,
        "M3 batch wire provenance is incomplete or out of order")
    for cid, judgement in trace["judgments"].items():
        allowed = set(bundles[cid]["core"]+bundles[cid]["neighbors"])
        require(allowed<=set(chunks) and 0<=judgement["relevance"]<=4, "Unknown M3 bundle source or invalid relevance")
        require(judgement["relevance"]<2 or judgement["quotes"], "Direct-support M3 judgment lacks source spans")
        for q in judgement["quotes"]:
            require(q["chunk_id"] in allowed and q["quote"] and q["quote"] in chunks[q["chunk_id"]]["text"], "Nonliteral M3 supporting quote")
    if row["method"]!="M3_no_rerank":
        require(trace["reranked_seeds"]==sorted(ids,key=lambda x:(-trace["judgments"][x]["relevance"],-trace["rrf_scores"][x],x)), "M3 reranked order differs from judgments/tie breakers")


def check_m3_cached_judgments(row,chunks,cache):
    """Resolve the saved reranker slots/spans from its actual cached response."""
    trace = row["trace"]
    if not row["method"].startswith("M3") or "seed_candidates" not in trace or trace.get("replayed_main_ranking"):
        return
    require(trace["version"]==M3_VERSION, "M3 cached judgments use another wire version")
    saved_batches = {tuple(batch["candidate_ids"]):batch for batch in trace["rerank_batches"]}
    require(len(saved_batches)==len(trace["rerank_batches"]), "Duplicate M3 batch wire provenance")
    batches, latest_requests = {}, {}
    for request,response,_ in _requests(row,cache,"M3RankBatch_"):
        supplied = original_json(request["messages"][1]["content"],'{"query":')
        require(set(supplied)=={"query","candidates"} and supplied["query"]==trace["query"], "M3 cached ranking input contains gold or another query")
        latest_requests[tuple(c["seed_chunk_id"] for c in supplied["candidates"])] = (request,response,supplied)
    for request,response,supplied in latest_requests.values():
        candidates = supplied["candidates"]
        batch_ids = tuple(c["seed_chunk_id"] for c in candidates)
        require(1<=len(batch_ids)<=5 and len(set(batch_ids))==len(batch_ids), "Invalid cached M3 batch size/IDs")
        quotes = {}
        for i,candidate in enumerate(candidates):
            cid = candidate["seed_chunk_id"]
            require(set(candidate)=={"output_slot","seed_chunk_id","chunks"} and candidate["output_slot"]==f"candidate_{i}", "M3 candidate slot contains unexpected fields")
            require(cid in trace["seed_candidates"], "Cached M3 judged an unsupplied candidate")
            ordered = trace["candidate_core"][cid]+trace["candidate_neighbors"][cid]
            require([c["chunk_id"] for c in candidate["chunks"]]==ordered, "Cached M3 source bundle differs from saved trace")
            for source in candidate["chunks"]:
                chunk = chunks[source["chunk_id"]]
                require(set(source)=={"chunk_id","file","pdf_page","printed_page","kind","ordered_source_spans"}, "M3 source metadata contains gold fields")
                require((source["file"],source["pdf_page"],source["printed_page"],source["kind"])==
                    (chunk["filename"],chunk["pdf_page"],chunk["printed_page"],chunk["kind"]), "Cached M3 source reference differs")
                spans = []
                for start in range(0,len(chunk["text"]),360):
                    span_id = f"q{len(quotes)}"
                    quotes[span_id] = {"chunk_id":source["chunk_id"],"quote":chunk["text"][start:start+360]}
                    spans.append({"span_id":span_id,"text":quotes[span_id]["quote"]})
                require(source["ordered_source_spans"]==spans, "Cached M3 source spans differ from the original corpus")
        require(rank_span_catalog(candidates)==quotes, "M3 literal span catalog reconstruction differs")
        schema = rank_batch_schema(candidates)
        require(request["response_format"]["json_schema"]["name"]==schema.__name__
            and request["response_format"]["json_schema"]["schema"]==transport_schema(schema),
            "Cached M3 response uses another per-candidate batch schema")
        parsed = decode_structured(schema,response["choices"][0]["message"]["content"])
        reconstructed = decode_rank_batch(parsed,candidates)
        require(batch_ids in saved_batches and saved_batches[batch_ids]=={
            "candidate_ids":list(batch_ids),"input_hash":digest(supplied),
            "span_catalog_hash":digest(quotes),"schema_name":schema.__name__,
            "schema_hash":digest(schema.model_json_schema()),"raw_wire":parsed.model_dump()},
            "Saved M3 batch wire provenance differs from its actual cached request/response")
        # A validator retry for one batch supersedes its preceding response.
        batches[batch_ids] = reconstructed
    require(set(batches)=={tuple(trace["seed_candidates"][i:i+5]) for i in range(0,len(trace["seed_candidates"]),5)}, "Actual cached M3 reranker batches are incomplete")
    require(set(saved_batches)==set(batches), "Saved M3 batch provenance differs from actual cached batches")
    require({cid:j for batch in batches.values() for cid,j in batch.items()}==trace["judgments"], "Saved M3 judgments differ from actual cached reranker output")


def check_grade(row, raw, case, record, units, cache, root=None):
    method,qid,version,answer_hash,gold_hash,payload = record
    require(method==row["method"] and qid==row["question_id"], "Grade key differs")
    require(version==payload["evaluator_version"]==row["evaluator_version"]==EVALUATOR_VERSION, "Wrong evaluator version")
    require(answer_hash==digest({k:raw[k] for k in ("answer","context","history_visible","memory","question")}), "Grading checkpoint answer-input hash differs")
    require(gold_hash==digest(case)==payload["case_hash"], "Grading checkpoint gold hash differs")
    require(payload["answer_hash"]==digest(raw["answer"]), "Grader simple answer hash differs")
    require(row["ai_grade"]==payload["grade"] and row["grade_rounds"]==payload["rounds"] and row["judge_usage"]==payload["judge_usage"], "Exported grade differs from PostgreSQL grading record")
    require(row["grade_needs_review"]==payload["needs_review"] and row["grade_review_reason"]==payload["reason"], "Exported grade review labels differ")
    rounds = payload["rounds"]
    require(len(rounds) in {2,3} and [r["round"] for r in rounds]==["request_first","evidence_first"]+(["adjudication"] if len(rounds)==3 else []), "Need two independent rounds or three with adjudication")
    require(len({r["namespace"] for r in rounds})==len(rounds), "Grading rounds reused a cache namespace")
    retrieved = _retrieved_sources(raw["context"])
    cited = {e["unit_id"] for f in case["facets"] for e in f["evidence"]}
    cited |= {uid for cid in retrieved if (uid:=_unit_id(cid,units)) is not None}
    supplied_units = {uid:{k:units[uid][k] for k in ("unit_id","filename","pdf_page","printed_page","kind","text") if k in units[uid]} for uid in sorted(cited)}
    pdf_sources = verified_pdf_sources(root or Path.cwd(),case)
    answerability_overlay = verify_answerability_overlay(root or Path.cwd(),case)
    scope_confirmation = verify_reference_scope_confirmation(root or Path.cwd(),case)
    supplied_units.update({u["unit_id"]:{k:u[k] for k in ("unit_id","filename","pdf_page","printed_page","kind","text")} for u in pdf_sources})
    user_sources = _visible_user_sources(case,raw)
    sources = {"corpus":{uid:u["text"] for uid,u in supplied_units.items()},"retrieved":retrieved,"user_history":user_sources}
    catalog = literal_span_catalog(sources)
    candidate = raw["answer"]
    answer_catalog = candidate_span_catalog(candidate["answer"])
    actual_citations = candidate_citation_ids(raw)
    obligation_slots,claim_slots = check_slot_specs(case,answer_catalog)
    visible_ids,citation_ids = proof_span_ids(catalog,actual_citations)
    response_type, metric_requirements = grade_schema(case,raw)
    wire_type,_ = wire_grade_schema(case,raw,catalog,answer_catalog)
    blind = {"question":case["question"],"reference_answer":case["reference_answer"],"expected_behavior":case.get("effective_expected_behavior",case.get("expected_behavior","")),
        "grounding":case["grounding"],"facets":case["facets"],"gold_history_evidence":case.get("history_evidence",[]),
        "gold_source_units":supplied_units,"candidate":candidate,"citation_id_checks":{
            "unknown_book_citation_ids":[i for i in candidate.get("citations",[]) if i not in retrieved],
            "unknown_user_history_citation_ids":[i for i in candidate.get("history_citations",[]) if i not in user_sources],
            "observed_citation_validation_errors":raw.get("citation_validation_errors",[])},
        "retrieved_evidence":raw["context"],"actual_history":raw["history_visible"],"memory":raw["memory"],
        "current_user_turn_id":raw["current_user_turn_id"],"literal_user_sources":user_sources,
        "applicable_metric_requirements":metric_requirements,"PDF_literal_sources":pdf_sources,
        "answerability_overlay":answerability_overlay,"reference_scope_confirmation":scope_confirmation,
        "literal_span_catalog":catalog,"candidate_answer_span_catalog":answer_catalog,
        "obligation_slots":obligation_slots,"claim_slots":claim_slots,
        "visible_support_span_catalog_ids":visible_ids,"citation_span_catalog_ids":citation_ids}
    input_hash = digest({"answer_hash":digest(raw["answer"]),"case_hash":digest(case),"blind_input":blind,
                         "rubric":RUBRIC,"guidance":ROUND_GUIDANCE,"version":EVALUATOR_VERSION,
                         "response_schema":wire_type.model_json_schema(),"canonical_response_schema":response_type.model_json_schema()})
    require(input_hash==payload["input_hash"], "Blinded grading input hash differs")
    for r in rounds:
        require(r["prompt_version"]==EVALUATOR_VERSION and r["answer_hash"]==payload["answer_hash"] and r["case_hash"]==gold_hash and r["input_hash"]==input_hash, "Grading round provenance hashes differ")
        require(r["namespace"]==f"{EVALUATOR_VERSION}:{r['round']}:{input_hash}", "Grading round namespace differs")
        parsed = response_type.model_validate(r["grade"])
        require(not _validate_spans(parsed,sources), "Saved canonical grader evidence still contains a source alias")
        require(parsed.model_dump()==r["grade"] and consistency_issues(parsed,catalog,actual_citations)==r["consistency_issues"], "Grading literal spans or rubric flags differ")
        if r["round"]!="adjudication":
            require(not parsed.resolved_prior_reference_conflict and not parsed.conflict_resolution_reason, "A first-round grade claims to resolve a prior conflict")
        elif parsed.resolved_prior_reference_conflict:
            require(any(first["grade"]["reference_conflict"] for first in rounds[:2]), "Adjudication resolved a nonexistent prior conflict")
        events = r["usage"]["events"]
        require(bool(events), "Grade round has no saved API call")
        response = cache[events[-1]["cache_key"]]
        request = response["_request"]["payload"]
        require(request["response_format"]["json_schema"]["name"]==wire_type.__name__, "Grade cache contains another response schema")
        given = original_json(request["messages"][1]["content"], '{"question":')
        require(given==blind, "Recorded grading prompt differs or reveals method/old grades/costs")
        wire = decode_structured(wire_type,response["choices"][0]["message"]["content"])
        require(wire.model_dump()==r["raw_wire_grade"] and list(wire.supporting_span_ids)==r["wire_supporting_span_ids"], "Saved raw wire grade differs from the actual cached evaluator output")
        require(r["literal_span_catalog_hash"]==digest(catalog), "Literal grading span catalog hash changed")
        require(r["candidate_span_catalog_hash"]==digest(answer_catalog), "Candidate answer span catalog hash changed")
        require(r["obligation_slots_hash"]==digest(obligation_slots), "Grading obligation slot hash changed")
        require(r["claim_slots_hash"]==digest(claim_slots), "Grading candidate claim slot hash changed")
        require(r["wire_schema_name"]==wire_type.__name__ and r["wire_schema_hash"]==digest(wire_type.model_json_schema())
            and r["canonical_schema_name"]==response_type.__name__ and r["canonical_schema_hash"]==digest(response_type.model_json_schema()), "Grading wire/canonical schema provenance differs")
        actual = decode_span_grade(wire,catalog,response_type,
            case=case,candidate_catalog=answer_catalog,cited_source_ids=actual_citations)
        require([span.model_dump() for span in actual.supporting_evidence]==r["raw_supporting_evidence"], "Saved raw grader spans differ from the selected literal catalog entries")
        normalizations = _validate_spans(actual,sources)
        require(normalizations==r["supporting_evidence_normalizations"], "Saved source-alias normalization log differs from literal origin-scoped validation")
        require(actual.model_dump()==r["grade"], "Saved grade differs from actual cached evaluator output")
    first,second = rounds[:2]
    must_adjudicate = (first["grade"]["correctness_completeness_0_4"]!=second["grade"]["correctness_completeness_0_4"]
        or any(r["consistency_issues"] or r["grade"]["needs_review"] for r in rounds[:2])
        or first["grade"]["appropriate_abstention"]!=second["grade"]["appropriate_abstention"]
        or first["grade"]["fulfillment"]!=second["grade"]["fulfillment"])
    require(payload["adjudicated"]==must_adjudicate==(len(rounds)==3), "Missing or unexpected adjudication round")
    score = int(median(r["grade"]["correctness_completeness_0_4"] for r in rounds))
    selected = [r for r in rounds if r["grade"]["correctness_completeness_0_4"]==score][-1]
    require(payload["grade"]==AnswerGrade.model_validate(_grade_only(selected["grade"])).model_dump(), "Final grade is not the actual median round")
    providers = {(e.get("provider"),e.get("model")) for r in rounds for e in r["usage"].get("events",[])}
    conflict_resolved = bool(must_adjudicate and rounds[-1]["grade"]["resolved_prior_reference_conflict"]
        and not rounds[-1]["consistency_issues"] and not rounds[-1]["grade"]["needs_review"])
    require(payload["prior_reference_conflict_resolved"]==conflict_resolved, "Prior reference-conflict resolution label differs")
    selected_issues = list(selected["consistency_issues"])
    if conflict_resolved:
        selected_issues = [issue for issue in selected_issues if issue!="Reference conflict or uncertain fulfillment remains unresolved"]
    needs_review = bool(selected_issues or selected["grade"]["needs_review"] or case.get("reference_audit",{}).get("needs_review"))
    if must_adjudicate:
        needs_review |= bool(rounds[-1]["consistency_issues"] or rounds[-1]["grade"]["needs_review"])
    needs_review |= (any(r["grade"]["reference_conflict"] for r in rounds) and not conflict_resolved) or len(providers)>1
    require(payload["needs_review"]==needs_review, "Unresolved grading/reference/provider flag was silently dropped")


def verify(root, config, stage="final"):
    root = Path(root)
    data,out = paths(root)
    lock,original,protected = check_locks(root,config,stage)
    snapshot = load_snapshot(root) if stage=="final" else None
    questions = snapshot["questions"] if snapshot else load_effective_cases(root)
    corpus = read_json(root/"data/corpus.json")
    gold_checks = check_gold(root,config,questions,original,corpus,stage=="final")
    cases = {q["question_id"]:q for q in questions}
    require(len(cases)==len(questions), "Duplicate gold question IDs")
    chunks = {c["chunk_id"]:c for c in corpus["chunks"]}
    units = {u["unit_id"]:u for u in corpus["units"]}
    rows = read_jsonl(out/"results.jsonl")
    lookup = {(r["question_id"],r["method"]):r for r in rows}
    require(len(lookup)==len(rows), "Duplicate exported trial")
    raw_rows,grades = load_records(lock["run_id"])
    raw_lookup = {(r["question_id"],r["method"]):r for r in raw_rows}
    grade_lookup = {(g[1],g[0]):g for g in grades}
    require(len(raw_lookup)==len(raw_rows) and len(grade_lookup)==len(grades), "Duplicate raw trial or evaluation version")
    if stage=="final":
        require(snapshot["run_id"]==lock["run_id"] and snapshot["main_methods"]==MAIN_METHODS and not snapshot["human_reviewed"], "Frozen final snapshot labels/run differ")
        main = {(q["question_id"],m) for q in questions for m in MAIN_METHODS}
        controls = {(c["question_id"],c["method"]) for c in snapshot["control_schedule"]}
        require(len(main)==800 and len(controls)==len(snapshot["control_schedule"])==242 and not main&controls, "Expected 800 main and 242 distinct controls")
        original_results = read_jsonl(root/"outputs/study_v1/results.jsonl")
        specified_controls = {(r["question_id"],r["method"]) for r in original_results if r["method"] not in MAIN_METHODS}
        specified_controls |= {(q["question_id"],m) for q in questions if q["split"]=="dev" for m in M3_CONTROLS}
        specified_controls |= {(q["question_id"],"M3_no_history") for q in questions
                               if q["split"]=="dev" and q["conversation_id"] and q["turn_index"]>1}
        require(controls==specified_controls, "Frozen control schedule differs from original controls plus68 specified M3 development controls")
        expected = main|controls
        require(len(expected)==1042 and set(lookup)==set(raw_lookup)==set(grade_lookup)==expected, "Final study must contain exactly 1042 raw, graded and exported records")
    else:
        expected = {(qid,m) for qid in pilot_ids(questions[:150]) for m in MAIN_METHODS}
        require(len(expected)==36 and expected<=set(lookup)&set(raw_lookup)&set(grade_lookup), "Pilot lacks its 36 paired graded trials")
        main,controls = expected,set()
    originals = {(r["question_id"],r["method"]):r for r in read_jsonl(root/"outputs/study_v1/results.jsonl")}
    require(len(originals)==624, "Original saved study does not contain 624 trials")
    old_run_id = read_json(root/"data/study_v1/run_lock.json")["run_id"]
    with connect() as db:
        old_pg_rows = [r[0] for r in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s",(old_run_id,)).fetchall()]
    old_pg = {(r["question_id"],r["method"]):r for r in old_pg_rows}
    require(len(old_pg_rows)==len(old_pg)==624 and set(old_pg)==set(originals), "Original PostgreSQL answer inventory differs from protected JSON")
    for key,old in originals.items():
        require(old_pg[key]["answer"]==old["answer"], "Protected original answer differs from its original PostgreSQL record")
    selected_rows = [lookup[key] for key in sorted(expected)]
    selected_grades = [grade_lookup[key] for key in sorted(expected)]
    machine_cases = [read_json(root/q["reference_scope_confirmation"]["proof_record_path"])["before_case"]
        if q.get("reference_scope_confirmation") else q for q in questions]
    resolution_records = [read_json(data/"resolution_checkpoints"/(q["question_id"]+".json"))
        for q in machine_cases if q.get("reference_resolution")]
    answerability_records = [read_json(root/q["answerability_overlay"]["proof_record_path"])
        for q in questions if q.get("answerability_overlay")]
    proof_paths = {u["proof_record_path"] for q in questions for u in q.get("PDF_literal_sources",[])}
    proof_paths |= {u["proof_record_path"] for r in resolution_records for u in r.get("candidate_PDF_literal_sources",[])}
    proof_records = [read_json(root/p) for p in sorted(proof_paths)]
    cache = cache_records(selected_rows,selected_grades,proof_records,resolution_records,answerability_records)
    check_pdf_request_provenance(root,config,proof_records,resolution_records,questions,cache)
    check_answerability_requests(root,config,answerability_records,original,units,cache)
    counter = TokenCounter(config.answer_model,root/"data/tokenizers")
    reused, generated, flagged, adjudications = 0,0,0,0
    inherited_cache_limitations = []
    for key in sorted(expected):
        row,raw,case = lookup[key],raw_lookup[key],cases[key[0]]
        label = f"{key[1]}/{key[0]}"
        try:
            require(row["status"]=="ok" and row["run_id"]==row["study_hash"]==lock["run_id"], "Raw run/status differs")
            require(all(row[k]==v for k,v in raw.items()), "Export altered an immutable raw answer record")
            for field in ("question","conversation_id","turn_index","category","split","group_id"):
                require(row[field]==case[field], f"Trial/gold identity differs: {field}")
            if row.get("generation_source")=="reused_v1" and case.get("answerability_overlay"):
                original_case = next(q for q in original["questions"] if q["question_id"]==case["question_id"])
                require(row["grounding"]==original_case["grounding"]==case["answerability_overlay"]["original_grounding"], "Reused original grounding metadata changed")
            else:
                require(row["grounding"]==case["grounding"], "New/effective trial grounding differs")
            require(row["human_reviewed"] is False, "AI result falsely claims human review")
            if row.get("generation_source")=="reused_v1":
                require(row["verification_status"]==originals[key]["verification_status"]
                    and originals[key]["human_reviewed"] is False, "Reused original verification label changed")
            else:
                require(row["verification_status"]=="ai_evaluated", "New generation AI evaluation label differs")
            require(set(row["context_ids"])<=set(chunks) and len(row["context_ids"])==len(set(row["context_ids"])), "Unknown or duplicate evidence chunk")
            require(row["context"]==context_text([Chunk(**chunks[cid]) for cid in row["context_ids"]]), "Context is not the actual supplied corpus chunks")
            require(counter.count(row["context"])==row["context_tokens"]<=4096, "Context token budget differs/exceeds4096")
            require(row["current_user_turn_id"]==f"t{row['turn_index']}:user", "Current-turn reference differs")
            check_answer_prompt(row,counter,cache)
            limitation = check_answer_output(row,cache,allow_immutable_reuse=row.get("generation_source")=="reused_v1")
            if limitation:
                inherited_cache_limitations.append(limitation)
            check_history(row,lookup)
            check_m3_trace(row,chunks)
            check_m3_cached_judgments(row,chunks,cache)
            check_grade(row,raw,case,grade_lookup[key],units,cache,root=root)
            if not set(row["answer"]["citations"])<=set(row["context_ids"]):
                require(row["citation_validation_errors"], "Unseen answer citation was not flagged")
            if case["grounding"] in {"history","unanswerable"}:
                require(all(value is None for value in row["metrics"].values()), "Retrieval metrics counted a history/unanswerable target")
            if row["generation_source"]=="reused_v1":
                old = originals[key]
                require(row["answer"]==old["answer"] and row["source_answer_hash"]==digest(old["answer"]), "Reused original answer changed")
                for field in ("context","context_ids","history_before","history_visible","memory","usage"):
                    require(row[field]==old[field], f"Reused original generation changed: {field}")
                require(row["generation_paid_usd_this_study"]==0 and row["source_generation_paid_usd"]==old["usage"]["paid_cost_usd"], "Original answer reuse was charged again or source cost changed")
                require(row["old_ai_grade"]==old["ai_grade"] and row["original_judge_usage"]==old["judge_usage"], "Original grading provenance changed")
                reused += 1
            else:
                require(row["generation_source"]=="new_v2" and row["generation_paid_usd_this_study"]==row["usage"]["paid_cost_usd"], "New generation accounting differs")
                generated += 1
            flagged += bool(row["grade_needs_review"])
            adjudications += len(row["grade_rounds"])==3
        except (ValueError,KeyError) as exc:
            raise ValueError(f"{label}: {exc}") from exc
    if stage=="final":
        require(reused==624 and generated==418, "Expected624 immutable reused answers and418 new v2 answers")
    result = {"stage":stage,"status":"passed","checked_at":datetime.now(timezone.utc).isoformat(),
        "run_id":lock["run_id"],"study_hash":snapshot["study_hash"] if snapshot else None,
        "development_revision_origin":lock.get("development_origin"),"development_lock_hash":lock.get("lock_hash"),
        "gold_questions":len(questions),"verified_trials":len(expected),"main_trials":len(main),"control_trials":len(controls),
        "reused_original_answers":reused,"new_v2_answers":generated,"graded_two_rounds":len(expected)-adjudications,
        "graded_three_rounds":adjudications,"grade_needs_review":flagged,"human_reviewed":False,
        "protected_original_files":len(protected),"cached_api_records_checked":len(cache),**gold_checks,
        "original_pdf_proofs_checked":len(proof_records),"source_only_resolutions_checked":len(resolution_records),
        "direct_ai_image_proofs":sum(r["version"]=="independent-source-image-check-v1" for r in proof_records),
        "cached_vl_image_proofs":sum(r["version"]!="independent-source-image-check-v1" for r in proof_records),
        "verified_answerability_overlays":len(answerability_records),
        "verified_reference_scope_confirmations":sum(bool(q.get("reference_scope_confirmation")) for q in questions),
        "inherited_answer_cache_limitations":inherited_cache_limitations,
        "inherited_main_answer_cache_mismatches":sum(r["method"] in MAIN_METHODS for r in inherited_cache_limitations),
        "inherited_control_answer_cache_mismatches":sum(r["method"] not in MAIN_METHODS for r in inherited_cache_limitations),
        "checks":["original protected files and v2 source/config/test locks","literal gold and prior user spans",
            "original PDF/image/proof hashes and unchanged raw VL responses; source-only resolution cached input/output integrity",
            "new50 unused exclusive page/dependency groups across all10 books","complete paired schedule and raw/grade/export agreement",
            "actual cached answer prompts contain no gold; original JSON order preserves history token count",
            "own actual method history and fixed control history replay","M2/M3 shared control candidates and M3 ranking/span provenance",
            "4096context/2048history token budgets","blinded grader API inputs and output integrity;2/3round median and review labels",
            "original answer reuse unchanged and zero new generation charge"]}
    write_json(out/(stage+"_verification.json"),result)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["pilot","final"],default="final")
    args=parser.parse_args()
    root,config=setup(Path(__file__).resolve().parents[1])
    try:
        print(json.dumps(verify(root,config,args.stage),ensure_ascii=False),flush=True)
    except Exception as exc:
        write_json(paths(root)[1]/(args.stage+"_verification.json"),{"stage":args.stage,"status":"failed",
            "checked_at":datetime.now(timezone.utc).isoformat(),"error_type":type(exc).__name__,"error":str(exc)})
        raise
