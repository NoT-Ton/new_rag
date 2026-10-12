"""Local typed replay for fifteen hash-bound historical M3 batch receipts.

This never restores an original API string or writes the actual cache. Saved
judgments/ranking are retained, including when current overwritten scores differ.
"""
from copy import deepcopy
import json
from pathlib import Path

from raglab.core import digest, read_json
from raglab.database import connect
from raglab.study_v2.base import decode_structured
from raglab.study_v2.m3 import decode_rank_batch, rank_batch_schema, rank_span_catalog
from scripts.study_v2_grade_cache_proof import _matching, _overlap, _diff, require
from scripts import verify_study_v2_results as frozen

AUDIT_PATH = "outputs/study_v2/independent_m3_cache_discrepancy_audit.json"
AUDIT_HASH = "d547d8c5a779038dffbae48cd2c3d4222ef28227d69cd97440b02ea66808d704"
VERSION = "fixed-historical-typed-m3-cache-view-v1"


def historical_m3_cache_view(row, chunks, cache, root, audit, ledger_by_key):
    """Return isolated verification view/receipts; frozen M3 checks must follow."""
    root = Path(root)
    require(digest(audit) == AUDIT_HASH and audit == read_json(root / AUDIT_PATH),
            "Historical M3 audit differs from fixed15 batch scope")
    summary = audit["summary"]
    require(summary["affected_batch_count"] == 15 and summary["affected_trial_count"] == 2
            and summary["affected_main_trial_count"] == 0 and summary["affected_control_trial_count"] == 2
            and summary["affected_cache_key_count"] == 9 and summary["unproven_receipt_count"] == 0,
            "Historical M3 audit has another scope")
    relevant = [e for e in audit["discrepancies"] if (e["run_id"],e["method"],e["question_id"]) ==
                (row["run_id"],row["method"],row["question_id"])]
    if not relevant:
        return cache, []
    require(row["method"] == "M3_no_history" and not row["trace"].get("replayed_main_ranking"),
            "M3 historical view is limited to directly ranked history-off controls")
    with connect() as db:
        record = db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s AND method=%s AND question_id=%s",
                            (row["run_id"],row["method"],row["question_id"])).fetchone()
    require(record is not None and all(row.get(k)==v for k,v in record[0].items()),
            "Historical M3 export differs from immutable actual PG raw trial")
    raw = record[0]
    frozen.check_m3_trace(row,chunks)
    latest = {}
    for request,response,event in frozen._requests(row,cache,"M3RankBatch_"):
        supplied = frozen.original_json(request["messages"][1]["content"],'{"query":')
        latest[tuple(c["seed_chunk_id"] for c in supplied["candidates"])] = (request,response,event,supplied)
    saved = {tuple(b["candidate_ids"]):b for b in row["trace"]["rerank_batches"]}
    require(set(saved)==set(latest), "Historical M3 actual request batch set differs")
    view, receipts = dict(cache), []
    for entry in relevant:
        ids, key = tuple(entry["candidate_ids"]), entry["cache_key"]
        require(entry["source_raw_path"] == row["projection_provenance"]["source_raw_path"]
                and read_json(root / entry["source_raw_path"]) == raw and digest(raw) == entry["source_raw_hash"],
                "Historical M3 source file/PG hash changed")
        request,response,event,supplied = latest[ids]
        batch = saved[ids]
        require(event == entry["saved_event"] and event["cache_key"] == key
                and response is cache[key] and response["_meta"] == entry["cached_response_meta"]
                and digest(request) == entry["cached_request_hash"],
                "Historical M3 saved event/current request metadata changed")
        require(digest(batch) == entry["saved_batch_hash"] and digest(batch["raw_wire"]) == entry["saved_raw_wire_hash"]
                and batch["input_hash"] == digest(supplied) and supplied["query"] == row["trace"]["query"]
                and batch["span_catalog_hash"] == digest(rank_span_catalog(supplied["candidates"])),
                "Historical M3 wire/input/literal-span hashes changed")
        schema = rank_batch_schema(supplied["candidates"])
        require(batch["schema_name"] == schema.__name__ and batch["schema_hash"] == digest(schema.model_json_schema())
                and request["response_format"]["json_schema"]["name"] == schema.__name__
                and request["response_format"]["json_schema"]["schema"] == frozen.transport_schema(schema),
                "Historical M3 actual wire schema changed")
        typed = schema.model_validate(batch["raw_wire"])
        require(typed.model_dump() == batch["raw_wire"], "Historical M3 typed receipt adds or changes fields")
        judgments = decode_rank_batch(typed,supplied["candidates"])
        require(digest(judgments) == entry["saved_judgments_hash"] and
                all(row["trace"]["judgments"][cid] == j for cid,j in judgments.items()),
                "Historical M3 typed receipt differs from saved literal judgments")
        wire_string = response["choices"][0]["message"]["content"]
        current = decode_structured(schema,wire_string).model_dump()
        differences = _diff(batch["raw_wire"],current)
        require(digest(wire_string) == entry["cached_wire_string_hash"] and
                digest(current) == entry["cached_raw_wire_hash"] and differences == entry["differences"] and differences,
                "Current M3 cache differs from exact audited overwrite")
        calls = [dict(c) for c in ledger_by_key[key]]
        for call in calls:
            if hasattr(call["created_at"],"isoformat"):
                call["created_at"] = call["created_at"].isoformat()
        calls.sort(key=lambda c:c["id"])
        require(len(calls) == len(entry["ledger_calls"]) and
                all(all(c.get(k)==e[k] for k in e) for c,e in zip(calls,entry["ledger_calls"])),
                "Historical M3 ledger changed after audit")
        saved_ids,current_ids,overlaps = _matching(event,calls),_matching(response["_meta"],calls),_overlap(calls)
        require(len(saved_ids)==len(current_ids)==1 and saved_ids == entry["saved_event_matching_ledger_call_ids"]
                and current_ids == entry["current_cached_event_matching_ledger_call_ids"]
                and overlaps == entry["overlapping_successful_network_calls"] and
                ([saved_ids[0],current_ids[0]] in overlaps or [current_ids[0],saved_ids[0]] in overlaps),
                "Historical M3 original/current receipts lack exact concurrent-call proof")
        copied = deepcopy(response)
        copied["choices"][0]["message"]["content"] = json.dumps(batch["raw_wire"],ensure_ascii=False,separators=(",",":"))
        view[key] = copied
        receipts.append({
            "version":VERSION,"run_id":row["run_id"],"method":row["method"],"question_id":row["question_id"],
            "batch_index":row["trace"]["rerank_batches"].index(batch),"candidate_ids":list(ids),"cache_key":key,
            "saved_raw_wire_hash":entry["saved_raw_wire_hash"],"cached_raw_wire_hash":entry["cached_raw_wire_hash"],
            "differences":differences,"relevance_differences":entry["relevance_differences"],
            "saved_event":event,"cached_response_meta":response["_meta"],
            "saved_event_matching_ledger_call_ids":saved_ids,"current_cached_event_matching_ledger_call_ids":current_ids,
            "overlapping_successful_network_calls":overlaps,"fixed_request_hash":digest(request),
            "saved_batch_hash":entry["saved_batch_hash"],"source_raw_hash":digest(raw),"audit_hash":AUDIT_HASH,
            "original_raw_API_string_unavailable":True,"in_memory_typed_replay_only":True,
            "actual_cache_content_equals_saved_wire_claimed":False,"actual_cache_written":False,
            "answers_judgments_ranking_scores_changed":False,"API_calls":0,
        })
    return view,receipts
