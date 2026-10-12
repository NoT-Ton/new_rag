"""Read-only selected M3 raw-wire/cache receipt comparison. No model calls."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import digest, read_json, read_jsonl, write_json
from raglab.database import connect, open_store
from raglab.study_v2.m3 import rank_batch_schema, decode_rank_batch
from raglab.study_v2.base import decode_structured
from scripts import verify_study_v2_results as proof
from scripts.study_v2_grade_cache_proof import _matching, _overlap, _diff


def audit(root):
    root = Path(root)
    selected = read_jsonl(root / "outputs/study_v2/final_projection/results.jsonl")
    rows = [r for r in selected if r["method"].startswith("M3") and "seed_candidates" in r["trace"]]
    ledger_before = digest(open_store(root).ledger())
    keys = {e["cache_key"] for r in rows for e in r["usage"]["events"]}
    with connect() as db:
        cache = dict(db.execute("SELECT key,response FROM raglab.cache WHERE key=ANY(%s)", (list(keys),)).fetchall())
        raw_pg = {(p["run_id"],p["method"],p["question_id"]):p for run in {r["run_id"] for r in rows}
                  for (p,) in db.execute("SELECT payload FROM raglab.study_trials WHERE run_id=%s",(run,)).fetchall()}
        columns = ("id","cache_key","model","provider","cost","status","input_tokens","output_tokens","latency","created_at","phase")
        calls = [dict(zip(columns,r)) for r in db.execute("SELECT " + ",".join(columns) + " FROM raglab.calls WHERE cache_key=ANY(%s) ORDER BY id", (list(keys),)).fetchall()]
    ledger = defaultdict(list)
    for call in calls:
        call["created_at"] = call["created_at"].isoformat()
        ledger[call["cache_key"]].append(call)
    entries, errors, batches, skipped = [], [], 0, 0
    for row in rows:
        raw = raw_pg[(row["run_id"],row["method"],row["question_id"])]
        assert all(row.get(k)==v for k,v in raw.items())
        provenance = row["projection_provenance"]
        assert read_json(root / provenance["source_raw_path"]) == raw
        if row["trace"].get("replayed_main_ranking"):
            skipped += len(row["trace"]["rerank_batches"])
            continue
        latest = {}
        for request,response,event in proof._requests(row,cache,"M3RankBatch_"):
            supplied = proof.original_json(request["messages"][1]["content"],'{"query":')
            latest[tuple(c["seed_chunk_id"] for c in supplied["candidates"])] = (request,response,event,supplied)
        saved = {tuple(b["candidate_ids"]):b for b in row["trace"]["rerank_batches"]}
        assert set(saved)==set(latest)
        for ids,(request,response,event,supplied) in latest.items():
            batches += 1
            schema = rank_batch_schema(supplied["candidates"])
            try:
                parsed = decode_structured(schema,response["choices"][0]["message"]["content"])
                current = parsed.model_dump()
            except Exception as exc:
                current = None
                parse_error = str(exc)
            if current == saved[ids]["raw_wire"]:
                continue
            assert saved[ids]["input_hash"] == digest(supplied)
            assert saved[ids]["schema_name"] == schema.__name__ and saved[ids]["schema_hash"] == digest(schema.model_json_schema())
            typed_saved = schema.model_validate(saved[ids]["raw_wire"])
            canonical = decode_rank_batch(typed_saved,supplied["candidates"])
            assert all(row["trace"]["judgments"][cid]==j for cid,j in canonical.items())
            key = event["cache_key"]
            saved_ids,current_ids = _matching(event,ledger[key]),_matching(response["_meta"],ledger[key])
            overlap = _overlap(ledger[key])
            entry = {
                "run_id":row["run_id"],"method":row["method"],"question_id":row["question_id"],
                "role":provenance["role"],"candidate_ids":list(ids),"cache_key":key,
                "source_raw_path":provenance["source_raw_path"],"source_raw_hash":digest(raw),
                "saved_batch_hash":digest(saved[ids]),"saved_raw_wire_hash":digest(saved[ids]["raw_wire"]),
                "saved_judgments_hash":digest(canonical),"cached_raw_wire_hash":digest(current) if current is not None else None,
                "cached_wire_string_hash":digest(response["choices"][0]["message"]["content"]),
                "cached_request_hash":digest(request),"saved_event":event,"cached_response_meta":response["_meta"],
                "saved_event_matching_ledger_call_ids":saved_ids,"current_cached_event_matching_ledger_call_ids":current_ids,
                "overlapping_successful_network_calls":overlap,"ledger_calls":ledger[key],
                "differences":_diff(saved[ids]["raw_wire"],current),
                "relevance_differences":[] if current is None else [slot for slot in saved[ids]["raw_wire"] if saved[ids]["raw_wire"][slot]["relevance"] != current[slot]["relevance"]],
                "original_raw_API_string_unavailable":True,
            }
            if current is None:
                entry["cached_parse_error"] = parse_error
            entries.append(entry)
            if len(saved_ids)!=1 or len(current_ids)!=1 or not overlap:
                errors.append({"question_id":row["question_id"],"method":row["method"],"cache_key":key,"reason":"nonunique receipts or no overlapping successful calls"})
    affected = {(e["run_id"],e["method"],e["question_id"]) for e in entries}
    summary = {
        "selected_trial_count":len(selected),"selected_m3_trial_count":len(rows),
        "direct_batch_count":batches,"replayed_batch_count":skipped,
        "affected_batch_count":len(entries),"affected_trial_count":len(affected),
        "affected_cache_key_count":len({e["cache_key"] for e in entries}),
        "affected_main_trial_count":len({key for key in affected if key[1]=="M3"}),
        "affected_control_trial_count":len({key for key in affected if key[1]!="M3"}),
        "affected_methods":dict(Counter(key[1] for key in affected)),
        "batch_relevance_changed_count":sum(bool(e["relevance_differences"]) for e in entries),
        "malformed_current_cache_count":sum(e["cached_raw_wire_hash"] is None for e in entries),
        "unproven_receipt_count":len(errors),"no_API_calls":True,"ledger_unchanged":digest(open_store(root).ledger())==ledger_before,
    }
    out = {"version":"selected-m3-cache-overwrite-audit-v1","created_at":datetime.now(timezone.utc).isoformat(),
           "selected_results_hash":digest(selected),"summary":summary,"discrepancies":entries,"unproven":errors,
           "limitations":["Only selected1042 are scanned; excluded fresh-old97 are excluded.",
               "Stored typed M3 wire, relevance, literal spans and ranking remain unchanged. Lost original API strings cannot be reconstructed.",
               "Replayed controls share their main's saved trace and make no rerank API call; their main traces are checked separately."]}
    write_json(root / "outputs/study_v2/independent_m3_cache_discrepancy_audit.json",out)
    print(summary)
    print("audit_digest",digest(out))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    setup(root)
    audit(root)
