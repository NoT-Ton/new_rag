"""Explicit local replay of 51 saved typed judge receipts with lost raw caches.

Never writes cache, answers or grades. A verification view is NOT a recovered
API response: original raw strings are unavailable for these exact receipts.
"""
from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path

import jsonschema

from raglab.core import digest, read_json
from raglab.database import connect

AUDIT_PATH = "outputs/study_v2/independent_grade_cache_discrepancy_audit.json"
AUDIT_HASH = "f9749e7c5e3bce3469c53c48770ce4eff3e71715eb0f3be664159c138eacb9e8"
VERSION = "fixed-historical-typed-grade-cache-view-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _matching(event, calls):
    return [c["id"] for c in calls if c["status"] == "ok"
            and all(c.get(k) == event.get(k) for k in ("model", "provider", "input_tokens", "output_tokens"))
            and c["cost"] == event["cost_usd"] and c["latency"] == event["latency_seconds"]]


def _overlap(calls):
    pairs = []
    ok = [c for c in calls if c["status"] == "ok"]
    for i, first in enumerate(ok):
        for second in ok[i+1:]:
            a, b = datetime.fromisoformat(first["created_at"]), datetime.fromisoformat(second["created_at"])
            if max(a, b) < min(a + timedelta(seconds=first["latency"]), b + timedelta(seconds=second["latency"])):
                pairs.append([first["id"], second["id"]])
    return pairs


def _diff(saved, cached, prefix=""):
    if isinstance(saved, dict) and isinstance(cached, dict):
        return [difference for key in sorted(set(saved) | set(cached))
                for difference in _diff(saved.get(key), cached.get(key), prefix + ("." if prefix else "") + key)]
    if saved == cached:
        return []
    return [{"path": prefix, "saved": saved, "cached": cached}]


def historical_grade_cache_view(row, raw, case, pg_grade_record, units, cache, root, audit, ledger_by_key):
    """Return per-row cache view and caveated receipts; frozen check_grade follows."""
    root = Path(root)
    require(digest(audit) == AUDIT_HASH and audit == read_json(root / AUDIT_PATH), "Historical receipt audit differs from fixed approved51 scope")
    entries = audit["discrepancies"] + audit["malformed_cache_rounds"]
    require(len(entries) == 51 and audit["summary"]["affected_trial_count"] == 33, "Unexpected historical receipt scope")
    relevant = [e for e in entries if (e["run_id"], e["method"], e["question_id"]) == (row["run_id"], row["method"], row["question_id"])]
    if not relevant:
        return cache, []
    method, qid, evaluator, answer_hash, gold_hash, payload = pg_grade_record
    require((method, qid) == (row["method"], row["question_id"]), "Historical PG grade key differs")
    require(answer_hash == digest({k: raw[k] for k in ("answer", "context", "history_visible", "memory", "question")})
            and gold_hash == digest(case), "Historical grade answer/reference inputs changed")
    with connect() as db:
        actual_pg = db.execute("SELECT payload FROM raglab.study_grades WHERE run_id=%s AND method=%s AND question_id=%s AND evaluator_version=%s",
                               (row["run_id"], method, qid, evaluator)).fetchone()
    require(actual_pg is not None and actual_pg[0] == payload and payload["rounds"] == row["grade_rounds"], "Historical PG payload differs from actual source/export")
    view, receipts = dict(cache), []
    for entry in relevant:
        require(digest(read_json(root / entry["grade_source_path"])) == entry["grade_source_hash"]
                and read_json(root / entry["grade_source_path"]) == payload, "Historical grade source file differs from saved PG receipt")
        rounds = [r for r in payload["rounds"] if r["round"] == entry["round"]]
        require(len(rounds) == 1, "Historical round identity is ambiguous")
        saved_round = rounds[0]
        saved, event = saved_round["raw_wire_grade"], saved_round["usage"]["events"][-1]
        key = entry["cache_key"]
        require(event == entry["saved_event"] and event["cache_key"] == key
                and digest(saved) == entry["saved_raw_wire_hash"]
                and digest(saved_round["grade"]) == entry["saved_canonical_grade_hash"], "Historical typed wire/canonical/event hash differs")
        response = cache[key]
        request = response["_request"]["payload"]
        require(response["_meta"] == entry["cached_response_meta"] and digest(request) == entry["cached_request_hash"], "Current cache metadata or fixed request changed after audit")
        calls = [dict(c) for c in ledger_by_key[key]]
        for call in calls:
            if hasattr(call["created_at"], "isoformat"):
                call["created_at"] = call["created_at"].isoformat()
        calls.sort(key=lambda c: c["id"])
        expected = entry["ledger_calls"]
        require(len(calls) == len(expected) and all(all(c.get(k) == e[k] for k in e) for c, e in zip(calls, expected)), "Historical same-key ledger differs from approved receipt")
        saved_ids, current_ids, overlaps = _matching(event, calls), _matching(response["_meta"], calls), _overlap(calls)
        require(len(saved_ids) == len(current_ids) == 1 and saved_ids == entry["saved_event_matching_ledger_call_ids"]
                and current_ids == entry["current_cached_event_matching_ledger_call_ids"] and overlaps == entry["overlapping_successful_network_calls"]
                and overlaps, "Historical original/current API receipt or concurrency proof differs")
        jsonschema.Draft202012Validator(request["response_format"]["json_schema"]["schema"]).validate(saved)
        wire_text = response["choices"][0]["message"]["content"]
        try:
            current = json.loads(wire_text, strict=False)
        except json.JSONDecodeError:
            require("cached_wire_string_hash" in entry and digest(wire_text) == entry["cached_wire_string_hash"]
                    and response["choices"][0].get("finish_reason") == entry["cached_finish_reason"] == "length", "Unparseable cache lacks exact truncated-output proof")
            current, current_hash, differences = None, None, [{"path": "$", "saved": saved, "cached": "unparseable overwritten truncated response"}]
        else:
            current_hash = digest(current)
            require(current_hash == entry.get("cached_raw_wire_hash") and current != saved, "Current wire no longer matches the audited collision")
            differences = _diff(saved, current)
        copied = deepcopy(response)
        copied["choices"][0]["message"]["content"] = json.dumps(saved, ensure_ascii=False, separators=(",", ":"))
        view[key] = copied
        receipts.append({
            "version": VERSION, "run_id": row["run_id"], "method": method, "question_id": qid,
            "round": entry["round"], "cache_key": key, "saved_raw_wire_hash": digest(saved),
            "cached_raw_wire_hash": current_hash, "actual_current_cached_string_hash": digest(wire_text),
            "saved_grade_score": saved_round["grade"]["correctness_completeness_0_4"],
            "cached_wire_score": current.get("correctness_completeness_0_4") if current else None,
            "differences": differences, "changed_wire_fields": entry.get("changed_wire_fields", []),
            "saved_event": event, "cached_response_meta": response["_meta"],
            "saved_event_matching_ledger_call_ids": saved_ids, "current_cached_event_matching_ledger_call_ids": current_ids,
            "overlapping_successful_network_calls": overlaps, "fixed_request_hash": digest(request),
            "saved_canonical_grade_hash": entry["saved_canonical_grade_hash"], "grade_source_hash": entry["grade_source_hash"],
            "audit_hash": AUDIT_HASH, "verification_helper_source_hash": digest(Path(__file__).read_text(encoding="utf-8")),
            "original_raw_API_string_unavailable": True, "in_memory_typed_replay_only": True,
            "actual_cache_content_equals_saved_wire_claimed": False, "no_API_calls": True,
            "answers_grades_and_cache_unchanged": True,
        })
    return view, receipts
