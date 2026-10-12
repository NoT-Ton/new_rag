"""Independent offline receipts for the frozen, literal-C0 JSON decoder extension."""
from pathlib import Path
import re
from types import SimpleNamespace

from raglab.conversation import validate_chat_answer
from raglab.core import digest, read_json
from scripts.chat_answer_format_decode import VERSION, decode_chat_answer
from scripts.study_v2_final_projection import file_sha, require


def extension_binding(root, lock):
    root = Path(root)
    folder = root / "data/study_v2/serialization_extensions" / VERSION
    path = folder / "manifest.json"
    if not path.exists():
        return None
    manifest = read_json(path)
    source = root / manifest["source_path"]
    snapshot = folder / "source_snapshot" / manifest["source_path"]
    require(manifest["version"] == VERSION and manifest["parent_run_id"] == lock["run_id"] and
            manifest["parent_lock_hash"] == digest(lock) and manifest["first_acceptable_attempt_policy"] is True,
            "Serialization extension differs from frozen parent/attempt policy")
    require(digest(source.read_text(encoding="utf-8")) == digest(snapshot.read_text(encoding="utf-8")) == manifest["decoder_source_hash"],
            "Serialization decoder/source snapshot changed")
    paths = [path, source, snapshot]
    inspection = root / "outputs/study_v2/serialization_extensions" / VERSION / "blocked_response_inspection.json"
    if inspection.exists():
        saved = read_json(inspection)
        require(saved["extension_manifest_hash"] == digest(manifest) and saved["parent_run_id"] == lock["run_id"],
                "Blocked decoder inspection belongs to another extension/run")
        paths.append(inspection)
    return {"version": VERSION, "manifest_hash": digest(manifest), "manifest": manifest,
        "source_inputs": {p.relative_to(root).as_posix(): file_sha(p) for p in paths},
        "scope": "Only JSON syntax tolerance; literal C0 characters/string values unchanged, existing citation validators unchanged",
        "semantic_repair": False, "model_request_changed": False, "selection_by_score": False}


def check_answer_output(row, cache, proof, binding, *, inherited=False):
    requests = proof._requests(row, cache, "ChatAnswer")
    require(bool(requests), "No ChatAnswer request to verify")
    payload, response, event = requests[-1]
    receipt = event.get("format_only_decoding")
    if receipt is None:
        return proof.check_answer_output(row, cache, allow_immutable_reuse=inherited), None
    require(not inherited and binding is not None, "C0 receipt on inherited answer or without frozen extension")
    choice = response["choices"][0]
    require(choice.get("finish_reason") != "length", "Truncated response cannot be accepted by format decoder")
    content = choice["message"]["content"]
    actual, expected = decode_chat_answer(content)
    require(expected is not None, "Format extension claimed for a strict-valid answer")
    expected.update(cache_key=event["cache_key"], extension_manifest_hash=binding["manifest_hash"], request_payload_hash=digest(payload))
    require(receipt == expected, "C0 decoding receipt differs from exact cached content/request/schema proof")
    prior_rejected = []
    for _, prior_response, prior_event in requests[:-1]:
        prior_choice = prior_response["choices"][0]
        if prior_choice.get("finish_reason") != "length":
            try:
                decode_chat_answer(prior_choice["message"]["content"])
            except ValueError:
                pass
            else:
                raise ValueError("C0 extension selected a later answer despite an earlier acceptable ChatAnswer")
        prior_rejected.append(prior_event["cache_key"])
    original_citations = {"citations": list(actual.citations), "history_citations": list(actual.history_citations)}
    allowed = set(row["context_ids"]) | {m["turn_id"] for m in row["history_visible"]} | {m["source_turn_id"] for m in row["memory"]}
    if row.get("current_user_turn_id"):
        allowed.add(row["current_user_turn_id"])
    errors = []
    if not (set(actual.citations) | set(actual.history_citations)) <= allowed:
        errors.append("Citation metadata names an unseen source or turn")
    actual.citations = sorted(set(re.findall(r"\[([^\[\]\s]+\.c\d+)\]", actual.answer)))
    actual.history_citations = sorted(set(re.findall(r"\[(t\d+:(?:user|assistant))\]", actual.answer)))
    expected_repair = original_citations if original_citations != {"citations": actual.citations, "history_citations": actual.history_citations} else None
    evidence = SimpleNamespace(chunks=[SimpleNamespace(chunk_id=cid) for cid in row["context_ids"]])
    try:
        validate_chat_answer(actual, evidence, row["history_visible"], row["memory"], row.get("current_user_turn_id"))
    except ValueError as exc:
        errors.append(str(exc))
    require(actual.model_dump() == row["answer"] and row.get("citation_metadata_repair") == expected_repair and
            row.get("citation_validation_errors", []) == errors, "Decoded answer/string values or original citation diagnostics were changed")
    return None, {"run_id": row["run_id"], "question_id": row["question_id"], "method": row["method"], **receipt,
        "earliest_acceptable_attempt_independently_verified": True, "prior_rejected_chatanswer_cache_keys": prior_rejected}
