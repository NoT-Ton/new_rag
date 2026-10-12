"""Offline C0 receipt verification using an actual saved answer plus tamper guards."""
from copy import deepcopy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import digest, read_json, write_json
from scripts import verify_study_v2_results as proof
from scripts.study_v2_serialization_proof import check_answer_output, extension_binding


def main():
    root, _ = setup(Path(__file__).resolve().parents[1])
    row = read_json(root / "outputs/study_v2/raw_trials/M3/s056-t1.json")
    binding = extension_binding(root, read_json(root / "data/study_v2/run_lock.json"))
    cache = proof.cache_records([row], [])
    limitation, receipt = check_answer_output(row, cache, proof, binding)
    assert limitation is None and receipt and receipt["content_characters_replaced"] is False
    results = ["actual_cached_C0_answer_and_frozen_citation_diagnostics_match"]
    for case in ("wrong_receipt", "changed_answer", "missing_receipt", "truncated_wire", "wrong_extension"):
        r, c, b = deepcopy(row), deepcopy(cache), deepcopy(binding)
        requests = proof._requests(r, c, "ChatAnswer")
        event = requests[-1][2]
        if case == "wrong_receipt":
            event["format_only_decoding"]["raw_content_hash"] = "changed"
        elif case == "changed_answer":
            r["answer"]["answer"] = r["answer"]["answer"].replace("\f", "")
        elif case == "missing_receipt":
            event.pop("format_only_decoding")
        elif case == "truncated_wire":
            c[event["cache_key"]]["choices"][0]["finish_reason"] = "length"
        else:
            b["manifest_hash"] = "another extension"
        try:
            check_answer_output(r, c, proof, b)
        except ValueError:
            results.append(case + "_rejected")
        else:
            raise AssertionError(case + " accepted")
    result = {"status":"passed", "checks": results, "actual_selected_receipt":receipt,
        "original_answer_hash":digest(row["answer"]), "raw_answer_characters_unchanged":True,
        "external_api_calls":0, "cache_or_ledger_writes":0, "scores_or_answers_changed":False}
    write_json(root / "outputs/study_v2/serialization_extensions" / binding["version"] / "final_verifier_preflight.json", result)
    print({"status":"passed", "checks":len(results), "literal_C0_controls":len(receipt["literal_inside_string_controls"]), "API_calls":0})

if __name__ == "__main__":
    main()
