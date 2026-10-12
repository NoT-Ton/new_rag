from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from raglab.core import Config, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.study_v2.answerability import (confirm_reference_scope, repair_answerability,
    verify_answerability_overlay, verify_reference_scope_confirmation)
from raglab.study_v2.grading import grade_schema
from raglab.study_v2.resolutions import resolve_audit_cases
from tests.test_study_v2_audit_grading import FakeClient, case, units


class AnswerabilityTests(unittest.TestCase):
    def fixture(self, root, *, mislabeled=False):
        qs = [{**case(), "question_id": f"q{i}", "group_id": f"q{i}",
            "reference_audit": {"needs_review": i == 0, "reason": "original machine flag"},
            "reference_resolution": {"needs_review": i == 0, "reason": "original machine flag"}} for i in range(150)]
        if mislabeled:
            qs[0].update(question="How many groups does this design require?", category="unanswerable",
                grounding="unanswerable", facets=[], reference_answer="2 groups")
        corpus_units = list(units().values())
        corpus_units[0]["text"] += ". The design requires 2 groups: experimental and control."
        corpus = {"corpus_hash": "corpus", "units": corpus_units}
        write_json(root / "data/corpus.json", corpus)
        original = {"corpus_hash": "corpus", "questions": deepcopy(qs)}
        original["study_hash"] = digest(original)
        write_json(root / "data/study_v1/snapshot.json", original)
        write_json(root / "data/study_v1/source_partition.json", {"book.p0001.u": "dev"})
        write_jsonl(root / "data/study_v2/audited_original.jsonl", qs)
        write_jsonl(root / "data/study_v2/audit_records.jsonl", [{"question_id": q["question_id"],
            "audited_case": q, "needs_review": q["reference_audit"]["needs_review"], "verdict": {
                "status": "needs_review" if q["reference_audit"]["needs_review"] else "approved",
                "reason": "original machine flag", "corrected_reference_answer": "", "evidence_overlays": [],
                "supporting_evidence": [], "source_conflict": False, "inspect_page_ids": []}} for q in qs])
        write_jsonl(root / "data/study_v2/resolved_original.jsonl", qs)
        write_json(root / "data/study_v2/resolution_manifest.json", {"questions": 150})
        return qs

    def test_independent_answerability_repair_preserves_identity_and_original(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = self.fixture(root, mislabeled=True)
            original_bytes = (root / "data/study_v1/snapshot.json").read_bytes()
            before_schema, before_required = grade_schema(qs[0], {"answer": {}})
            self.assertTrue(before_required["insufficient_response_correct_required"])
            evidence = {"unit_id": "book.p0001.u", "quotes": ["The design requires 2 groups: experimental and control."]}
            response = {"approved": True, "reason": "Exact book text answers this originally mislabeled request",
                "facets": [{"description": "two required groups", "evidence": [evidence]}],
                "supporting_evidence": [evidence], "effective_reference_answer": "2 groups",
                "effective_expected_behavior": "Answer the supported count of two groups"}
            with patch("raglab.study_v2.base.client_for", side_effect=lambda *a: FakeClient(response, [])):
                record = repair_answerability(root, Config(), "q0", ["book.p0001.u"])
            current = read_jsonl(root / "data/study_v2/resolved_original.jsonl")[0]
            self.assertTrue(record["verdict"]["approved"])
            self.assertEqual(current["grounding"], "corpus")
            self.assertEqual(current["category"], "unanswerable")
            self.assertEqual(current["question"], qs[0]["question"])
            self.assertEqual(current["group_id"], qs[0]["group_id"])
            self.assertEqual((root / "data/study_v1/snapshot.json").read_bytes(), original_bytes)
            self.assertTrue(verify_answerability_overlay(root, current))
            _, after_required = grade_schema(current, {"answer": {}})
            self.assertFalse(after_required["insufficient_response_correct_required"])
            tampered = deepcopy(current)
            tampered["reference_answer"] = "3 groups"
            with self.assertRaisesRegex(ValueError, "disagrees"):
                verify_answerability_overlay(root, tampered)
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Do not repay saved proof")):
                self.assertEqual(repair_answerability(root, Config(), "q0", ["book.p0001.u"]), record)
                # Both automatic 'all flags' and explicit-ID replays retain the
                # later answerability proof instead of reusing initial gold.
                self.assertEqual(resolve_audit_cases(root, Config(), workers=1)[0], current)
                self.assertEqual(resolve_audit_cases(root, Config(), ["q0"], workers=1)[0], current)
            manifest = read_json(root / "data/study_v2/resolution_manifest.json")
            self.assertEqual(manifest["answerability_repairs"]["q0"], current["answerability_overlay"]["proof_record_hash"])
            self.assertEqual(manifest["preserved_source_overlay_ids"], ["q0"])

    def test_scope_confirmation_preserves_machine_flag_separately(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = self.fixture(root)
            initial_bytes = (root / "data/study_v2/audited_original.jsonl").read_bytes()
            proof = confirm_reference_scope(root, "q0", [{"unit_id": "book.p0001.u", "quotes": ["known value"]}],
                "The exact requested definition is supported; the unrelated later label is outside this question's scope")
            current = read_jsonl(root / "data/study_v2/resolved_original.jsonl")[0]
            self.assertFalse(current["reference_audit"]["needs_review"])
            self.assertFalse(current["reference_resolution"]["needs_review"])
            self.assertTrue(proof["before_case"]["reference_resolution"]["needs_review"])
            self.assertFalse(proof["human_reviewed"])
            self.assertEqual(current["facets"], qs[0]["facets"])
            self.assertEqual((root / "data/study_v2/audited_original.jsonl").read_bytes(), initial_bytes)
            self.assertTrue(verify_reference_scope_confirmation(root, current))
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Do not reset an independent scope confirmation")):
                replayed = resolve_audit_cases(root, Config(), workers=1)
            self.assertEqual(replayed[0], current)
            manifest = read_json(root / "data/study_v2/resolution_manifest.json")
            self.assertEqual(manifest["scope_confirmations"]["q0"], current["reference_scope_confirmation"]["proof_record_hash"])
            self.assertEqual((root / "data/study_v2/audited_original.jsonl").read_bytes(), initial_bytes)
            before_replay = (root / "data/study_v2/resolved_original.jsonl").read_bytes()
            proof_path = root / current["reference_scope_confirmation"]["proof_record_path"]
            damaged_proof = read_json(proof_path)
            damaged_proof["scope_rationale"] = "tampered proof"
            write_json(proof_path, damaged_proof)
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Bad proofs must stop before any API")):
                with self.assertRaisesRegex(ValueError, "hash/approval mismatch"):
                    resolve_audit_cases(root, Config(), workers=1)
            self.assertEqual((root / "data/study_v2/resolved_original.jsonl").read_bytes(), before_replay)

    def test_replay_rejects_changed_v1_before_api_and_preserves_final_gold(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            confirm_reference_scope(root, "q0", [{"unit_id": "book.p0001.u", "quotes": ["known value"]}],
                "The exact requested definition is supported by the literal source and unrelated labels are out of scope")
            before = (root / "data/study_v2/resolved_original.jsonl").read_bytes()
            snapshot = read_json(root / "data/study_v1/snapshot.json")
            snapshot["questions"][0]["question"] = "changed original question"
            snapshot["study_hash"] = digest({k: v for k, v in snapshot.items() if k != "study_hash"})
            write_json(root / "data/study_v1/snapshot.json", snapshot)
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Changed v1 must stop before API")):
                with self.assertRaisesRegex(ValueError, "immutable original question"):
                    resolve_audit_cases(root, Config(), workers=1)
            self.assertEqual((root / "data/study_v2/resolved_original.jsonl").read_bytes(), before)

    def test_minimal_literal_correction_needs_matching_source_context(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = self.fixture(root)
            qs[0]["reference_answer"] = "The design requires 2 groops: experimental and control."
            write_jsonl(root / "data/study_v2/resolved_original.jsonl", qs)
            corrected = "The design requires 2 groups: experimental and control."
            evidence = [{"unit_id": "book.p0001.u", "quotes": [corrected]}]
            record = confirm_reference_scope(root, "q0", evidence,
                "The original source clearly prints groups and the reference contains a small transcription spelling error", corrected)
            self.assertTrue(record["literal_edits"])
            current = read_jsonl(root / "data/study_v2/resolved_original.jsonl")[0]
            self.assertEqual(current["reference_answer"], corrected)
            self.assertTrue(verify_reference_scope_confirmation(root, current))
            with self.assertRaisesRegex(ValueError, "matching surrounding text"):
                confirm_reference_scope(root, "q0", evidence,
                    "A different group count must not be inserted without literal source support", corrected.replace("2", "3"))


if __name__ == "__main__":
    unittest.main()
