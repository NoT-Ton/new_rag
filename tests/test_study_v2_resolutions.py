from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from raglab.core import Config, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.study_v2.audit import GoldAudit, gold_audit_schema, normalize_verdict_fields, validate_audit
from raglab.study_v2.answerability import confirm_reference_scope
from raglab.study_v2.resolutions import confirmed_pdf_sources, resolve_audit_cases, verified_pdf_sources
from tests.test_study_v2_audit_grading import FakeClient, case, units


class ResolutionTests(unittest.TestCase):
    def proof(self, root):
        source = b"original page image fixture"
        crop = b"independent crop fixture"
        (root / "data/prepared").mkdir(parents=True)
        (root / "data/prepared/page.jpg").write_bytes(source)
        (root / "data/prepared/crop.png").write_bytes(crop)
        write_jsonl(root / "data/prepared/pages.jsonl", [{"page_id": "book.p0001", "image_path": "data/prepared/page.jpg"}])
        record = {"page_id": "book.p0001", "filename": "book.pdf", "pdf_page": 1, "printed_page": "1",
            "source_image_sha256": hashlib.sha256(source).hexdigest(),
            "verdict": {"readable": True, "needs_review": False, "literal_visible_text": ["WRONG MODEL TRANSCRIPTION"]},
            "independent_visual_validation": {"status": "confirmed", "reviewer": "Codex visual review, AI not human",
                "literal_visible_text": ["known value and another value"], "source_image_sha256": hashlib.sha256(source).hexdigest(),
                "evidence_image_sha256": hashlib.sha256(crop).hexdigest(), "evidence_image_path": "data/prepared/crop.png"}}
        write_json(root / "data/study_v2/pdf_inspections/proof.json", record)
        return record

    def fixture(self, root, *, conflict=False):
        qs = [{**case(), "question_id": f"q{i}", "reference_audit": {"needs_review": i == 0,
            "status": "needs_review" if i == 0 else "approved", "reason": "initial audit"}} for i in range(150)]
        corpus_units = list(units().values()) + [{**units()["book.p0001.u"], "unit_id": "book.p0002.unused",
            "pdf_page": 2, "printed_page": "2", "text": "known value in an unused candidate"}]
        write_json(root / "data/corpus.json", {"corpus_hash": "corpus", "units": corpus_units})
        write_json(root / "data/study_v1/source_partition.json", {u["unit_id"]: "dev" for u in corpus_units})
        records = []
        for q in qs:
            records.append({"question_id": q["question_id"], "audited_case": q, "needs_review": q["reference_audit"]["needs_review"],
                "verdict": {"status": q["reference_audit"]["status"], "reason": "initial audit", "corrected_reference_answer": "",
                    "evidence_overlays": [], "supporting_evidence": [], "source_conflict": conflict and q["question_id"] == "q0",
                    "inspect_page_ids": ["book.p0001"] if conflict and q["question_id"] == "q0" else []}})
        write_jsonl(root / "data/study_v2/audited_original.jsonl", qs)
        write_jsonl(root / "data/study_v2/audit_records.jsonl", records)
        return qs

    def test_raw_vl_readability_does_not_confirm_pdf_truth(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = self.proof(root)
            record.pop("independent_visual_validation")
            write_json(root / "data/study_v2/pdf_inspections/proof.json", record)
            self.assertEqual(confirmed_pdf_sources(root), [])

    def test_pdf_truth_uses_independent_literal_and_rejects_tampering(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.proof(root)
            proof = confirmed_pdf_sources(root)[0]
            self.assertEqual(proof["text"], "known value and another value")
            self.assertNotIn("WRONG", proof["text"])
            self.assertFalse(proof["human_reviewed"])
            c = {"PDF_literal_sources": [proof]}
            self.assertEqual(verified_pdf_sources(root, c), [proof])
            bad = deepcopy(c)
            bad["PDF_literal_sources"][0]["text"] = "invented value"
            with self.assertRaisesRegex(ValueError, "does not match"):
                verified_pdf_sources(root, bad)
            (root / "data/prepared/crop.png").write_bytes(b"changed proof")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                confirmed_pdf_sources(root)

    def test_unit_inspection_id_maps_to_allowed_page_and_wire_is_constrained(self):
        value = GoldAudit(status="approved", reason="confirmed", corrected_reference_answer="",
            evidence_overlays=[], supporting_evidence=[], source_conflict=False, inspect_page_ids=["book.p0001.u"])
        self.assertTrue(normalize_verdict_fields(value, case(), units()))
        validate_audit(value, case(), units())
        self.assertEqual(value.inspect_page_ids, ["book.p0001"])
        schema = gold_audit_schema(units())
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            schema.model_validate(value.model_copy(update={"inspect_page_ids": ["book.p0001.u"]}).model_dump())

    def test_conflict_without_independent_image_stays_review_without_api(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, conflict=True)
            original_bytes = (root / "data/study_v2/audited_original.jsonl").read_bytes()
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("No API without original image proof")):
                result = resolve_audit_cases(root, Config(), ["q0"], workers=1)
            self.assertTrue(result[0]["reference_audit"]["needs_review"])
            self.assertEqual(len(result), 150)
            self.assertEqual((root / "data/study_v2/audited_original.jsonl").read_bytes(), original_bytes)

    def test_resolved_pdf_truth_keeps_corpus_facets_and_excludes_unused_candidates(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = self.fixture(root, conflict=True)
            self.proof(root)
            pdf = confirmed_pdf_sources(root)[0]
            response = {"status": "approved", "reason": "Independent image confirms the reference",
                "corrected_reference_answer": "", "evidence_overlays": [],
                "supporting_evidence": [{"unit_id": pdf["unit_id"], "quotes": ["known value"]}],
                "source_conflict": False, "inspect_page_ids": []}
            prompts = []
            before = (root / "data/study_v2/audit_records.jsonl").read_bytes()
            with patch("raglab.study_v2.base.client_for", side_effect=lambda *a: FakeClient(response, prompts)):
                result = resolve_audit_cases(root, Config(), ["q0"], workers=1)
            resolved = result[0]
            self.assertFalse(resolved["reference_audit"]["needs_review"])
            self.assertEqual(resolved["facets"], qs[0]["facets"])
            self.assertEqual(resolved["PDF_literal_sources"], [pdf])
            self.assertEqual((root / "data/study_v2/audit_records.jsonl").read_bytes(), before)
            self.assertNotIn("book.p0002.unused", [u["unit_id"] for u in resolved["reference_resolution"]["source_references"]])
            record = read_json(root / "data/study_v2/resolution_checkpoints/q0.json")
            self.assertIn("book.p0002.unused", record["candidate_sources"])
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Do not repay a resolution")):
                self.assertEqual(resolve_audit_cases(root, Config(), ["q0"], workers=1), result)

    def test_replay_preserves_scoped_pdf_truth_and_rejects_changed_image_before_api(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = self.fixture(root, conflict=True)
            snapshot = {"corpus_hash": "corpus", "questions": deepcopy(qs)}
            snapshot["study_hash"] = digest(snapshot)
            write_json(root / "data/study_v1/snapshot.json", snapshot)
            self.proof(root)
            pdf = confirmed_pdf_sources(root)[0]
            write_jsonl(root / "data/study_v2/resolved_original.jsonl", qs)
            write_json(root / "data/study_v2/resolution_manifest.json", {"questions": 150})
            confirm_reference_scope(root, "q0", [{"unit_id": pdf["unit_id"], "quotes": ["known value"]}],
                "The independently inspected original image literally confirms the exact reference statement")
            final_case = read_jsonl(root / "data/study_v2/resolved_original.jsonl")[0]
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Do not repay source scope confirmation")):
                self.assertEqual(resolve_audit_cases(root, Config(), workers=1)[0], final_case)
            before = (root / "data/study_v2/resolved_original.jsonl").read_bytes()
            (root / "data/prepared/crop.png").write_bytes(b"changed independently checked crop")
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("Changed image must stop before API")):
                with self.assertRaisesRegex(ValueError, "image hash mismatch"):
                    resolve_audit_cases(root, Config(), workers=1)
            self.assertEqual((root / "data/study_v2/resolved_original.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
