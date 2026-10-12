from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from raglab.core import Config, digest, read_json, write_json
from raglab.study_v2.audit import GoldAudit, audit_gold, literal_quote, normalize_verdict_fields, validate_audit
from raglab.study_v2.grading import (RoundGrade, _validate_spans, consistency_issues, decode_span_grade,
    candidate_citation_ids, candidate_span_catalog, grade_schema, grade_trial, literal_span_catalog, wire_grade_schema)
from raglab.study_v2.grading import check_slot_specs, proof_span_ids


def case():
    return {"question_id": "q", "question": "What is known?", "reference_answer": "known value",
        "grounding": "corpus", "category": "definition", "expected_behavior": "answer the definition",
        "facets": [{"description": "known concept", "evidence": [{"unit_id": "book.p0001.u", "quotes": ["known value"]}]}],
        "history_evidence": [], "conversation_id": None, "turn_index": 1, "split": "dev"}


def units():
    return {"book.p0001.u": {"unit_id": "book.p0001.u", "document_id": "book", "filename": "book.pdf",
        "pdf_page": 1, "printed_page": "1", "kind": "text", "text": "known value and another value", "dependencies": []}}


def grade(score, fulfillment="complete", **updates):
    value = {"correctness_completeness_0_4": score, "citation_support_fraction": 1., "unsupported_claims": 0,
        "history_accuracy": None, "insufficient_response_correct": None, "reason": "Source supports the request",
        "fulfillment": fulfillment, "fulfills_request": fulfillment in {"complete", "appropriate_abstention"},
        "appropriate_abstention": None, "reference_conflict": False,
        "supporting_evidence": [{"source_id": "book.p0001.u.c000", "quote": "known value", "origin": "retrieved"}],
        "needs_review": False, "obligation_checks": [{"requirement": "Address the requested fact",
            "status": "fulfilled" if fulfillment in {"complete", "appropriate_abstention"} else
                "partial" if fulfillment == "partial" else "uncertain" if fulfillment == "uncertain" else "missing",
            "candidate_span_ids": [] if fulfillment == "unfulfilled" else ["a0000"], "supporting_span_ids": [],
            "reason": "Actual candidate text addresses the request"}], "claim_checks": []}
    value.update(updates)
    return value


class FakeClient:
    def __init__(self, result, prompts):
        self.result, self.prompts, self.events = result, prompts, []
    def structured(self, prompt, schema, **kwargs):
        self.prompts.append(prompt)
        value = deepcopy(self.result)
        if "supporting_span_ids" in schema.model_fields and "supporting_evidence" in value:
            payload = json.JSONDecoder().raw_decode(prompt[prompt.index('{"question":'):])[0]
            chosen = []
            for index, span in enumerate(value.pop("supporting_evidence")):
                base_id = re.sub(r"\.c\d+$", "", span["source_id"])
                matches = [s for s in payload["literal_span_catalog"] if s["origin"] == span["origin"]
                    and re.sub(r"\.c\d+$", "", s["source_id"]) == base_id
                    and literal_quote(span["quote"], s["quote"]) is not None]
                chosen.append(matches[0]["span_id"] if matches else f"not_supplied_{index}")
            value["supporting_span_ids"] = chosen
            obligations = value.pop("obligation_checks")
            claims = value.pop("claim_checks")
            for index, spec in enumerate(payload["obligation_slots"]):
                check = deepcopy(obligations[min(index, len(obligations) - 1)])
                check.pop("requirement")
                value[spec["slot_id"]] = check
            for index, spec in enumerate(payload["claim_slots"]):
                check = deepcopy(claims[min(index, len(claims) - 1)]) if claims else {
                    "status": "supported", "material": False, "source_scope": "not_applicable",
                    "citation_status": "not_required", "cited_source_ids": [], "supporting_span_ids": [],
                    "reason": "No decisive material claim in this fixture"}
                check.pop("candidate_span_ids", None)
                check.setdefault("visible_support_status", "unsupported" if check["status"] in {"incorrect", "unsupported"} else
                    "supported" if check["material"] else "not_required")
                check.setdefault("visible_support_span_ids", [sid for sid in check["supporting_span_ids"]
                    if sid in payload["visible_support_span_catalog_ids"]])
                check.setdefault("citation_span_ids", [sid for sid in check["supporting_span_ids"]
                    if sid in payload["citation_span_catalog_ids"]])
                value[spec["slot_id"]] = check
        return schema.model_validate(value)
    def summary(self, since=0):
        return {"api_calls": 1, "cache_hits": 0, "paid_cost_usd": .001, "logical_cost_usd": .001,
            "logical_api_latency_seconds": .1, "events": []}


class GradeTests(unittest.TestCase):
    def row(self):
        return {"answer": {"answer": "known value", "citations": ["book.p0001.u.c000"]},
            "context": "[book.p0001.u.c000] book.pdf, PDF page 1\nknown value and another value",
            "history_visible": [], "memory": [], "current_user_turn_id": "t1:user",
            "method": "SECRET_METHOD", "ai_grade": {"reason": "SECRET_OLD_GRADE", "correctness_completeness_0_4": 0}}

    def run_grade(self, results, case_value=None, row=None, units_value=None):
        prompts, namespaces = [], []
        results = iter(results)
        def factory(root, config, phase, namespace):
            namespaces.append(namespace)
            return FakeClient(next(results), prompts)
        with patch("raglab.study_v2.base.client_for", side_effect=factory):
            result = grade_trial(Path("."), Config(), case_value or case(), row or self.row(), units_value or units())
        return result, prompts, namespaces

    def wire_fixture(self, raw, catalog, c=None, row=None, answer_catalog=None):
        c, row = c or case(), row or self.row()
        answer_catalog = answer_catalog if answer_catalog is not None else candidate_span_catalog(row["answer"]["answer"])
        obligations, claims = check_slot_specs(c, answer_catalog)
        visible, cited = proof_span_ids(catalog, candidate_citation_ids(row))
        payload = {"question": c["question"], "literal_span_catalog": catalog,
            "obligation_slots": obligations, "claim_slots": claims,
            "visible_support_span_catalog_ids": visible, "citation_span_catalog_ids": cited}
        wire, _ = wire_grade_schema(c, row, catalog, answer_catalog)
        return FakeClient(raw, []).structured(json.dumps(payload), wire).model_dump()

    def test_appropriate_abstention_can_score_four_and_prompts_are_blinded(self):
        c = case()
        c.update(question="What is my unknown private score?", reference_answer="Cannot know without scores", grounding="unanswerable", facets=[])
        verdict = grade(4, "appropriate_abstention", appropriate_abstention=True,
            insufficient_response_correct=True, supporting_evidence=[])
        result, prompts, namespaces = self.run_grade([verdict, verdict], c)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)
        self.assertFalse(result["needs_review"])
        self.assertEqual(result["judge_usage"]["api_calls"], 2)
        self.assertNotEqual(namespaces[0], namespaces[1])
        self.assertNotEqual(prompts[0], prompts[1])
        for prompt in prompts:
            self.assertNotIn("SECRET_METHOD", prompt)
            self.assertNotIn("SECRET_OLD_GRADE", prompt)
            self.assertNotIn("3.3", prompt)

    def test_score_disagreement_uses_median_of_three(self):
        result, _, namespaces = self.run_grade([grade(2, "partial"), grade(4), grade(3, "partial")])
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 3)
        self.assertTrue(result["adjudicated"])
        self.assertEqual(len(namespaces), 3)
        self.assertEqual(result["judge_usage"]["paid_cost_usd"], .003)

    def test_logical_contradiction_triggers_third_without_auto_score_change(self):
        contradiction = grade(3)
        self.assertTrue(consistency_issues(contradiction))
        result, _, _ = self.run_grade([contradiction, contradiction, grade(3, "partial")])
        self.assertTrue(result["adjudicated"])
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 3)
        self.assertFalse(result["needs_review"])

    def test_unresolved_reference_conflict_is_flagged(self):
        conflict = grade(2, "uncertain", fulfills_request=False, reference_conflict=True, needs_review=True)
        result, _, _ = self.run_grade([conflict, conflict, conflict])
        self.assertTrue(result["needs_review"])

    def test_explicit_adjudication_can_resolve_a_false_alarm(self):
        conflict = grade(2, "partial", reference_conflict=True)
        resolved = grade(3, "partial", resolved_prior_reference_conflict=True,
            conflict_resolution_reason="The supplied literal definition supports the reference; the first round misread it")
        result, _, _ = self.run_grade([conflict, grade(4), resolved])
        self.assertFalse(result["needs_review"])
        self.assertTrue(result["prior_reference_conflict_resolved"])

    def test_resolved_judge_conflict_never_clears_an_unresolved_gold_audit(self):
        c = case()
        c["reference_audit"] = {"needs_review": True}
        conflict = grade(2, "partial", reference_conflict=True)
        resolved = grade(3, "partial", resolved_prior_reference_conflict=True,
            conflict_resolution_reason="First round misread the literal definition")
        result, _, _ = self.run_grade([conflict, grade(4), resolved], c)
        self.assertTrue(result["needs_review"])

    def test_partial_score_one_does_not_create_artificial_contradiction(self):
        self.assertFalse(consistency_issues(grade(1, "partial")))

    def test_literal_unit_chunk_aliases_are_recorded_without_score_or_quote_changes(self):
        raw = grade(4, supporting_evidence=[
            {"source_id": "book.p0001.u", "origin": "retrieved", "quote": "known  value"},
            {"source_id": "book.p0001.u.c000", "origin": "corpus", "quote": "another value"}])
        value = RoundGrade.model_validate(raw)
        sources = {"corpus": {"book.p0001.u": "known value and another value"},
            "retrieved": {"book.p0001.u.c000": "known value and another value"}, "user_history": {}}
        normalized = _validate_spans(value, sources)
        self.assertEqual(value.correctness_completeness_0_4, 4)
        self.assertEqual(value.supporting_evidence[0].quote, "known  value")
        self.assertEqual(value.supporting_evidence[1].quote, "another value")
        self.assertEqual(normalized, [
                {"index": 0, "origin": "retrieved", "raw_source_id": "book.p0001.u",
                    "source_id": "book.p0001.u.c000", "rule": "unit_to_retrieved_chunk"},
                {"index": 1, "origin": "corpus", "raw_source_id": "book.p0001.u.c000",
                    "source_id": "book.p0001.u", "rule": "chunk_to_corpus_unit"}])

    def test_aliases_cannot_rescue_unknown_ambiguous_or_nonliteral_evidence(self):
        sources = {"corpus": {"book.p0001.u": "known value and another value"},
            "retrieved": {"book.p0001.u.c000": "known value", "book.p0001.u.c001": "known value"},
            "user_history": {"t1:user": "user fact"}}
        bad_spans = [
            {"source_id": "book.p0001.u", "origin": "retrieved", "quote": "known value"},
            {"source_id": "book.p0001.u.c999", "origin": "corpus", "quote": "known value"},
            {"source_id": "invented", "origin": "corpus", "quote": "known value"},
            {"source_id": "book.p0001.u", "origin": "retrieved", "quote": "another value"},
            {"source_id": "book.p0001.u.c000", "origin": "corpus", "quote": "fabricated value"},
            {"source_id": "book.p0001.u", "origin": "user_history", "quote": "known value"}]
        for span in bad_spans:
            with self.subTest(span=span):
                value = RoundGrade.model_validate(grade(4, supporting_evidence=[span]))
                with self.assertRaises(ValueError):
                    _validate_spans(value, sources)

    def test_exact_ids_and_quotes_remain_unchanged_without_alias_logs(self):
        span = {"source_id": "book.p0001.u.c000", "origin": "retrieved", "quote": "known  value"}
        raw = grade(4, supporting_evidence=[span])
        value = RoundGrade.model_validate(raw)
        self.assertEqual(_validate_spans(value, {"corpus": {},
            "retrieved": {"book.p0001.u.c000": "known value"}, "user_history": {}}), [])
        self.assertEqual(value.supporting_evidence[0].model_dump(), span)

    def test_literal_catalog_windows_preserve_whitespace_and_cover_sources(self):
        text = "  first\\line\n\t" + "Thai formula = \\frac{a}{b};  " * 50 + " tail\f"
        sources = {"corpus": {"u": text}, "retrieved": {}, "user_history": {"t1:user": "  short  fact\n"}}
        catalog = literal_span_catalog(sources)
        self.assertEqual(catalog, literal_span_catalog(sources))
        self.assertEqual(catalog[-1]["quote"], "  short  fact\n")
        windows = [s["quote"] for s in catalog if s["origin"] == "corpus"]
        self.assertTrue(all(len(s) == 480 and s in text for s in windows))
        self.assertTrue(text.startswith(windows[0]))
        self.assertTrue(text.endswith(windows[-1]))
        self.assertEqual(len({s["span_id"] for s in catalog}), len(catalog))

    def test_wire_enum_selects_literal_evidence_without_generating_quotes(self):
        sources = {"corpus": {"u": "LaTeX: r = \\frac{a}{b}"}, "retrieved": {}, "user_history": {}}
        catalog = literal_span_catalog(sources)
        canonical, _ = grade_schema(case(), self.row())
        wire, _ = wire_grade_schema(case(), self.row(), catalog)
        payload = self.wire_fixture(grade(3, "partial", supporting_evidence=[]), catalog)
        payload["supporting_span_ids"] = [catalog[0]["span_id"]]
        decoded = decode_span_grade(wire.model_validate(payload), catalog, canonical,
            case=case(), candidate_catalog=candidate_span_catalog(self.row()["answer"]["answer"]), cited_source_ids=candidate_citation_ids(self.row()))
        self.assertEqual(decoded.supporting_evidence[0].quote, "LaTeX: r = \\frac{a}{b}")
        self.assertEqual(decoded.correctness_completeness_0_4, 3)
        self.assertEqual(decoded.reason, payload["reason"])
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            wire.model_validate({**payload, "supporting_span_ids": ["not supplied"]})
        with self.assertRaises(ValidationError):
            wire.model_validate({**payload, "supporting_evidence": [{"quote": "LaTeX: r = ..."}]})

    def test_each_saved_round_can_be_reconstructed_from_wire_ids_and_catalog(self):
        result, prompts, _ = self.run_grade([grade(4), grade(4)])
        canonical, _ = grade_schema(case(), self.row())
        for r, prompt in zip(result["rounds"], prompts):
            payload = json.JSONDecoder().raw_decode(prompt[prompt.index('{"question":'):])[0]
            catalog = payload["literal_span_catalog"]
            wire, _ = wire_grade_schema(case(), self.row(), catalog)
            self.assertEqual(digest(catalog), r["literal_span_catalog_hash"])
            self.assertEqual(digest(wire.model_json_schema()), r["wire_schema_hash"])
            self.assertEqual(digest(canonical.model_json_schema()), r["canonical_schema_hash"])
            answer_catalog = payload["candidate_answer_span_catalog"]
            self.assertEqual(digest(answer_catalog), r["candidate_span_catalog_hash"])
            self.assertEqual(digest(payload["obligation_slots"]), r["obligation_slots_hash"])
            self.assertEqual(digest(payload["claim_slots"]), r["claim_slots_hash"])
            decoded = decode_span_grade(wire.model_validate(r["raw_wire_grade"]), catalog, canonical,
                case=case(), candidate_catalog=answer_catalog, cited_source_ids=candidate_citation_ids(self.row()))
            self.assertEqual(decoded.model_dump(), r["grade"])
            self.assertEqual(r["wire_supporting_span_ids"], r["raw_wire_grade"]["supporting_span_ids"])
            self.assertEqual(r["supporting_evidence_normalizations"], [])

    def test_wire_checks_precede_score_and_cannot_use_gold_as_candidate_anchor(self):
        catalog = literal_span_catalog({"corpus": {"u": "Actual book formula is displayed here"},
            "retrieved": {}, "user_history": {}})
        answer_catalog = candidate_span_catalog("I only provide the formula name")
        canonical, _ = grade_schema(case(), self.row())
        wire, _ = wire_grade_schema(case(), self.row(), catalog, answer_catalog)
        names = list(wire.model_json_schema()["properties"])
        self.assertEqual(names[:2], ["obligation_facet_01", "obligation_request_completeness"])
        self.assertEqual(names[2], "claim_window_01")
        self.assertGreater(names.index("correctness_completeness_0_4"), 1)
        raw = self.wire_fixture(grade(4, supporting_evidence=[]), catalog, answer_catalog=answer_catalog)
        raw["supporting_span_ids"] = ["s0000"]
        raw["obligation_facet_01"]["candidate_span_ids"] = ["s0000"]
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            wire.model_validate(raw)
        raw["obligation_facet_01"]["candidate_span_ids"] = []
        decoded = decode_span_grade(wire.model_validate(raw), catalog, canonical,
            case=case(), candidate_catalog=answer_catalog, cited_source_ids=candidate_citation_ids(self.row()))
        self.assertTrue(any("actual candidate answer anchor" in issue for issue in consistency_issues(decoded, catalog)))

    def test_missing_expression_at_score_four_triggers_review_without_changing_median(self):
        row = self.row()
        row["answer"]["answer"] = "The requested formula is named Formula A."
        obligation = {"requirement": "Display the mathematical expression", "status": "missing",
            "candidate_span_ids": [], "supporting_span_ids": ["s0000"],
            "reason": "The actual candidate names the formula but does not display its expression"}
        bad = grade(4, obligation_checks=[obligation])
        adjudicated = grade(2, "partial", obligation_checks=[obligation])
        result, _, _ = self.run_grade([bad, bad, adjudicated], row=row)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)
        self.assertTrue(result["needs_review"])
        self.assertTrue(result["adjudicated"])
        self.assertIn("requested obligation", result["rounds"][0]["consistency_issues"][0])

    def test_named_slots_require_all_facets_and_the_final_answer_window(self):
        c = case()
        c["facets"] = [{"description": f"required aspect {i}" + ("x" * 300 if i == 3 else ""),
            "evidence": deepcopy(c["facets"][0]["evidence"])} for i in range(4)]
        row = self.row()
        row["answer"]["answer"] = "first part " * 100 + " final material claim must also be checked"
        answer_catalog = candidate_span_catalog(row["answer"]["answer"])
        catalog = literal_span_catalog({"corpus": {}, "retrieved": {"book.p0001.u.c000": "known value"}, "user_history": {}})
        wire, _ = wire_grade_schema(c, row, catalog, answer_catalog)
        raw = self.wire_fixture(grade(4), catalog, c, row)
        required = set(wire.model_json_schema()["required"])
        self.assertTrue({f"obligation_facet_{i:02d}" for i in range(1, 5)} <= required)
        self.assertIn("obligation_request_completeness", required)
        last = f"claim_window_{len(answer_catalog):02d}"
        self.assertIn(last, required)
        from pydantic import ValidationError
        for missing in ("obligation_facet_03", "obligation_request_completeness", last):
            bad = deepcopy(raw)
            bad.pop(missing)
            with self.assertRaises(ValidationError):
                wire.model_validate(bad)
        canonical, _ = grade_schema(c, row)
        result = decode_span_grade(wire.model_validate(raw), catalog, canonical, case=c,
            candidate_catalog=answer_catalog, cited_source_ids=candidate_citation_ids(row))
        self.assertEqual([check.requirement for check in result.obligation_checks[:4]], [f["description"] for f in c["facets"]])
        self.assertEqual([check.candidate_span_ids for check in result.claim_checks], [[s["span_id"]] for s in answer_catalog])
        self.assertIn("final material claim", answer_catalog[-1]["quote"])

    def test_semantic_proof_contradictions_adjudicate_once_without_validation_retries(self):
        bad = grade(4, claim_checks=[{"candidate_span_ids": ["a0000"], "status": "supported", "material": True,
            "source_scope": "matched", "visible_support_status": "supported", "visible_support_span_ids": [],
            "citation_status": "supported", "cited_source_ids": ["book.p0001.u.c000"], "citation_span_ids": [],
            "supporting_span_ids": ["s0000"], "reason": "Book truth exists, but selected visible/citation proof is absent"}])
        result, prompts, _ = self.run_grade([bad, bad, bad])
        self.assertEqual(len(prompts), 3, "Semantic contradictions trigger one adjudication, not three repair calls per round")
        self.assertEqual(result["judge_usage"]["api_calls"], 3)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)
        self.assertTrue(result["needs_review"])
        self.assertTrue(any("actual retrieved/user proof" in issue for issue in result["rounds"][0]["consistency_issues"]))
        self.assertTrue(any("each actual cited" in issue for issue in result["rounds"][0]["consistency_issues"]))

    def test_wrong_formula_condition_and_citation_are_not_complete_even_with_correct_name(self):
        text = "Formula A requires equal item difficulty. Formula B scores a correct answer as 1 and an incorrect answer as 0."
        data = deepcopy(units())
        data["book.p0001.u"]["text"] = text
        c = case()
        c.update(question="State Formula B and its assumptions", reference_answer="Formula B uses scores 1 and 0",
            facets=[{"description": "Formula B scoring assumption", "evidence": [
                {"unit_id": "book.p0001.u", "quotes": ["Formula B scores a correct answer as 1 and an incorrect answer as 0."]}]}])
        row = self.row()
        row["context"] = "[book.p0001.u.c000] book.pdf, PDF page 1\n" + text
        row["answer"]["answer"] = "Formula B requires equal item difficulty [book.p0001.u.c000]."
        obligation = {"requirement": "Give Formula B's own assumption", "status": "incorrect",
            "candidate_span_ids": ["a0000"], "supporting_span_ids": ["s0001"],
            "reason": "The answer transfers Formula A's condition to Formula B"}
        claim = {"candidate_span_ids": ["a0000"], "status": "incorrect", "material": True,
            "source_scope": "mismatched", "citation_status": "unsupported", "cited_source_ids": ["book.p0001.u.c000"],
            "supporting_span_ids": ["s0001"], "reason": "The citation states this condition only for Formula A"}
        bad = grade(4, obligation_checks=[obligation], claim_checks=[claim],
            supporting_evidence=[{"source_id": "book.p0001.u.c000", "origin": "retrieved", "quote": text}])
        final = deepcopy(bad)
        final.update(correctness_completeness_0_4=1, fulfillment="partial", fulfills_request=False,
            citation_support_fraction=0., unsupported_claims=1)
        result, _, _ = self.run_grade([bad, bad, final], c, row, data)
        issues = result["rounds"][0]["consistency_issues"]
        self.assertTrue(any("incorrect material" in issue for issue in issues))
        self.assertTrue(any("unsupported citation" in issue for issue in issues))
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)

    def test_citation_support_cannot_be_established_by_gold_only_passage(self):
        catalog = literal_span_catalog({"corpus": {"book.p0001.u": "known value"},
            "retrieved": {"book.p0001.u.c000": "known value"}, "user_history": {}})
        row = self.row()
        canonical, _ = grade_schema(case(), row)
        wire, _ = wire_grade_schema(case(), row, catalog)
        raw = self.wire_fixture(grade(4, claim_checks=[{"candidate_span_ids": ["a0000"], "status": "supported", "material": True,
            "source_scope": "matched", "citation_status": "supported", "cited_source_ids": ["book.p0001.u.c000"],
            "supporting_span_ids": ["s0000"], "reason": "Gold alone is not proof of the actual citation"}]), catalog)
        raw["supporting_span_ids"] = ["s0000"]
        decoded = decode_span_grade(wire.model_validate(raw), catalog, canonical,
            case=case(), candidate_catalog=candidate_span_catalog(row["answer"]["answer"]), cited_source_ids=candidate_citation_ids(row))
        self.assertTrue(any("Supported-citation" in issue for issue in consistency_issues(decoded, catalog)))
        self.assertEqual(decoded.correctness_completeness_0_4, 4)
        self.assertEqual(decoded.claim_checks[0].status, "supported", "Gold truth support remains valid and unchanged")
        raw["claim_window_01"]["citation_span_ids"] = ["s0000"]
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            wire.model_validate(raw)

    def test_total_sample_cannot_satisfy_per_group_minimum_in_material_extra_claim(self):
        text = "Divide the total sample into two equal groups. Each group requires at least 30 participants."
        data = deepcopy(units())
        data["book.p0001.u"]["text"] = text
        row = self.row()
        row["answer"]["answer"] = "30 total means 15 per group. This satisfies the minimum of 30 per group [book.p0001.u.c000]."
        row["context"] = "[book.p0001.u.c000] book.pdf, PDF page 1\n" + text
        c = case()
        c.update(question="Divide my total sample of 30 into two equal groups", reference_answer="15 in each group",
            facets=[{"description": "Two equal groups", "evidence": [
                {"unit_id": "book.p0001.u", "quotes": ["Divide the total sample into two equal groups."]}]}])
        claim = {"candidate_span_ids": ["a0000"], "status": "incorrect", "material": True,
            "source_scope": "mismatched", "citation_status": "unsupported", "cited_source_ids": ["book.p0001.u.c000"],
            "supporting_span_ids": ["s0001"], "reason": "15 per group is below a minimum of 30 per group; the total is not the per-group value"}
        bad = grade(4, claim_checks=[claim], supporting_evidence=[
            {"source_id": "book.p0001.u.c000", "origin": "retrieved", "quote": text}])
        adjudicated = deepcopy(bad)
        adjudicated.update(correctness_completeness_0_4=3, fulfillment="partial", fulfills_request=False,
            citation_support_fraction=0., unsupported_claims=1)
        result, _, _ = self.run_grade([bad, bad, adjudicated], c, row, data)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)
        self.assertTrue(result["needs_review"])
        self.assertTrue(any("incorrect material" in s for s in result["rounds"][0]["consistency_issues"]))

    def test_proper_clarification_can_fulfill_unanswerable_request_but_needless_refusal_cannot(self):
        row = self.row()
        row["answer"].update(answer="Please provide your pretest and posttest scores; they are missing.",
            citations=[], insufficient_evidence=True, needs_clarification=True)
        c = case()
        c.update(question="Calculate my personal efficiency without supplied scores", grounding="unanswerable",
            category="unanswerable", facets=[], reference_answer="Ask for missing pretest/posttest scores")
        correct = grade(4, "appropriate_abstention", appropriate_abstention=True,
            insufficient_response_correct=True, supporting_evidence=[])
        result, _, _ = self.run_grade([correct, correct], c, row)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 4)
        self.assertFalse(result["needs_review"])
        needless = grade(1, "inappropriate_abstention", appropriate_abstention=False,
            insufficient_response_correct=False, supporting_evidence=[],
            obligation_checks=[{"requirement": "State the available book definition", "status": "missing",
                "candidate_span_ids": [], "supporting_span_ids": ["s0000"], "reason": "No private score is needed to state a definition"}])
        result, _, _ = self.run_grade([needless, needless], case(), row)
        self.assertEqual(result["grade"]["correctness_completeness_0_4"], 1)
        self.assertFalse(result["needs_review"])

    def test_grading_output_fields_have_finite_bounds(self):
        from pydantic import ValidationError
        with self.assertRaises(ValidationError):
            RoundGrade.model_validate(grade(4, reason="x" * 1201))
        with self.assertRaises(ValidationError):
            RoundGrade.model_validate(grade(4, supporting_evidence=[
                {"source_id": "s", "quote": "x" * 601, "origin": "corpus"}]))

    def test_applicable_grading_metrics_cannot_be_null(self):
        from pydantic import ValidationError
        c = {**case(), "grounding": "unanswerable", "facets": []}
        schema, requirements = grade_schema(c, self.row())
        self.assertTrue(requirements["insufficient_response_correct_required"])
        with self.assertRaises(ValidationError):
            schema.model_validate(grade(4))
        c = {**case(), "category": "memory", "grounding": "history"}
        schema, requirements = grade_schema(c, self.row())
        self.assertTrue(requirements["history_accuracy_required"])
        with self.assertRaises(ValidationError):
            schema.model_validate(grade(4))

    def test_alternative_literal_evidence_is_accepted(self):
        alternative = grade(4, supporting_evidence=[{"source_id": "book.p0001.u", "quote": "another value", "origin": "corpus"}])
        result, _, _ = self.run_grade([alternative, alternative])
        self.assertFalse(result["needs_review"])
        self.assertIn("another value", result["rounds"][0]["grade"]["supporting_evidence"][0]["quote"])

    def test_fabricated_quotes_are_rejected_not_billed_in_tests(self):
        invalid = grade(4, supporting_evidence=[{"source_id": "book.p0001.u", "quote": "invented value", "origin": "corpus"}])
        with self.assertRaisesRegex(ValueError, "supporting_span_ids"):
            self.run_grade([invalid])

    def test_changed_answer_changes_cache_namespace(self):
        _, _, first = self.run_grade([grade(4), grade(4)])
        changed = self.row()
        changed["answer"]["answer"] = "another answer"
        _, _, second = self.run_grade([grade(4), grade(4)], row=changed)
        self.assertNotEqual(first[0], second[0])


class AuditTests(unittest.TestCase):
    def test_literal_spans_only_ignore_whitespace(self):
        self.assertEqual(literal_quote("n = 20 คน", "n = 20\nคน"), "n = 20\nคน")
        self.assertIsNone(literal_quote("n = 21 คน", "n = 20\nคน"))

    def test_source_conflict_cannot_force_approved(self):
        value = GoldAudit(status="approved", reason="conflict", corrected_reference_answer="",
            evidence_overlays=[], supporting_evidence=[], source_conflict=True, inspect_page_ids=[])
        with self.assertRaisesRegex(ValueError, "requires review"):
            validate_audit(value, case(), units())

    def test_needs_review_placeholder_is_quarantined_without_changing_gold(self):
        value = GoldAudit(status="needs_review", reason="cannot verify", corrected_reference_answer=":",
            evidence_overlays=[], supporting_evidence=[], source_conflict=False, inspect_page_ids=[])
        self.assertTrue(normalize_verdict_fields(value, case(), units()))
        validate_audit(value, case(), units())
        self.assertEqual(value.corrected_reference_answer, "")
        self.assertEqual(value.status, "needs_review")

    def test_approved_can_echo_unchanged_fields_but_cannot_change_gold(self):
        value = GoldAudit(status="approved", reason="confirmed", corrected_reference_answer=case()["reference_answer"],
            evidence_overlays=[{"facet_index": 0, "evidence": case()["facets"][0]["evidence"], "reason": "unchanged"}],
            supporting_evidence=[], source_conflict=False, inspect_page_ids=[])
        self.assertEqual(len(normalize_verdict_fields(value, case(), units())), 2)
        validate_audit(value, case(), units())
        changed = value.model_copy(update={"corrected_reference_answer": "another value"})
        with self.assertRaisesRegex(ValueError, "meaningful reference correction"):
            normalize_verdict_fields(changed, case(), units())

    def test_audit_preserves_original_and_resumes_without_new_calls(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = [{**case(), "question_id": f"q{i}"} for i in range(150)]
            corpus = {"corpus_hash": "corpus", "units": list(units().values())}
            original = {"corpus_hash": "corpus", "questions": qs}
            original["study_hash"] = digest(original)
            write_json(root / "data/corpus.json", corpus)
            write_json(root / "data/study_v1/snapshot.json", original)
            original_bytes = (root / "data/study_v1/snapshot.json").read_bytes()
            response = {"status": "corrected", "reason": "Source specifies another value",
                "corrected_reference_answer": "another value", "evidence_overlays": [{"facet_index": 0,
                    "evidence": [{"unit_id": "book.p0001.u", "quotes": ["another value"]}], "reason": "literal source"}],
                "supporting_evidence": [{"unit_id": "book.p0001.u", "quotes": ["another value"]}],
                "source_conflict": False, "inspect_page_ids": []}
            prompts = []
            with patch("raglab.study_v2.base.client_for", side_effect=lambda *a: FakeClient(response, prompts)):
                audited = audit_gold(root, Config(), workers=4)
            self.assertEqual(len(prompts), 150)
            self.assertEqual((root / "data/study_v1/snapshot.json").read_bytes(), original_bytes)
            self.assertEqual(audited[0]["question"], qs[0]["question"])
            self.assertEqual(audited[0]["split"], qs[0]["split"])
            self.assertEqual(audited[0]["facets"][0]["description"], qs[0]["facets"][0]["description"])
            self.assertEqual(audited[0]["reference_answer"], "another value")
            with patch("raglab.study_v2.base.client_for", side_effect=AssertionError("No repeat API call")):
                self.assertEqual(audit_gold(root, Config(), workers=4), audited)
            manifest = read_json(root / "data/study_v2/audit_manifest.json")
            self.assertEqual(manifest["needs_review"], 0)

    def test_audit_failure_does_not_schedule_all_150_questions(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            qs = [{**case(), "question_id": f"q{i}"} for i in range(150)]
            original = {"corpus_hash": "corpus", "questions": qs}
            original["study_hash"] = digest(original)
            write_json(root / "data/corpus.json", {"corpus_hash": "corpus", "units": list(units().values())})
            write_json(root / "data/study_v1/snapshot.json", original)
            invalid = {"status": "approved", "reason": "confirmed despite changed answer",
                "corrected_reference_answer": "another value", "evidence_overlays": [], "supporting_evidence": [],
                "source_conflict": False, "inspect_page_ids": []}
            prompts = []
            with patch("raglab.study_v2.base.client_for", side_effect=lambda *a: FakeClient(invalid, prompts)) as factory:
                with self.assertRaisesRegex(ValueError, "meaningful reference correction"):
                    audit_gold(root, Config(), workers=1)
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(len(prompts), 2)
            records = list((root / "data/study_v2/audit_failures").glob("*.json"))
            self.assertEqual(len(records), 1)
            self.assertEqual(len(read_json(records[0])["attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
