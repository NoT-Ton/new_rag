from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from raglab.api import APIError, BudgetExceeded, OpenRouter, Store
from raglab.core import (AnswerResponse, Chunk, Config, FacetPlan, GoldQuestion,
    SupportResponse, VisionPage, context_text, digest, read_json, read_jsonl, write_json, write_jsonl)
from raglab.evaluation import (export_blind_review, load_human_scores, paired_bootstrap,
                              retrieval_metrics, source_coverage, summarize)
from raglab.ingest import (build_chunks, normalize_text, private_glyphs, validate_page, freeze_corpus,
                          review_page, vision_extract, table_numeric_issues, vision_prompt, native_coverage_issues)
from raglab.retrieval import (Index, Retriever, answer, contains_alias, lexical_tokens,
                             pack_ranked, reciprocal_rank_fusion)
from raglab.workflow import split_questions, validate_gold, validate_study


class CharacterCounter:
    """Explicit test fixture: one character per token, never used in research runs."""
    fingerprint = "test-fixture"
    def count(self, text):
        return len(text)
    def windows(self, text, size, overlap):
        result = []
        for a in range(0, len(text), size - overlap):
            b = min(len(text), a + size)
            result.append((a, b))
            if b == len(text):
                break
        return result


def chunk(cid, text, unit=None, kind="text", dependencies=None):
    return Chunk(cid, unit or cid.split(".c")[0], "doc", "fixture.pdf", 1, "10", kind,
                 text, 0, len(text), dependencies or [])


def gold(qid="q1", group="g1", unit="a", quotes=None):
    return GoldQuestion.model_validate({"question_id": qid, "question": f"Question {qid}", "category": "definition",
        "group_id": group, "answerable": True, "reference_answer": "A source-grounded answer", "reviewed": True,
        "facets": [{"description": "definition", "evidence": [{"unit_id": unit, "quotes": quotes or ["Validity measures intended construct."]}]}]})


class FixtureClient:
    def __init__(self, invalid_quotes=False):
        self.invalid_quotes = invalid_quotes
    def embed(self, texts, query=False):
        result = []
        for text in texts:
            low = text.lower()
            v = np.array([float("validity" in low), float("reliability" in low), float("kr-20" in low or "variance" in low)])
            if not v.any():
                v[0] = 1
            result.append(v / np.linalg.norm(v))
        return np.array(result, dtype=np.float32)
    def structured(self, prompt, cls, **kwargs):
        import ast
        if cls is FacetPlan:
            return FacetPlan(facets=["KR-20", "variance"] if "KR-20" in prompt else ["Validity", "Reliability"])
        if cls is SupportResponse or cls.__name__.startswith("SupportBatch_"):
            payload = ast.literal_eval("{" + prompt.split("\n{", 1)[1])
            bundles = []
            for b in payload["bundles"]:
                for c in b["chunks"]:
                    if "ordered_source_spans" in c:
                        c["text"] = "".join(s["text"] for s in c["ordered_source_spans"])
                values = []
                for i, facet in enumerate(payload["facets"]):
                    matched = [c for c in b["chunks"] if facet.lower() in c["text"].lower()]
                    quotes = [{"chunk_id": c["chunk_id"], "quote": "Invented quote" if self.invalid_quotes else c["text"]} for c in matched]
                    values.append({"facet_index": i, "level": "sufficient" if matched else "none", "quotes": quotes})
                bundles.append({"bundle_id": b["bundle_id"], "support": values})
            return SupportResponse.model_validate({"bundles": bundles})
        if cls is AnswerResponse:
            import re
            ids = re.findall(r"\[([^\[\]\s]+\.c\d+)\]", prompt)
            return AnswerResponse(answer="Answer " + " ".join(f"[{i}]" for i in ids), citations=ids,
                                  insufficient_evidence=not ids, missing_information=[])
        raise AssertionError(cls)


def fixture_index():
    chunks = [chunk("a.c000", "Validity measures intended construct.", "a"),
              chunk("b.c000", "Reliability means consistent measurement.", "b"),
              chunk("c.c000", "Validity is important.", "c"),
              chunk("f.c000", "KR-20: r = n/(n-1) [1 - sum(pq)/variance].", "f", "formula", ["d"]),
              chunk("d.c000", "variance means the total score variance; n is item count.", "d", "definition")]
    vectors = np.array([[1, 0, 0], [0, 1, 0], [.9, .1, 0], [0, 0, 1], [0, .01, 1]], dtype=np.float32)
    terms = [{"term_id": "validity", "canonical": "Validity", "aliases": [], "source_units": ["a"], "reviewed": True},
             {"term_id": "reliability", "canonical": "Reliability", "aliases": [], "source_units": ["b"], "reviewed": True}]
    return Index(chunks, vectors, terms, allow_fixture=True)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = fixture_index()
        self.config = Config(context_tokens=1000, candidate_k=5, m2_candidates=5)
    def test_all_main_and_ablation_methods_respect_context(self):
        for method in ("B0", "B1", "M1", "M2", "M1_no_adaptive", "M1_no_terms", "M2_rank", "M2_mmr", "M2_no_dependencies"):
            with self.subTest(method=method):
                result = Retriever(self.index, FixtureClient(), CharacterCounter(), self.config, method).retrieve("Compare Validity and Reliability", 280)
                self.assertLessEqual(result.context_tokens, 280)
                self.assertEqual(result.context, context_text(result.chunks))
                self.assertEqual(len(result.chunks), len({c.chunk_id for c in result.chunks}))
    def test_m1_no_anchor_equals_hybrid(self):
        client = FixtureClient()
        b = Retriever(self.index, client, CharacterCounter(), self.config, "B1").retrieve("general explanation")
        m = Retriever(self.index, client, CharacterCounter(), self.config, "M1").retrieve("general explanation")
        self.assertEqual(b.ranking, m.ranking)
        self.assertEqual(m.trace["fallback"], "B1_no_anchors")
    def test_formula_bundle_contains_definitions(self):
        bundle = self.index.bundle("f.c000")
        self.assertEqual({c.unit_id for c in bundle}, {"f", "d"})
        result = Retriever(self.index, FixtureClient(), CharacterCounter(), self.config, "M2").retrieve("KR-20")
        self.assertIn("f.c000", [c.chunk_id for c in result.chunks])
        self.assertIn("d.c000", [c.chunk_id for c in result.chunks])
        self.assertEqual(result.trace["estimated_facet_coverage"], [1., 1.])
    def test_invalid_support_quote_does_not_get_coverage_credit(self):
        result = Retriever(self.index, FixtureClient(True), CharacterCounter(), self.config, "M2").retrieve("KR-20")
        self.assertTrue(result.trace["invalid_quotes"])
        self.assertTrue(all(v == 0 for v in result.trace["estimated_facet_coverage"]))
    def test_rank_mmr_controls_share_candidate_universe(self):
        results = [Retriever(self.index, FixtureClient(), CharacterCounter(), self.config, m).retrieve("KR-20") for m in ("M2", "M2_rank", "M2_mmr")]
        self.assertEqual(results[0].trace["candidate_universe"], results[1].trace["candidate_universe"])
        self.assertEqual(results[0].trace["candidate_universe"], results[2].trace["candidate_universe"])
    def test_rrf_consensus_and_missing_branch(self):
        scores = reciprocal_rank_fusion(["a", "b"], ["b", "c"])
        self.assertGreater(scores["b"], scores["a"])
        self.assertAlmostEqual(reciprocal_rank_fusion(["a"], ["a"])["a"], 1.)
    def test_codes_not_substrings(self):
        self.assertTrue(contains_alias("Use KR-20.", "KR-20"))
        self.assertFalse(contains_alias("Use KR-200.", "KR-20"))
        self.assertIn("kr-20", lexical_tokens("ใช้สูตร KR-20 และ KR-21"))
    def test_unreviewed_glossary_rejected(self):
        t = {"term_id": "x", "canonical": "x", "aliases": [], "source_units": ["a"], "reviewed": False}
        with self.assertRaises(ValueError):
            Index(self.index.chunks, self.index.vectors, [t], allow_fixture=True)
    def test_answer_citation_validation(self):
        evidence = Retriever(self.index, FixtureClient(), CharacterCounter(), self.config, "B0").retrieve("Validity")
        self.assertTrue(answer("Validity", evidence, FixtureClient()).citations)
        class Bad(FixtureClient):
            def structured(self, *args, **kwargs):
                return AnswerResponse(answer="Unsupported [outside.c000]", citations=["outside.c000"], insufficient_evidence=False, missing_information=[])
        with self.assertRaises(ValueError):
            answer("Validity", evidence, Bad())


class IngestionTests(unittest.TestCase):
    def test_atomic_save_retries_windows_reader_lock_without_losing_old_data(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.jsonl"
            write_jsonl(path, [{"old": True}])
            original_replace = Path.replace
            attempts = []
            def replace_with_reader_lock(temp, target):
                attempts.append(1)
                if len(attempts) == 1:
                    self.assertEqual(read_jsonl(target), [{"old": True}])
                    error = PermissionError("reader holds file")
                    error.winerror = 32
                    raise error
                return original_replace(temp, target)
            with patch.object(Path, "replace", replace_with_reader_lock), patch("raglab.core.time.sleep"):
                write_jsonl(path, [{"new": True}])
            self.assertEqual(len(attempts), 2)
            self.assertEqual(read_jsonl(path), [{"new": True}])
    def test_known_thai_font_glyphs_and_unknown_preserved(self):
        self.assertEqual(normalize_text("ป\uf710ญหา ได\uf70b"), "ปัญหา ได้")
        self.assertEqual(private_glyphs(normalize_text("x\uf8fa")), ["U+F8FA"])
    def test_formula_is_not_cut_and_table_headers_repeated(self):
        page = {"page_id": "doc.p0001", "document_id": "doc", "filename": "fixture.pdf", "pdf_page": 1,
                "vision": {"printed_page": "5", "blocks": [
                    {"local_id": "f", "kind": "formula", "text": "Equation", "latex": "r = \\frac{n}{n-1}", "dependencies": ["d"]},
                    {"local_id": "d", "kind": "definition", "text": "n is count"},
                    {"local_id": "t", "kind": "table", "text": "", "headers": ["A", "B"], "rows": [["123456", "789012"], ["345678", "901234"]]}]}}
        chunks, units = build_chunks([page], CharacterCounter(), Config(chunk_tokens=20, overlap_tokens=3))
        formulas = [c for c in chunks if c.kind == "formula"]
        self.assertEqual(len(formulas), 1)
        self.assertIn("\\frac{n}{n-1}", formulas[0].text)
        tables = [c for c in chunks if c.kind == "table"]
        self.assertEqual(len(tables), 2)
        self.assertTrue(all("A | B" in c.text for c in tables))
        self.assertEqual(formulas[0].dependencies, ["doc.p0001.d"])
    def test_malformed_table_or_dependency_rejected(self):
        for blocks in ([{"local_id": "t", "kind": "table", "text": "", "headers": ["a", "b"], "rows": [["1"]]}],
                       [{"local_id": "x", "kind": "text", "text": "a", "dependencies": ["missing"]}]):
            with self.assertRaises(ValueError):
                validate_page(VisionPage.model_validate({"blocks": blocks}))
    def test_reviewed_table_correction_clears_stale_error_and_preserves_old_draft(self):
        from raglab.ingest import review_page
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "data/prepared/pages.jsonl"
            old = {"page_id": "doc.p0001", "reviewed": False,
                   "validation_error": "Table rows must match headers",
                   "vision": {"blocks": [{"local_id": "t", "kind": "table", "text": "",
                              "headers": ["A", "B"], "rows": [["1"]]}]}}
            write_jsonl(path, [old])
            corrected = {"blocks": [{"local_id": "t", "kind": "table", "text": "",
                         "headers": ["A", "B"], "rows": [["1", "2"]]}]}
            review_page(root, "doc.p0001", approved=True, corrected_vision=corrected)
            current = read_jsonl(path)[0]
            self.assertTrue(current["reviewed"])
            self.assertEqual(current["validation_error"], "")
            history = list((root / "data/prepared/pages/doc.p0001/review_history").glob("*.json"))
            self.assertEqual(len(history), 1)
            self.assertEqual(read_json(history[0]), old)
    def test_unreviewed_corpus_not_frozen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "data/prepared/manifest.json", {"documents": [{"document_id": "doc", "filename": "x.pdf", "pages": 1, "sha256": "wrong"}], "source_hash": "s"})
            write_jsonl(root / "data/prepared/pages.jsonl", [{"page_id": "doc.p0001", "reviewed": False, "vision": None}])
            (root / "book").mkdir()
            (root / "book/x.pdf").write_bytes(b"fixture")
            with self.assertRaises(ValueError):
                freeze_corpus(root, Config(), CharacterCounter())


class BillingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
    def tearDown(self):
        self.directory.cleanup()
    def test_budget_is_persistent_and_atomic(self):
        store = Store(self.root / "cache.sqlite")
        store.reserve("same", "phase", "k", "model", .7, 1.)
        with self.assertRaises(BudgetExceeded):
            Store(self.root / "cache.sqlite").reserve("same", "phase", "next", "model", .4, 1.)
    def test_cache_and_namespace_invalidation(self):
        calls = []
        def transport(endpoint, payload):
            calls.append(payload)
            return {"data": [{"index": i, "embedding": [1.] * 4096} for i in range(len(payload["input"]))],
                    "usage": {"cost": .001, "prompt_tokens": 10}, "provider": "fixture"}
        api = OpenRouter(self.root, Config(), "batch", "test", "corpus1", transport)
        api.embed(["test"])
        api.embed(["test"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(api.summary()["cache_hits"], 1)
        OpenRouter(self.root, Config(), "batch", "test", "corpus2", transport).embed(["test"])
        self.assertEqual(len(calls), 2)
    def test_dimensions_checked(self):
        api = OpenRouter(self.root, Config(), "batch", "test", transport=lambda *a: {
            "data": [{"index": 0, "embedding": [1.] * 10}], "usage": {"cost": 0}})
        with self.assertRaises(APIError):
            api.embed(["test"])
    def test_zero_length_array_wire_workaround_keeps_local_validation(self):
        from pydantic import Field, ValidationError
        from raglab.core import StrictModel
        class EmptyHistory(StrictModel):
            history: list[str] = Field(max_length=0)
        calls = []
        def transport(endpoint, payload):
            calls.append(payload)
            return {"choices":[{"finish_reason":"stop","message":{"content":"{\"history\":[\"invalid\"]}"}}],"usage":{"cost":0}}
        api = OpenRouter(self.root, Config(), "batch", "test", transport=transport)
        with self.assertRaises(ValidationError):
            api.structured("No prior history", EmptyHistory)
        wire = calls[0]["response_format"]["json_schema"]["schema"]
        self.assertNotIn("maxItems", wire["properties"]["history"])
        self.assertEqual(EmptyHistory.model_json_schema()["properties"]["history"]["maxItems"], 0)
    def test_vision_route_does_not_change_embedding_or_answer_provider(self):
        import os
        from unittest.mock import patch
        calls = []
        def transport(endpoint, payload):
            calls.append(payload)
            if endpoint == "embeddings":
                return {"data": [{"index": 0, "embedding": [1.] * 4096}], "usage": {"cost": 0}}
            body = {"blocks": []} if payload["model"] == Config().vision_model else {"facets": ["Required facet"]}
            return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(body)}}], "usage": {"cost": 0}}
        with patch.dict(os.environ, {"OPENROUTER_PROVIDERS": "GeneralFixture", "OPENROUTER_VISION_PROVIDERS": "VisionFixture"}):
            api = OpenRouter(self.root, Config(), "batch", "fixture", transport=transport)
            api.embed(["Question"])
            api.structured("Read page", VisionPage, role="vision", image_url="data:image/jpeg;base64,fixture")
            api.structured("Analyze question", FacetPlan)
        self.assertEqual([p["provider"]["order"] for p in calls], [["GeneralFixture"], ["VisionFixture"], ["GeneralFixture"]])
        self.assertTrue(all(not p["provider"]["allow_fallbacks"] for p in calls))
    def test_timeout_keeps_reservation(self):
        def timeout(*args):
            raise TimeoutError("fixture timeout")
        api = OpenRouter(self.root, Config(), "batch", "test", transport=timeout)
        with self.assertRaises(TimeoutError):
            api.embed(["test"])
        rows = api.store.ledger("batch")
        self.assertGreater(rows[0]["cost"], 0)
        self.assertEqual(rows[0]["status"], "network_or_provider_error")


class EvaluationTests(unittest.TestCase):
    def test_human_ablation_report_cannot_promote_a_pilot_to_a_final_winner(self):
        from unittest.mock import patch
        from raglab.workflow import ALL_METHODS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"question_ids": ["q1", "q2"], "methods": ALL_METHODS, "split": "dev"})
            values = {"B0": 1, "B1": 2, "M1": 3, "M2": 4, "M1_no_adaptive": 2, "M1_no_terms": 2,
                      "M2_rank": 3, "M2_mmr": 3, "M2_no_dependencies": 3}
            rows = [{"question_id": qid, "question": "Fixture question", "method": method, "status": "ok",
                "group_id": qid, "category": "formula", "elapsed_seconds": 1., "estimated_uncached_seconds": 1.,
                "context": "Fixture only", "answer": {"answer": "Fixture answer", "insufficient_evidence": False},
                "metrics": {"context_facet_coverage": .5}, "usage": {"api_calls": 1, "cache_hits": 0, "paid_cost_usd": .01, "logical_cost_usd": .01}}
                for qid in ("q1", "q2") for method in ALL_METHODS]
            write_jsonl(root / "results.jsonl", rows)
            path = export_blind_review(root)
            from raglab.core import read_json
            mapping = read_json(root / "blind_mapping.json")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                review = list(csv.DictReader(stream))
            for r in review:
                r.update(correctness_completeness_0_4=values[mapping[r["review_id"]]["method"]],
                    citation_support_fraction_0_1=1, unsupported_claims=0, reviewed="true")
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(review[0]))
                writer.writeheader()
                writer.writerows(review)
            with patch("raglab.evaluation.paired_bootstrap", side_effect=lambda *a, **kw: paired_bootstrap(*a, **kw, samples=60)):
                _, _, comparisons, decision = summarize(root)
            self.assertIsNone(decision["method"])
            self.assertEqual(decision["candidate_method"], "M2")
            self.assertFalse(decision["quality_superiority_demonstrated"])
            self.assertIn(("M1", "M1_no_terms"), [(c["method"], c["baseline"]) for c in comparisons])
    def test_missing_trials_cannot_produce_a_winner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "manifest.json", {"question_ids": ["q1"], "methods": ["B0", "B1", "M1", "M2"]})
            write_jsonl(root / "results.jsonl", [{"question_id": "q1", "method": "B0", "status": "ok"}])
            with self.assertRaisesRegex(ValueError, "Complete all"):
                summarize(root, require_human=True)
    def test_empty_gold_quote_is_not_evidence(self):
        with self.assertRaises(ValueError):
            validate_gold([gold(quotes=[""])], [{"unit_id": "a", "text": "Source text"}])
    def test_overlap_cannot_multiply_evidence_credit(self):
        c = chunk("a.c000", "Validity measures intended construct.", "a")
        q = gold()
        self.assertEqual(source_coverage([c, c], q)["evidence_recall"], 1.)
        ranking = [{"chunk_id": "a.c000"}] * 10
        metrics = retrieval_metrics(ranking, {c.chunk_id: c}, [c, c], q)
        self.assertAlmostEqual(metrics["ndcg@10"], 1.)
    def test_partial_chunk_does_not_claim_full_evidence(self):
        c = chunk("a.c000", "Validity is important.", "a")
        self.assertEqual(source_coverage([c], gold())["facet_coverage"], 0.)
    def test_group_split_has_no_source_leakage(self):
        questions = [gold(f"q{i}", f"family{i//2}", f"unit{i//2}") for i in range(60)]
        split = split_questions(questions)
        self.assertEqual(sum(x["split"] == "dev" for x in split.values()), 30)
        for i in range(0, 60, 2):
            self.assertEqual(split[f"q{i}"]["split"], split[f"q{i+1}"]["split"])
    def test_impossible_split_refuses_to_break_family(self):
        with self.assertRaises(ValueError):
            split_questions([gold(f"q{i}", "same-family", "same-unit") for i in range(60)])
    def test_hallucinated_gold_quote_rejected(self):
        with self.assertRaises(ValueError):
            validate_gold([gold()], [{"unit_id": "a", "text": "Something else"}])
    def test_bootstrap_pairs_question_ids_and_groups(self):
        a = [{"question_id": str(i), "group_id": str(i//2), "score": 3.} for i in range(10)]
        b = [{**r, "score": 2.} for r in a]
        result = paired_bootstrap(a, b, "score", samples=100)
        self.assertEqual(result["ci95_low"], 1.)
        self.assertEqual(result["ci95_high"], 1.)
        self.assertEqual(result["groups"], 5)
        with self.assertRaises(ValueError):
            paired_bootstrap(a, b[:-1], "score")
    def test_blind_export_hides_method_and_preserves_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            write_jsonl(path / "results.jsonl", [{"question_id": "q1", "question": "Question", "method": "M1", "status": "ok",
                                                  "context": "Source", "answer": {"answer": "Answer"}}])
            export = export_blind_review(path)
            with export.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertNotIn("method", rows[0])
            with self.assertRaises(FileExistsError):
                export_blind_review(path)
            with self.assertRaises(ValueError):
                load_human_scores(path)
    def test_frozen_gold_hash_catches_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blob = {"questions": [], "corpus_hash": "x"}
            blob["gold_hash"] = digest(blob)
            blob["questions"] = ["changed after freeze"]
            write_json(root / "data/gold.json", blob)
            with self.assertRaises(ValueError):
                validate_study(root, Config(), "test")


class EvidenceSelectionTests(unittest.TestCase):
    def test_vision_input_preserves_paragraphs_without_copyable_private_glyphs(self):
        native = "Paragraph one.\nสถาป\uf701ตานนท์\nParagraph three."
        self.assertNotIn("Paragraph one.", vision_prompt(native))
        prompt = vision_prompt(native, include_native=True)
        self.assertIn("Paragraph one.", prompt)
        self.assertIn("Paragraph three.", prompt)
        self.assertIn("สถาป[glyph U+F701]ตานนท์", prompt)
        self.assertFalse(private_glyphs(prompt))
        copied = VisionPage.model_validate({"blocks": [{"local_id": "p", "kind": "text", "text": "สถาป[glyph U+F701]ตานนท์"}]})
        with self.assertRaisesRegex(ValueError, "glyph placeholder"):
            validate_page(copied)
    def test_native_coverage_is_a_warning_and_preserves_image_transcription(self):
        native = "A source paragraph about reliability, validity and all conditions of research. " * 3 + "Another long paragraph about sample populations and every declared variable and formula."
        full = VisionPage.model_validate({"blocks": [{"local_id": "a", "kind": "text", "text": native}]})
        partial = VisionPage.model_validate({"blocks": [{"local_id": "a", "kind": "text", "text": "A source paragraph about reliability."}]})
        self.assertEqual(native_coverage_issues(full, native), [])
        self.assertTrue(native_coverage_issues(partial, native))
        self.assertEqual(partial.blocks[0].text, "A source paragraph about reliability.")
    def test_numeric_reconciliation_flags_possible_silent_table_correction(self):
        result = VisionPage.model_validate({"blocks": [{"local_id": "table", "kind": "table", "text": "",
            "headers": ["N", "n"], "rows": [["850", "265"]]}]})
        self.assertTrue(table_numeric_issues(result, "N n\n850 365"))
        self.assertEqual(result.blocks[0].rows[0][1], "265")  # Warning never replaces a value automatically.
    def test_ingestion_does_not_overwrite_another_pages_human_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vision = {"blocks": [{"local_id": "b1", "kind": "text", "text": "Source text"}]}
            for name in ("page.jpg", "native.txt"):
                (root / name).write_text("Fixture", encoding="utf-8")
            path = root / "data/prepared/pages.jsonl"
            write_jsonl(path, [{"page_id": "p1", "image_path": "page.jpg", "normalized_path": "native.txt", "vision": None, "reviewed": False},
                              {"page_id": "p2", "image_path": "page.jpg", "normalized_path": "native.txt", "vision": vision, "reviewed": False}])
            class Client:
                transport = "fixture"
                events = []
                def structured(self, *a, **kw):
                    review_page(root, "p2", approved=True, corrected_vision=vision)
                    return VisionPage.model_validate(vision)
            vision_extract(root, Client(), limit=1)
            from raglab.core import read_jsonl
            self.assertTrue(next(p for p in read_jsonl(path) if p["page_id"] == "p2")["reviewed"])
    def test_copied_broken_font_glyphs_cannot_pass_vision_validation(self):
        page = VisionPage.model_validate({"blocks": [{"local_id": "b1", "kind": "text", "text": "เป\uf701ด"}]})
        with self.assertRaisesRegex(ValueError, "private-use"):
            validate_page(page)
    def test_controls_keep_dependencies_and_report_actual_selection_order(self):
        for method in ("M2", "M2_rank", "M2_mmr"):
            result = Retriever(fixture_index(), FixtureClient(), CharacterCounter(), Config(), method).retrieve("KR-20 variance", 600)
            ids = [c.chunk_id for c in result.chunks]
            self.assertIn("f.c000", ids)
            self.assertIn("d.c000", ids)
            self.assertEqual([r["chunk_id"] for r in result.ranking[:len(ids)]], ids)
            self.assertIn("candidate_ranking", result.trace)
    def test_support_trace_preserves_quotes_for_audit(self):
        result = Retriever(fixture_index(), FixtureClient(), CharacterCounter(), Config(), "M2").retrieve("KR-20 variance", 600)
        decisions = result.trace["quoted_support"]
        self.assertTrue(any(d["quotes"] and d["quotes_valid"] for d in decisions))
        for decision in decisions:
            for quotation in decision["quotes"]:
                self.assertIn(quotation["quote"], fixture_index().by_id[quotation["chunk_id"]].text)
    def test_cross_page_definition_link_is_preserved(self):
        external = "0123456789abcdef.p0002.definition"
        page = {"page_id": "0123456789abcdef.p0001", "document_id": "doc", "filename": "fixture.pdf", "pdf_page": 1,
            "vision": {"printed_page": "1", "blocks": [{"local_id": "formula", "kind": "formula", "text": "Equation", "latex": "r=n", "dependencies": [external]}], "issues": []}}
        validate_page(VisionPage.model_validate(page["vision"]))
        chunks, units = build_chunks([page], CharacterCounter(), Config())
        self.assertEqual(chunks[0].dependencies, [external])
        self.assertEqual(units[0]["dependencies"], [external])


if __name__ == "__main__":
    unittest.main()
