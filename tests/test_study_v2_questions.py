from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from raglab.core import Config, digest, read_json, read_jsonl, write_json, write_jsonl
from raglab.study_v2.questions import (AUTHORING_VERSION, CHAT_TARGETS, SINGLE_TARGETS,
    build_new_jobs, build_new_questions, validate_new_dataset)
from raglab.study_types import Verdict


def fixture_corpus():
    units = []
    for doc in range(10):
        for page in range(1, 13):
            for n, kind in enumerate(("text", "formula", "table", "figure")):
                units.append({"unit_id": f"b{doc}.p{page:02}.u{n}", "document_id": f"b{doc}",
                    "filename": f"book{doc}.pdf", "pdf_page": page, "printed_page": str(page),
                    "kind": kind, "text": f"concept{doc}-{page} หมายถึงคุณสมบัติของวิธีวิจัยที่ระบุในหน้านี้ แบ่งออกเป็นสองประเภท " + "หลักฐาน "*20,
                    "dependencies": []})
    corpus = {"units": units, "chunks": []}
    corpus["corpus_hash"] = digest(corpus)
    return corpus


def original_cases(corpus):
    uid = corpus["units"][0]["unit_id"]
    return [{"question_id": f"s{n:03}-t1", "facets": [{"evidence": [{"unit_id": uid, "quotes": ["concept"]}]}]}
            for n in range(1, 151)]


class FakeClient:
    def __init__(self):
        self.calls = 0

    def structured(self, prompt, schema, **kwargs):
        self.calls += 1
        if schema is Verdict:
            return Verdict(approved=True, reason="fixture independently verified")
        match = re.search(r'(\{"job_id":.*\})\nProposal:', prompt)
        job = json.loads(match.group(1))
        evidence = [{"unit_id": u["unit_id"], "quotes": [u["text"][:25]]} for u in job["source_units"]]
        cases = []
        for n, category in enumerate(job["categories"], 1):
            question = job.get("question_blueprint", f"{job['job_id']} turn {n} question")
            facets = [{"description": "known requirement", "evidence": deepcopy(evidence)}]*(2 if category == "comparison" else 1)
            cases.append({"question": question, "reference_answer": "known source answer",
                "category": category, "grounding": "history" if category == "memory" else "unanswerable" if category == "unanswerable" else "corpus",
                "facets": [] if category in {"memory", "unanswerable"} else facets,
                "history_evidence": [{"turn_id": "t1:user", "quote": cases[0]["question"]}] if category == "memory" else [],
                "expected_behavior": "use source or explicitly missing private information"})
        value = {"cases": cases} if len(cases) == 1 else {f"turn_{n}": c for n, c in enumerate(cases, 1)}
        return schema.model_validate(value)

    def summary(self):
        return {"api_calls": self.calls, "paid_cost_usd": 0, "events": []}


class NewQuestionTests(unittest.TestCase):
    def test_planner_excludes_whole_original_and_audited_pages_and_never_reuses_new_groups(self):
        corpus = fixture_corpus()
        original = original_cases(corpus)
        audited = deepcopy(original)
        audited[0]["facets"][0]["evidence"][0]["unit_id"] = "b0.p02.u2"
        audited[0]["PDF_literal_sources"] = [{"unit_id":"pdf:b0.p03:proof:0","document_id":"b0","pdf_page":3,"text":"correct PDF text"}]
        audited[0]["reference_resolution"] = {"supporting_evidence":[{"unit_id":"b0.p04.u1","quotes":["known"]}],
            "source_references":[{"unit_id":"b0.p05.u1","pdf_page":5}]}
        audited[0]["answerability_overlay"] = {"source_references":[{"unit_id":"b0.p06.u1","pdf_page":6}]}
        jobs, plan = build_new_jobs(corpus, original, 42, audited)
        self.assertEqual(len(jobs), 40)
        self.assertEqual(sum(len(j["categories"]) for j in jobs), 50)
        self.assertEqual(Counter(j["categories"][0] for j in jobs if j["conversation_id"] is None), SINGLE_TARGETS)
        reservations = [g for j in jobs for g in j["source_groups"]]
        self.assertEqual(len(reservations), len(set(reservations)))
        self.assertEqual(len(plan["book_source_group_counts"]), 10)
        self.assertFalse(any(u["document_id"] == "b0" and u["pdf_page"] in {1, 2, 3, 4, 6}
                             for j in jobs for u in j["source_units"]))
        self.assertEqual(plan["excluded_source_groups"],5)
        self.assertEqual(jobs[28]["question_blueprint"].split()[0], "ค่าเฉลี่ยคะแนนหลังเรียนของโครงการส่วนตัว")

    def test_lock_is_required_before_authoring_client_exists(self):
        with tempfile.TemporaryDirectory() as temp, patch("raglab.study_v2.base.client_for") as create_client:
            with self.assertRaisesRegex(ValueError, "test lock"):
                build_new_questions(Path(temp), Config())
            create_client.assert_not_called()

    def test_end_to_end_offline_generation_latest_correction_resume_and_gold_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root, corpus = Path(temp), fixture_corpus()
            originals = original_cases(corpus)
            snapshot = {"questions": originals, "corpus_hash": corpus["corpus_hash"]}
            snapshot["study_hash"] = digest(snapshot)
            write_json(root / "data/corpus.json", corpus)
            write_json(root / "data/study_v1/snapshot.json", snapshot)
            write_json(root / "data/study_v2/test_lock.json", {"frozen_before_new50": True})
            write_jsonl(root / "data/study_v2/audited_original.jsonl", originals)
            client = FakeClient()
            with patch("raglab.study_v2.base.client_for", return_value=client):
                questions = build_new_questions(root, Config(), workers=1)
                calls = client.calls
                again = build_new_questions(root, Config(), workers=1)
            self.assertEqual(questions, again)
            self.assertEqual(client.calls, calls)
            self.assertEqual(len(questions), 50)
            self.assertEqual(Counter(q["category"] for q in questions if q["conversation_id"]), CHAT_TARGETS)
            correction = next(q for q in questions if q["question_id"] == "nc02-t3")
            self.assertEqual(correction["reference_answer"], "รหัสโครงการ NC02 และขนาดกลุ่มตัวอย่างล่าสุด 79 คน")
            prior = {f"t{q['turn_index']}:user": q["question"] for q in questions if q["conversation_id"] == "nc02" and q["turn_index"] < 3}
            for h in correction["history_evidence"]:
                self.assertIn(h["quote"], prior[h["turn_id"]])
            manifest = read_json(root / "data/study_v2/new_questions_manifest.json")
            self.assertEqual(manifest["authoring_version"], AUTHORING_VERSION)
            self.assertEqual(manifest["questions_hash"], digest(questions))
            self.assertEqual(read_json(root / "data/study_v1/snapshot.json"), snapshot)
            changed = deepcopy(questions)
            changed[-1]["reference_answer"] = "stale value"
            jobs, _ = build_new_jobs(corpus, originals, Config().seed, originals)
            with self.assertRaisesRegex(ValueError, "latest user facts"):
                validate_new_dataset(changed, corpus, jobs, originals, originals)
            write_json(root / "data/study_v2/test_lock.json", {"changed": True})
            with self.assertRaisesRegex(ValueError, "locked inputs changed"):
                build_new_questions(root, Config(), workers=1)


if __name__ == "__main__":
    unittest.main()
