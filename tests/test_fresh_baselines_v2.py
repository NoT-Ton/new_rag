from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from raglab.core import Config, digest, read_json, write_json, write_jsonl
from raglab.study_v2.grading import EVALUATOR_VERSION
from scripts import run_fresh_baselines_v2 as fresh


def fixture(root):
    config = Config(max_batch_usd=30)
    cases = []
    for i in range(200):
        cases.append({"question_id": f"q{i:03}", "question": f"actual question{i}",
                      "reference_answer": f"reference{i}", "category": "unanswerable",
                      "grounding": "unanswerable", "conversation_id": "", "turn_index": 1,
                      "split": "dev" if i < 30 else "test" if i < 150 else "new50",
                      "group_id": f"g{i}", "facets": [], "history_evidence": []})
    corpus = {"corpus_hash": "frozen-corpus", "units": [], "chunks": []}
    write_json(root / "data/corpus.json", corpus)
    original = {"corpus_hash": corpus["corpus_hash"], "questions": cases[:150]}
    original["study_hash"] = digest(original)
    write_json(root / "data/study_v1/snapshot.json", original)
    write_json(root / "data/study_v1/run_lock.json", {"run_id": "legacy-run"})
    write_jsonl(root / "data/study_v2/new_questions.jsonl", cases[150:])
    code = root / "raglab/frozen.py"
    code.parent.mkdir(parents=True, exist_ok=True)
    code.write_text("frozen method source", encoding="utf-8")
    copy = root / "data/study_v2/source_snapshot/raglab/frozen.py"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(code.read_text(encoding="utf-8"), encoding="utf-8")
    controller = root / fresh.CONTROLLER_PATH
    controller.parent.mkdir(parents=True, exist_ok=True)
    controller.write_text(Path(fresh.__file__).read_text(encoding="utf-8"), encoding="utf-8")
    lock = {"run_id": "parent-run", "config": asdict(config), "workers": 4,
            "providers": {k: "" for k in fresh.PROVIDER_KEYS},
            "source_hashes": {"raglab/frozen.py": digest(code.read_text(encoding="utf-8"))},
            "audited_original_hash": digest(cases[:150])}
    write_json(root / "data/study_v2/run_lock.json", lock)
    write_json(root / "data/study_v2/test_lock.json", lock)
    write_json(root / "data/study_v2/protected_original.json",
               {"data/corpus.json": digest((root / "data/corpus.json").read_bytes().hex())})
    snapshot = {"run_id": lock["run_id"], "corpus_hash": corpus["corpus_hash"], "questions": cases}
    snapshot["study_hash"] = digest(snapshot)
    write_json(root / "data/study_v2/snapshot.json", snapshot)
    return config, cases


def raw_row(case, method, manifest):
    answer = {"answer": "fresh actual model output", "citations": [], "history_citations": [],
              "missing_information": [], "needs_clarification": False, "insufficient_evidence": True}
    return {"question": case["question"], "question_id": case["question_id"],
            "method": method, "split": case["split"], "case_hash": digest(case), "answer": answer,
            "answer_hash": digest(answer), "context": "", "context_ids": [], "ranking": [],
            "history_before": [], "history_visible": [], "memory": [],
            "run_id": manifest["repeat_run_id"], "repeat_run_id": manifest["repeat_run_id"],
            "parent_run_id": manifest["parent_run_id"], "generation_protocol_hash": digest(manifest),
            "generation_source": "fresh_baseline_repeat",
            "answer_namespace": fresh.VERSION + ":" + fresh.api_namespace(manifest["repeat_run_id"], method)}


def grade_record(row, case):
    payload = {"grade": {"correctness_completeness_0_4": 2}, "judge_usage": {}, "rounds": [],
               "needs_review": True, "reason": "unchanged raw judgment", "evaluator_version": EVALUATOR_VERSION,
               "answer_hash": digest(row["answer"]), "case_hash": digest(case)}
    return {"payload": payload,
            "answer_hash": digest({k: row[k] for k in ("answer", "context", "history_visible", "memory", "question")}),
            "gold_hash": digest(case)}


class FreshProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {k: "" for k in fresh.PROVIDER_KEYS})
        self.env.start()
        self.config, self.cases = fixture(self.root)
    def tearDown(self):
        self.env.stop()
        self.temp.cleanup()
    def prepare(self):
        return fresh.prepare(self.root, self.config)
    def test_protocol_is_frozen_and_namespaces_do_not_reuse_other_methods(self):
        with patch.object(fresh, 'credits', side_effect=AssertionError('no API in prepare')):
            manifest, cases = self.prepare()
            again, _ = self.prepare()
        self.assertEqual(manifest, again)
        self.assertEqual(len(cases), 200)
        self.assertEqual(len(manifest['schedule']), 650)
        self.assertEqual(manifest['parent_workers'], 4)
        self.assertEqual(manifest['execution_workers'], 12)
        self.assertEqual(manifest['workers'], 12)
        self.assertEqual(manifest['maximum_execution_workers'], 12)
        self.assertEqual(CounterMethods(manifest['schedule']), {'B0': 200, 'M1': 200, 'M2': 200, 'M3': 50})
        ns = [fresh.api_namespace(manifest['repeat_run_id'], m) for m in fresh.METHODS]
        self.assertEqual(len(ns), len(set(ns)))
        self.assertTrue(all(manifest['parent_run_id'] not in n for n in ns))
        data, out = fresh.repeat_paths(self.root, manifest['repeat_run_id'])
        self.assertEqual(read_json(data / 'manifest.json'), manifest)
        self.assertFalse(read_json(out / 'manifest.json')['complete'])
        self.assertTrue((data / 'source_snapshot' / fresh.CONTROLLER_PATH).exists())
    def test_execution_workers_are_bounded_and_frozen_independently_of_parent(self):
        for invalid in (0, -1, 13, True, 1.5, '12'):
            with self.subTest(workers=invalid):
                with self.assertRaisesRegex(ValueError, 'integer from 1 through 12'):
                    fresh.manifest_for(self.root, self.config, invalid)
        manifest, _ = fresh.prepare(self.root, self.config, 12)
        self.assertEqual(manifest['parent_workers'], 4)
        self.assertEqual(read_json(self.root/'data/study_v2/run_lock.json')['workers'], 4)
        with self.assertRaisesRegex(ValueError, 'changed after freeze'):
            fresh.prepare(self.root, self.config, 4)
    def test_controller_or_frozen_parent_change_cannot_silently_start_new_repeat(self):
        self.prepare()
        controller = self.root / fresh.CONTROLLER_PATH
        controller.write_text(controller.read_text(encoding='utf-8') + '\n# changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'changed after freeze'):
            self.prepare()
        parent = self.root / 'raglab/frozen.py'
        parent.write_text('different method', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Parent frozen source changed'):
            fresh.validate_parent(self.root, self.config)
    def test_unfrozen_new50_or_provider_change_is_rejected(self):
        (self.root / 'data/study_v2/snapshot.json').unlink()
        with self.assertRaises((ValueError, FileNotFoundError, KeyError)):
            self.prepare()
        with patch.dict(os.environ, {'OPENROUTER_ANSWER_PROVIDERS': 'another provider'}):
            with self.assertRaisesRegex(ValueError, 'routing changed'):
                fresh.validate_parent(self.root, self.config)
    def test_foreign_parent_answer_and_answer_change_are_not_fresh_checkpoints(self):
        manifest, cases = self.prepare()
        row = raw_row(cases[0], 'B0', manifest)
        fresh.validate_raw(row, cases[0], 'B0', manifest)
        foreign = deepcopy(row)
        foreign['run_id'] = manifest['parent_run_id']
        foreign['generation_source'] = 'reused_v1'
        with self.assertRaisesRegex(ValueError, 'another run'):
            fresh.validate_raw(foreign, cases[0], 'B0', manifest)
        row['answer']['answer'] = 'changed after saved'
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            fresh.validate_raw(row, cases[0], 'B0', manifest)
    def test_resume_uses_only_fresh_run_and_skips_all_generation_calls(self):
        manifest, cases = self.prepare()
        requests = []
        def get(run, method=None, qid=None):
            requests.append((run, method, qid))
            case = next(q for q in cases if q['question_id'] == qid)
            return raw_row(case, method, manifest)
        graded = []
        state = {'stage_counts': {'old150': {'complete': True}}, 'complete': False}
        with ExitStack() as stack, redirect_stdout(io.StringIO()):
            stack.enter_context(patch.object(fresh, 'get_raw', side_effect=get))
            stack.enter_context(patch.object(fresh, 'load_index', return_value=SimpleNamespace(by_id={})))
            stack.enter_context(patch.object(fresh, 'TokenCounter', return_value=None))
            stack.enter_context(patch.object(fresh, 'client_for', side_effect=AssertionError('must not regenerate checkpoint')))
            stack.enter_context(patch.object(fresh, 'grade_saved', side_effect=lambda *a: (graded.append(a[4]) or {'grade': {'correctness_completeness_0_4': 2}, 'needs_review': True})))
            stack.enter_context(patch.object(fresh, 'bounded_parallel', side_effect=lambda jobs, fn, workers: [fn(j) for j in jobs]))
            stack.enter_context(patch.object(fresh, 'export_results', return_value=([], [], state)))
            fresh.run_stage(self.root, self.config, manifest, cases, 'old150')
        self.assertEqual(len(requests), 450)
        self.assertEqual(len(graded), 450)
        self.assertTrue(all(run == manifest['repeat_run_id'] for run, _, _ in requests))
    def test_grade_hash_mismatch_rejects_before_any_judge_call(self):
        manifest, cases = self.prepare()
        row = raw_row(cases[0], 'B0', manifest)
        wrong = grade_record(row, cases[0])
        wrong['answer_hash'] = 'old-answer'
        with patch.object(fresh, 'get_grade', return_value=wrong), patch.object(fresh, 'grade_trial', side_effect=AssertionError('no paid judge')):
            with self.assertRaisesRegex(ValueError, 'changed beneath'):
                fresh.grade_saved(self.root, self.config, manifest, cases[0], row, {})
    def test_fresh_response_is_saved_before_judge_failure_and_legacy_is_only_metadata(self):
        manifest, cases = self.prepare()
        saved, called, namespace_calls = [], [], []
        legacy = {'method': 'B0', 'question_id': cases[0]['question_id'],
                  'answer': {'answer':'LEGACY ANSWER MUST NOT BE RETURNED'},
                  'ai_grade': {'correctness_completeness_0_4':4}}
        def client(root, config, phase, namespace):
            namespace_calls.append((phase, namespace))
            return SimpleNamespace(namespace=namespace)
        class Runner:
            def __init__(inner, index, client, counter, config, run_id, **kwargs):
                self.assertEqual(run_id, manifest['repeat_run_id'])
            def ask(inner, cid, question, method, **kwargs):
                called.append((cid,question,method,kwargs))
                self.assertEqual(question, cases[0]['question'])
                self.assertEqual(kwargs, {'turn_index':1})
                row = raw_row(cases[0], method, manifest)
                row['usage'] = {'paid_cost_usd':.01}
                return row
        with ExitStack() as stack, redirect_stdout(io.StringIO()):
            stack.enter_context(patch.object(fresh, 'get_raw', return_value=None))
            stack.enter_context(patch.object(fresh, 'load_index', return_value=SimpleNamespace(by_id={})))
            stack.enter_context(patch.object(fresh, 'TokenCounter', return_value=None))
            stack.enter_context(patch.object(fresh, 'client_for', side_effect=client))
            stack.enter_context(patch.object(fresh, 'Runner', Runner))
            stack.enter_context(patch.object(fresh, 'read_jsonl', return_value=[legacy]))
            stack.enter_context(patch.object(fresh, 'save_raw', side_effect=lambda root,m,row: saved.append(row)))
            stack.enter_context(patch.object(fresh, 'grade_saved', side_effect=RuntimeError('judge checkpoint failure')))
            stack.enter_context(patch.object(fresh, 'bounded_parallel', side_effect=lambda jobs,fn,w: [fn(j) for j in jobs]))
            export = stack.enter_context(patch.object(fresh, 'export_results', return_value=([],[],{})))
            with self.assertRaisesRegex(RuntimeError, 'judge checkpoint failure'):
                fresh.run_stage(self.root, self.config, manifest, cases, 'old150')
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]['answer']['answer'], 'fresh actual model output')
        self.assertEqual(len(called), 1)
        self.assertEqual(namespace_calls[0], ('v2_answer', fresh.api_namespace(manifest['repeat_run_id'], saved[0]['method'])))
        self.assertEqual(export.call_count, 1)
    def test_budget_checkpoint_prevents_model_stage(self):
        with patch.object(fresh, 'setup', return_value=(self.root,self.config)), \
             patch('sys.argv',['run_fresh_baselines_v2.py','old150']), \
             patch('raglab.study_v2.experiment.initialize'), \
             patch.object(fresh,'preflight',return_value={'within_cap':False,'enough_credit':True}), \
             patch.object(fresh,'run_stage',side_effect=AssertionError('no model calls past budget gate')), \
             redirect_stdout(io.StringIO()):
            fresh.main()
        manifest, _ = self.prepare()
        _,out=fresh.repeat_paths(self.root,manifest['repeat_run_id'])
        self.assertEqual(read_json(out/'status.json')['status'],'budget_or_credit_checkpoint')
    def test_complete_manifest_requires_exact650_raw_and_current_grades(self):
        manifest, cases = self.prepare()
        parent_output = self.root/'outputs/study_v2/raw_trials/B0/q000.json'
        write_json(parent_output, {'answer':'protected parent answer'})
        pairs = fresh.scheduled_cases(cases, 'all')
        raw = [raw_row(q, m, manifest) for q, m in pairs]
        grades = {(m, q['question_id']): grade_record(r, q) for (q, m), r in zip(pairs, raw)}
        key = next(iter(grades))
        missing = grades.pop(key)
        with patch.object(fresh, 'get_raw', return_value=raw), patch.object(fresh, 'get_grades', return_value=grades):
            _, _, state = fresh.export_results(self.root, manifest, cases)
            self.assertFalse(state['complete'])
            grades[key] = missing
            _, _, state = fresh.export_results(self.root, manifest, cases)
        self.assertTrue(state['complete'])
        self.assertEqual((state['raw_count'], state['graded_count']), (650, 650))
        self.assertEqual(state['stage_counts']['old150']['graded'], 450)
        self.assertEqual(state['stage_counts']['new50']['graded'], 200)
        data, out = fresh.repeat_paths(self.root, manifest['repeat_run_id'])
        self.assertNotIn('complete', read_json(data / 'manifest.json'))
        self.assertTrue(read_json(out / 'manifest.json')['complete'])
        self.assertEqual(read_json(out / 'raw_trials/B0/q000.json')['answer'], raw[0]['answer'])
        self.assertEqual(read_json(parent_output), {'answer':'protected parent answer'})
    def test_forecast_includes_parent_pending_and_retained_legacy_work(self):
        manifest, _ = self.prepare()
        pilot = {'generation_mean_usd': {m: .001 for m in fresh.METHODS}, 'grade_mean_usd': .002}
        parent = [{'method':'B0','question_id':'q000','generation_source':'reused_v1','split':'dev'}]
        estimate = fresh.estimate_remaining(manifest, [], {}, parent, {}, pilot)
        self.assertAlmostEqual(estimate['fresh_generation_usd'], .650)
        self.assertAlmostEqual(estimate['fresh_grading_usd'], 1.300)
        self.assertAlmostEqual(estimate['parent_remaining_m3_original_generation_usd'], .150)
        self.assertEqual(estimate['conservative_legacy_pending_grades'], 1)
        self.assertGreater(estimate['remaining_with_50pct_buffer_usd'], estimate['estimated_remaining_usd'])
        with self.assertRaisesRegex(ValueError, 'Unexpected fresh checkpoints'):
            fresh.estimate_remaining(manifest, [], {('foreign','qid'):{}}, [], {}, pilot)


def CounterMethods(schedule):
    from collections import Counter
    return dict(Counter(s['method'] for s in schedule))


if __name__ == '__main__':
    unittest.main()
