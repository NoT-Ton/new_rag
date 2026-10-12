from pathlib import Path
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from types import ModuleType
import sys
import unittest
from unittest.mock import patch

import nbformat

from scripts import verify_study_v2_notebooks as tool


class NotebookVerificationTests(unittest.TestCase):
    def notebook(self, extra=""):
        return nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
            'RUN_API = False\nBUILD_FINAL_PROJECTION = False\nSTAGE = "new50"\nWORKERS = 12\n' + extra)])

    def test_gates_reject_paid_or_computed_or_duplicate_override(self):
        tool.check_gates(self.notebook(), tool.NAMES[0])
        for source in ('RUN_API = True', 'RUN_API = bool(0)', 'RUN_API = "False"',
                       'BUILD_FINAL_PROJECTION = True', 'STAGE = "old150"', 'WORKERS = 4'):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'expected exactly one literal'):
                tool.check_gates(self.notebook(source), tool.NAMES[0])

    def test_current_notebooks_have_all_required_offline_defaults(self):
        root = Path(__file__).resolve().parents[1]
        for name in tool.NAMES:
            tool.check_gates(nbformat.read(root / 'notebooks/study_v2' / name, as_version=4), name)

    def test_prerequisites_reject_failed_or_other_run_report_verification(self):
        from raglab.core import write_json
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / 'outputs/study_v2'
            manifest = {'parent_run_id': 'parent', 'repeat_run_id': 'fresh', 'evaluator_version': 'grader',
                        'source_inputs': {}, 'files': {}}
            write_json(output / 'final_projection/manifest.json', manifest)
            write_json(output / 'final_projection/verification.json',
                       {**manifest, 'status': 'passed', 'external_api_calls': 0,
                        'projection_manifest_sha256': tool.sha(output / 'final_projection/manifest.json')})
            for name in tool.REPORT_INPUTS:
                path = output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{}', encoding='utf-8')
            write_json(root / 'config.json', {})
            write_json(output / 'final_projection_metadata.json', manifest)
            write_json(output / 'recommendation.json', {'complete': True, 'dataset_provenance_verified': True,
                'main_answers': 800, 'control_answers': 242, 'current_generation_run_id': 'parent',
                'fresh_generation_run_id': 'fresh', 'evaluator_version': 'grader'})
            proof = {'status': 'passed', 'external_api_calls': 0, 'api_ledger_unchanged': True,
                     'summary_means_costs_and_timings_match': True, 'main_answers': 800, 'control_answers': 242,
                     'total_answers': 1042, 'questions': 200, 'current_generation_run_id': 'parent',
                     'fresh_generation_run_id': 'fresh'}
            for name in tool.NAMES:
                notebook = self.notebook()
                for directory in (root / 'notebooks/study_v2', output / 'notebooks'):
                    directory.mkdir(parents=True, exist_ok=True)
                    nbformat.write(notebook, directory / name)
            projected = {'results.jsonl': [{}] * 1042, 'main_results.jsonl': [{}] * 800}
            with patch('scripts.study_v2_final_projection.load', return_value=(manifest, projected)):
                write_json(output / 'report_verification.json', proof)
                tool.prerequisites(root)
                for change in ({'status': 'failed'}, {'fresh_generation_run_id': 'another-fresh-run'},
                               {'control_answers': 174}):
                    write_json(output / 'report_verification.json', {**proof, **change})
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'passed final report verification'):
                        tool.prerequisites(root)

    def test_guard_blocks_api_subprocess_and_uses_existing_report(self):
        class FakeRouter:
            def _request(self, *args, **kwargs):
                raise AssertionError('Transport was reached')
        fake_api = ModuleType('raglab.api')
        fake_api.OpenRouter = FakeRouter
        fake_report = ModuleType('raglab.study_v2.report')
        fake_report.summarize = lambda *args, **kwargs: self.fail('Report was recomputed')
        fake_process = ModuleType('subprocess')
        fake_process.run = lambda *args, **kwargs: self.fail('Subprocess was launched')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            saved = {'complete': True, 'main_answers': 800, 'control_answers': 242}
            from raglab.core import write_json
            report_path = root / 'outputs/study_v2/recommendation.json'
            write_json(report_path, saved)
            write_json(root / 'outputs/study_v2/final_projection/manifest.json',
                       {'main_count': 800, 'saved_main_count': 450, 'parent_m3_main_count': 150,
                        'fresh_main_count': 200, 'selected_trial_count': 1042,
                        'fresh_new50_stage': {'expected': 200, 'raw': 200, 'graded': 200, 'complete': True}})
            before = report_path.read_bytes()
            namespace = {}
            with patch.dict(sys.modules, {'raglab.api': fake_api, 'raglab.study_v2.report': fake_report,
                                          'subprocess': fake_process}), \
                 patch('raglab.api', fake_api, create=True), patch('raglab.study_v2.report', fake_report, create=True), \
                 redirect_stdout(StringIO()) as captured:
                exec(tool.guard_code(root), namespace)
                with self.assertRaisesRegex(RuntimeError, 'forbids API/subprocess'):
                    FakeRouter()._request('endpoint', {})
                with self.assertRaisesRegex(RuntimeError, 'forbids API/subprocess'):
                    fake_process.run(['would-launch-paid-runner'])
                self.assertEqual(fake_report.summarize(root, require_complete=False), saved)
                with self.assertRaisesRegex(ValueError, 'Report root changed'):
                    fake_report.summarize(root / 'another-root')
                self.assertIn('800 = คำตอบเดิม B0/M1/M2 450', captured.getvalue())
                self.assertIn('200 ประเมินแล้ว จาก 200 ; complete = True', captured.getvalue())
            self.assertEqual(report_path.read_bytes(), before)

    def test_structural_pass_requires_identical_hash_bound_disclosure(self):
        from raglab.core import write_json
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            output = root / 'outputs/study_v2'
            audit = output / 'independent_grade_cache_discrepancy_audit.json'
            write_json(audit, {'original_cached_strings_lost': True})
            rounds = [{'run_id': 'parent', 'method': 'B0', 'question_id': 'old', 'cache_key': 'k1'},
                      {'run_id': 'parent', 'method': 'M3_no_rerank', 'question_id': 'old', 'cache_key': 'k2'}]
            limits = {'status': 'real_historical_raw_cache_provenance_loss',
                      'audit_path': audit.relative_to(root).as_posix(), 'audit_sha256': tool.sha(audit),
                      'affected_round_count': 2, 'affected_trial_count': 2, 'affected_main_trial_count': 1,
                      'affected_control_trial_count': 1, 'affected_unique_cache_keys': 2,
                      'raw_API_string_reconstruction_complete': False,
                      'saved_grades_scores_medians_and_flags_unchanged': True,
                      'all_other_frozen_grade_checks_enforced': True, 'no_cache_or_grade_writes': True,
                      'rounds': rounds}
            source = output / 'final_projection/grade_cache_provenance_limitations.json'
            mirror = output / 'grade_cache_provenance_limitations.json'
            write_json(source, limits)
            write_json(mirror, limits)
            write_json(output / 'provenance_limitations.json', {'grader_cache_provenance_limitations': limits})
            proof = {'status': 'passed_structural_with_provenance_limitations',
                     'exact_grade_cache_provenance_complete': False, 'grade_cache_provenance_limitations': limits,
                     'grade_cache_limitation_file_sha256': tool.sha(source)}
            decision = {'exact_grade_cache_provenance_complete': False, 'grade_cache_provenance_limitations': limits}
            self.assertEqual(len(tool.check_limitations(root, proof, decision, deepcopy(decision))), 4)
            for override in ({'exact_grade_cache_provenance_complete': True}, {'grade_cache_provenance_limitations': {}}):
                with self.subTest(override=override), self.assertRaisesRegex(ValueError, 'limitations are missing or differ'):
                    tool.check_limitations(root, proof, {**decision, **override}, decision)
            with self.assertRaisesRegex(ValueError, 'Unqualified pass contradicts'):
                tool.check_limitations(root, {**proof, 'status': 'passed'}, decision, decision)
            write_json(mirror, {**limits, 'affected_round_count': 0})
            with self.assertRaisesRegex(ValueError, 'displayed report provenance differs'):
                tool.check_limitations(root, proof, decision, decision)
            write_json(mirror, limits)
            write_json(audit, {'original_cached_strings_lost': False})
            with self.assertRaisesRegex(ValueError, 'independent audit hash'):
                tool.check_limitations(root, proof, decision, decision)

    def test_m3_loss_binding_counts_only_its_actual_controls(self):
        from raglab.core import write_json
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            output = root / 'outputs/study_v2'
            audit = output / 'independent_m3_cache_discrepancy_audit.json'
            write_json(audit, {'audited_original_rerank_strings_unavailable': True})
            batches = [{'run_id': 'parent', 'method': 'M3_no_history', 'question_id': 'q' + str(i % 2),
                        'cache_key': 'k' + str(i % 9)} for i in range(15)]
            limits = {'status': 'real_historical_raw_rerank_cache_provenance_loss',
                      'audit_path': audit.relative_to(root).as_posix(), 'audit_sha256': tool.sha(audit),
                      'affected_batch_count': 15, 'affected_trial_count': 2, 'affected_main_trial_count': 0,
                      'affected_control_trial_count': 2, 'affected_unique_cache_keys': 9,
                      'raw_API_string_reconstruction_complete': False,
                      'saved_judgments_rankings_answers_and_scores_unchanged': True,
                      'all_other_frozen_M3_checks_enforced': True, 'no_cache_or_answer_or_grade_writes': True,
                      'batches': batches}
            source = output / 'final_projection/m3_cache_provenance_limitations.json'
            write_json(source, limits)
            write_json(output / 'm3_cache_provenance_limitations.json', limits)
            write_json(output / 'provenance_limitations.json', {'m3_cache_provenance_limitations': limits})
            proof = {'status': 'passed_structural_with_provenance_limitations',
                     'exact_m3_cache_provenance_complete': False, 'm3_cache_provenance_limitations': limits,
                     'm3_cache_limitation_file_sha256': tool.sha(source)}
            decision = {'exact_m3_cache_provenance_complete': False, 'm3_cache_provenance_limitations': limits}
            self.assertEqual(len(tool.check_m3_limitations(root, proof, decision, decision)), 4)
            with self.assertRaisesRegex(ValueError, 'limitations are missing or differ'):
                tool.check_m3_limitations(root, proof, {**decision, 'exact_m3_cache_provenance_complete': True}, decision)
            for change in ({'affected_main_trial_count': 1}, {'affected_unique_cache_keys': 15}):
                modified = {**limits, **change}
                modified_proof = {**proof, 'm3_cache_provenance_limitations': modified}
                modified_decision = {**decision, 'm3_cache_provenance_limitations': modified}
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'counts do not match'):
                    tool.check_m3_limitations(root, modified_proof, modified_decision, modified_decision)
            write_json(audit, {'audited_original_rerank_strings_unavailable': False})
            with self.assertRaisesRegex(ValueError, 'independent audit hash'):
                tool.check_m3_limitations(root, proof, decision, decision)


if __name__ == '__main__':
    unittest.main()
