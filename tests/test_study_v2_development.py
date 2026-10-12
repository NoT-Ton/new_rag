from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from raglab.core import digest, write_json
from raglab.study_v2.experiment import GENERATION_LOCK_FILES, validate_development_origin


class DevelopmentRevisionTests(unittest.TestCase):
    def fixture(self, root):
        initial = {"version": "v2", "original_study_hash": "original", "audited_original_hash": "gold",
                   "config": {"answer_model": "same", "temperature": 0}, "workers": 4,
                   "providers": {"answer": "same"}, "history_tokens": 2048,
                   "m3_rerank_workers": 2, "m3_batch_size": 5, "m3_candidates": 50,
                   "source_hashes": {name: digest(name) for name in GENERATION_LOCK_FILES}}
        initial["source_hashes"]["raglab/study_v2/grading.py"] = "grader-old"
        initial["run_id"] = digest(initial)[:20]
        name = "data/study_v2/development_revisions/before-grader/run_lock.json"
        write_json(root / name, initial)
        current = deepcopy(initial)
        current["source_hashes"]["raglab/study_v2/grading.py"] = "grader-new"
        current["development_origin"] = {"version": "pretest-generation-preserving-revision-v1",
            "initial_lock_path": name, "initial_lock_hash": digest(initial), "run_id": initial["run_id"]}
        return current, initial

    def test_grader_revision_retains_answers_without_changing_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            current, initial = self.fixture(root)
            self.assertEqual(validate_development_origin(root, current), initial["run_id"])
            for field in ("config", "providers", "audited_original_hash"):
                bad = deepcopy(current)
                bad[field] = {"changed": True} if isinstance(bad[field], dict) else "changed"
                with self.assertRaisesRegex(ValueError, "generation protocol"):
                    validate_development_origin(root, bad)
            bad = deepcopy(current)
            bad["source_hashes"]["raglab/study_v2/m3.py"] = "changed"
            with self.assertRaisesRegex(ValueError, "generation source"):
                validate_development_origin(root, bad)

    def test_changed_origin_and_path_outside_revision_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            current, initial = self.fixture(root)
            path = root / current["development_origin"]["initial_lock_path"]
            changed = deepcopy(initial)
            changed["config"] = {"answer_model": "changed"}
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "origin changed"):
                validate_development_origin(root, current)
            current["development_origin"]["initial_lock_path"] = "data/outside.json"
            with self.assertRaisesRegex(ValueError, "archived local lock"):
                validate_development_origin(root, current)


if __name__ == "__main__":
    unittest.main()
