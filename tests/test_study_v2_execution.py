from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from threading import Barrier, Event, Lock, Thread
import unittest

from raglab.study_v2.execution import bounded_parallel


class BoundedExecutionTests(unittest.TestCase):
    def test_successful_batch_never_exceeds_workers_and_completes_all(self):
        state_lock, release, initial_started = Lock(), Event(), Event()
        started, completed = [], []
        state = {"active": 0, "peak": 0}
        errors = []
        def work(job):
            with state_lock:
                started.append(job["job_id"])
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                if len(started) == 3:
                    initial_started.set()
            self.assertTrue(release.wait(5))
            with state_lock:
                completed.append(job["job_id"])
                state["active"] -= 1
        def run():
            try:
                bounded_parallel([{"job_id": i} for i in range(10)], work, workers=3)
            except BaseException as exc:
                errors.append(exc)
        with redirect_stdout(StringIO()):
            thread = Thread(target=run)
            thread.start()
            try:
                self.assertTrue(initial_started.wait(5))
                with state_lock:
                    self.assertEqual(set(started), {0, 1, 2})
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(sorted(completed), list(range(10)))
        self.assertLessEqual(state["peak"], 3)

    def test_first_validation_failure_stops_new_jobs_and_waits_active_jobs(self):
        state_lock, release, failed, stop_observed = Lock(), Event(), Event(), Event()
        barrier = Barrier(4)
        started, completed, errors = [], [], []
        def work(job):
            with state_lock:
                started.append(job["job_id"])
            barrier.wait(5)
            if job["job_id"] == 0:
                failed.set()
                raise ValueError("Malformed paid judge response after repair attempts")
            self.assertTrue(release.wait(5))
            with state_lock:
                completed.append(job["job_id"])
        def run():
            try:
                bounded_parallel([{"job_id": i} for i in range(100)], work, workers=4)
            except BaseException as exc:
                errors.append(exc)
        class StopLog(StringIO):
            def write(self, value):
                if value.startswith("Stopping after job error:"):
                    stop_observed.set()
                return super().write(value)
        with redirect_stdout(StopLog()):
            thread = Thread(target=run)
            thread.start()
            try:
                self.assertTrue(failed.wait(5))
                self.assertTrue(stop_observed.wait(5))
                self.assertTrue(thread.is_alive(), "Running peers must finish before the failure returns")
                with state_lock:
                    self.assertEqual(set(started), {0, 1, 2, 3})
            finally:
                release.set()
                thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], ValueError)
        self.assertEqual(str(errors[0]), "Malformed paid judge response after repair attempts")
        self.assertEqual(sorted(started), [0, 1, 2, 3])
        self.assertEqual(sorted(completed), [1, 2, 3])

    def test_job_iterator_is_lazy_and_api_failure_type_is_preserved(self):
        consumed = []
        class APIProblem(RuntimeError):
            pass
        failure = APIProblem("temporary provider failure")
        def jobs():
            for i in range(100):
                consumed.append(i)
                yield {"job_id": i}
        def work(job):
            raise failure
        with redirect_stdout(StringIO()), self.assertRaises(APIProblem) as caught:
            bounded_parallel(jobs(), work, workers=1)
        self.assertIs(caught.exception, failure)
        self.assertEqual(consumed, [0])

    def test_invalid_workers_and_empty_jobs(self):
        for workers in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                bounded_parallel([], lambda job: None, workers=workers)
        bounded_parallel([], lambda job: self.fail("An empty batch must not run a job"), workers=4)


if __name__ == "__main__":
    unittest.main()
