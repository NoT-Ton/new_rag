"""Bounded v2 batch execution that stops scheduling after the first failure."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def bounded_parallel(jobs, worker, workers=4):
    """Keep at most ``workers`` active; retain completed work and propagate errors.

    Already running jobs finish before this function raises, allowing their API
    responses/checkpoints to be saved. Unstarted jobs are never all submitted in
    advance. This helper deliberately does not convert validation failures into
    successful results or continue a paid batch after one.
    """
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    iterator = iter(jobs)
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = {}

    def submit_next():
        try:
            job = next(iterator)
        except StopIteration:
            return False
        pending[pool.submit(worker, job)] = job
        return True

    try:
        for _ in range(workers):
            if not submit_next():
                break
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            completed = [(future, pending.pop(future)) for future in done]
            # Inspect all newly completed jobs before scheduling replacements.
            # A malformed response must halt the batch just like an API error.
            for future, job in completed:
                future.result()
                label = job.get("job_id", job.get("document_id")) if isinstance(job, dict) else str(job)
                print(f"Completed {label}", flush=True)
            for _ in completed:
                if not submit_next():
                    break
    except BaseException as exc:
        for future in pending:
            future.cancel()
        print(f"Stopping after job error: {type(exc).__name__}: {exc}", flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
