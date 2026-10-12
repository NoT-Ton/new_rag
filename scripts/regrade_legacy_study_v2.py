"""Grade only immutable reused v1 answers; never regenerate those answers."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json
from raglab.study_v2.base import load_effective_cases
from raglab.study_v2.experiment import ensure_lock, all_raw, grade_row, export_results, forecast
from raglab.study_v2.execution import bounded_parallel

root, config = setup(Path(__file__).resolve().parents[1])
lock = ensure_lock(root, config, 4)
estimate = forecast(root, config, 4)
if not estimate['within_cap'] or not estimate['enough_credit']:
    raise RuntimeError('Insufficient budget/credits; preserved all checkpoints')
cases = {q['question_id']: q for q in load_effective_cases(root)}
units = {u['unit_id']: u for u in read_json(root / 'data/corpus.json')['units']}
rows = [r for r in all_raw(lock['run_id']) if r['generation_source'] == 'reused_v1']
assert len(rows) == 624
jobs = [{'job_id': r['method'] + ':' + r['question_id'], 'row': r} for r in rows]

def work(job):
    if (root / 'outputs/study_v2/stop_legacy_grading.flag').exists():
        raise RuntimeError('Requested local checkpoint before explicit development revision')
    row = job['row']
    return grade_row(root, config, cases[row['question_id']], row, units)

try:
    bounded_parallel(jobs, work, 4)
finally:
    export_results(root, lock['run_id'])
