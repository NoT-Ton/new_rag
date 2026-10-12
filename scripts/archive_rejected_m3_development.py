"""Preserve a rejected pre-test M3 run; never delete original or PG records."""
from pathlib import Path
import argparse
import shutil
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json
from raglab.study_v2.base import paths, protect_original
from raglab.study_v2.experiment import all_raw

root, config = setup(Path(__file__).resolve().parents[1])
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--suffix', default='m3-rejected-global-span-wire')
parser.add_argument('--reason', default='M3 schema permitted selection of another candidate span; dev halted after validation retries. Structural per-candidate wire repair requires a fresh generation lock.')
args = parser.parse_args()
assert args.suffix and all(c.isalnum() or c == '-' for c in args.suffix)
root = root.resolve()
data, out = paths(root)
assert not (data / 'test_lock.json').exists(), 'Cannot revise after test lock'
protect_original(root)
lock = read_json(data / 'run_lock.json')
archive = data / 'development_revisions' / (lock['run_id'] + '-' + args.suffix)
archive = archive.resolve()
assert archive.is_relative_to(root) and not archive.exists()
archive.mkdir(parents=True)
rows = all_raw(lock['run_id'])
write_json(archive / 'revision_reason.json', {
    'reason': args.reason,
    'old_run_id': lock['run_id'], 'old_full_lock_hash': lock.get('lock_hash'),
    'old_raw_trials': len(rows), 'old_M3_answers': sum(r['method'] == 'M3' for r in rows),
    'heldout_opened': False, 'old_postgresql_records_retained': True,
    'no_score_or_reference_changes': True,
})

def preserve(source, destination):
    source, destination = source.resolve(), destination.resolve()
    assert source.is_relative_to(root) and destination.is_relative_to(archive)
    if source.exists():
        assert not destination.exists()
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))

for name in ('run_lock.json', 'generation_identity.json', 'source_snapshot'):
    preserve(data / name, archive / 'data' / name)
for name in ('raw_trials', 'grades', 'raw_results.jsonl', 'results.jsonl', 'main_results.jsonl',
             'checkpoint_status.json', 'pilot_status.json', 'pilot_verification.json',
             'forecast.json', 'm3_retrieval_probe.json', 'stop_legacy_grading.flag'):
    preserve(out / name, archive / 'outputs' / name)
print(archive, flush=True)
