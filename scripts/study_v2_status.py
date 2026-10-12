"""Read-only progress and cumulative budget; never starts API requests."""
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json
from raglab.database import connect
from raglab.study import budget_status
from raglab.study_v2.grading import EVALUATOR_VERSION

root, config = setup(Path(__file__).resolve().parents[1])
lock = read_json(root / "data/study_v2/run_lock.json")
with connect() as db:
    answers = dict(db.execute("SELECT method,count(*) FROM raglab.study_trials WHERE run_id=%s GROUP BY method ORDER BY method", (lock["run_id"],)).fetchall())
    grades = dict(db.execute("SELECT method,count(*) FROM raglab.study_grades WHERE run_id=%s AND evaluator_version=%s GROUP BY method ORDER BY method", (lock["run_id"], EVALUATOR_VERSION)).fetchall())
    pending = db.execute("SELECT phase,count(*) FROM raglab.calls WHERE batch='preparation-v1' AND status='reserved' GROUP BY phase ORDER BY phase").fetchall()
print(json.dumps({"run_id": lock["run_id"], "answers": answers, "grades": grades, "main_answers": sum(answers.get(m,0) for m in ("B0","M1","M2","M3")), "total_answers":sum(answers.values()), "total_grades":sum(grades.values()), "reserved_calls_by_phase":pending, "budget":budget_status(root,config)},ensure_ascii=False))
