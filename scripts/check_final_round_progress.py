"""Read-only live counts for the frozen final round; makes no API requests."""
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raglab.cli import setup
from raglab.core import read_json, write_json
from raglab.database import connect
from raglab.study import budget_status
from raglab.study_v2.grading import EVALUATOR_VERSION


def main():
    root, config = setup(ROOT)
    parent = read_json(root / "data/study_v2/run_lock.json")["run_id"]
    fresh = read_json(root / "data/study_v2/fresh_baselines/active_repeat.json")["repeat_run_id"]
    result = {"checked_at": datetime.now(timezone.utc).isoformat(), "parent_run_id": parent,
              "fresh_run_id": fresh, "expected_main": 800, "human_reviewed": False}
    with connect() as db:
        for label, run, condition in [("new50_all4_200", fresh, " AND t.payload->>'split'='new50'"),
                                      ("saved_baseline450", parent, " AND t.method IN ('B0','M1','M2') AND t.payload->>'generation_source'='reused_v1'"),
                                      ("M3_original150", parent, " AND t.method='M3'"),
                                      ("excluded_original_repeat", fresh, " AND t.payload->>'split'<>'new50'"),
                                      ("legacy624", parent, " AND t.payload->>'generation_source'='reused_v1'")]:
            result[label] = {"answers": db.execute("SELECT count(*) FROM raglab.study_trials t WHERE t.run_id=%s" + condition,
                                                   (run,)).fetchone()[0],
                             "graded": db.execute("SELECT count(*) FROM raglab.study_trials t JOIN raglab.study_grades g USING(run_id,method,question_id) WHERE t.run_id=%s AND g.evaluator_version=%s" + condition,
                                                  (run, EVALUATOR_VERSION)).fetchone()[0]}
        result["new50_by_method"] = {m: n for m, n in db.execute("SELECT method,count(*) FROM raglab.study_trials WHERE run_id=%s AND payload->>'split'='new50' GROUP BY method", (fresh,)).fetchall()}
    selected = ("saved_baseline450", "M3_original150", "new50_all4_200")
    result["main_answers"] = sum(result[k]["answers"] for k in selected)
    result["main_graded"] = sum(result[k]["graded"] for k in selected)
    result["budget"] = budget_status(root, config)
    write_json(root / "outputs/study_v2/live_progress.json", result)
    import json
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
