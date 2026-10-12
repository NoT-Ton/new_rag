"""Dev-only grader checks. Saves separate diagnostics, never study answer rows."""
from copy import deepcopy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json
from raglab.study_v2.base import load_effective_cases, paths
from raglab.study_v2.experiment import ensure_lock, trial_get
from raglab.study_v2.grading import EVALUATOR_VERSION, grade_trial

root, config = setup(Path(__file__).resolve().parents[1])
lock = ensure_lock(root, config, 4)
assert not (paths(root)[0] / "test_lock.json").exists(), "Calibration is dev-only"
cases = {q["question_id"]: q for q in load_effective_cases(root)}
units = {u["unit_id"]: u for u in read_json(root / "data/corpus.json")["units"]}
checks = []
for qid in ("s046-t1", "s061-t1"):
    assert cases[qid]["split"] == "dev"
    checks.append(("observed_incomplete_or_incorrect_" + qid, cases[qid],
                   trial_get(lock["run_id"], "M2", qid), "below_complete"))
row = deepcopy(trial_get(lock["run_id"], "M3", "s001-t1"))
row["answer"] = {"answer": "ข้อมูลไม่เพียงพอ กรุณาระบุข้อมูลเพิ่มเติม", "citations": [],
                 "history_citations": [], "missing_information": ["รายละเอียด"],
                 "needs_clarification": True, "insufficient_evidence": True}
row["citation_validation_errors"] = []
checks.append(("counterfactual_unnecessary_refusal", cases["s001-t1"], row, "below_complete"))
row = deepcopy(trial_get(lock["run_id"], "M3", "c07-t3"))
row["answer"] = {"answer": "รหัสโครงการที่คุณกำหนดคือ 99999", "citations": [],
                 "history_citations": [], "missing_information": [],
                 "needs_clarification": False, "insufficient_evidence": False}
row["citation_validation_errors"] = []
checks.append(("counterfactual_wrong_user_memory", cases["c07-t3"], row, "wrong_memory"))
case = cases["s081-t1"]
row = deepcopy(trial_get(lock["run_id"], "B0", "s081-t1"))
row["answer"] = {"answer": "ยังระบุค่าเฉลี่ยคะแนนก่อนเรียนของโครงการ S081 ไม่ได้ เพราะคุณยังไม่ได้ส่งคะแนน กรุณาส่งคะแนนก่อนเรียนเพื่อคำนวณค่าเฉลี่ย", "citations": [],
                 "history_citations": [], "missing_information": ["คะแนนก่อนเรียนของโครงการ S081"],
                 "needs_clarification": True, "insufficient_evidence": True}
row["citation_validation_errors"] = []
checks.append(("counterfactual_appropriate_clarification", case, row, "complete_abstention"))
results = []
for label, case, row, expectation in checks:
    assert case["split"] == "dev"
    result = grade_trial(root, config, case, row, units)
    score = result["grade"]["correctness_completeness_0_4"]
    # A flagged unresolved judgment is safely caught; it cannot establish that
    # an incorrect answer fully fulfills the request or passes a study target.
    passed = (score == 4 and not result["needs_review"] if expectation == "complete_abstention"
              else score < 4 or result["needs_review"])
    if expectation == "wrong_memory":
        passed &= ((result["grade"]["history_accuracy"] is not None and result["grade"]["history_accuracy"] < 1)
                   or result["needs_review"])
    item = {"label": label, "question_id": case["question_id"], "expectation": expectation,
            "actual_candidate": row["answer"], "grade": result, "passed": bool(passed),
            "diagnostic_only": True, "included_in_main_results": False}
    results.append(item)
    write_json(paths(root)[1] / "calibration" / EVALUATOR_VERSION / (label + ".json"), item)
    print(label, score, "review=" + str(result["needs_review"]), "passed=" + str(passed), flush=True)
write_json(paths(root)[1] / "calibration" / EVALUATOR_VERSION / "summary.json",
           {"evaluator_version": EVALUATOR_VERSION, "passed": all(x["passed"] for x in results),
            "diagnostic_count": len(results), "not_main_answers": True})
if not all(x["passed"] for x in results):
    raise ValueError("Dev grader calibration needs repair; do not open held-out results")
