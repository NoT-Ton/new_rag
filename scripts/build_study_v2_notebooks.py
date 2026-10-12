"""Create separate, safe-default v2 notebooks without changing v1 artifacts."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''from pathlib import Path
import sys, os, json
ROOT = Path.cwd().resolve()
if not (ROOT / "config.json").exists():
    ROOT = next(p for p in ROOT.parents if (p / "config.json").exists())
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from raglab.cli import setup
from raglab.core import read_json, read_jsonl
from raglab.study_v2.base import paths, load_snapshot, load_effective_cases
ROOT, config = setup(ROOT)
DATA, OUTPUT = paths(ROOT)
import pandas as pd
from IPython.display import display, Markdown, Image
RUN_API = False  # ค่าเริ่มต้นอ่านผลที่บันทึกไว้ ไม่มีการเรียก API
print("Study v2; budget cap:", config.max_batch_usd, "USD; answer model:", config.answer_model)
'''


def notebook(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Thai RAG Lab", "language": "python", "name": "thai-rag-lab"},
                   "language_info": {"name": "python", "version": "3.12"}}
    nb.cells = [nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text) for kind, text in cells]
    nbf.validate(nb)
    return nb


def build():
    files = {
        "02_review_gold_v2.ipynb": [
            ("md", "# Study v2: ตรวจเฉลยเดิมและคำถามเพิ่ม\nเก็บ snapshot เดิมแยกไว้ เพิ่ม 50 คำถามเป็นชุด new50 เฉลยแก้ไขเป็น overlay พร้อมหลักฐานและเหตุผล ไม่แก้คำถามหรือคำตอบจริงจาก v1"),
            ("code", SETUP),
            ("code", '''questions = load_effective_cases(ROOT)
print("Questions available:", len(questions))
if questions:
    display(pd.crosstab(pd.Series([q['category'] for q in questions], name='category'), pd.Series([q['split'] for q in questions], name='split')))
if (DATA / "snapshot.json").exists():
    snapshot = load_snapshot(ROOT)
    print("Locked study hash:", snapshot['study_hash'])
    print("Expected main:", len(snapshot['questions']) * 4, "; controls:", len(snapshot.get('control_schedule', [])))'''),
            ("md", "## ดูครั้งละ 5 ข้อ\nประวัติ เฉลยอ้างอิง และผล audit แยกจากคำตอบของแต่ละวิธี คะแนนสูงขึ้นหลังแก้เฉลยไม่ถือเป็นผลของ M3"),
            ("code", '''START = 0
for q in questions[START:START+5]:
    display(Markdown(f"### {q['question_id']} / {q['split']} / {q['category']}\\n{q['question']}\\n\\n**เฉลย v2:** {q['reference_answer']}"))
    display({'original_category': q['category'], 'effective_grounding': q['grounding'], 'original_expected_behavior': q.get('expected_behavior'), 'effective_expected_behavior': q.get('effective_expected_behavior', q.get('expected_behavior')), 'history_evidence': q.get('history_evidence'), 'facets': q.get('facets'), 'reference_audit': q.get('reference_audit'), 'answerability_overlay': q.get('answerability_overlay'), 'reference_scope_confirmation': q.get('reference_scope_confirmation')})'''),
            ("code", '''for path in [DATA / "audit_manifest.json", OUTPUT / "audit_manifest.json", OUTPUT / "checkpoint_status.json", OUTPUT / "forecast.json"]:
    if path.exists():
        display(read_json(path))''')],
        "03_run_experiments_v2.ipynb": [
            ("md", "# Study v2: คำตอบจริงและการประเมินใหม่\nคำตอบหลัก800ใช้ saved450 B0/M1/M2จาก150คำถามเดิม + parent M3เดิม150 + freshใหม่50ทั้ง4วิธี200 คะแนนเดิม/current AIของsaved450เป็นคำตอบเดียวกัน พร้อมcontrols174เดิมและM3controls68 ไม่เลือกคำตอบตามคะแนน ไม่รันคำถามเดิม450ซ้ำ"),
            ("code", SETUP),
            ("md", "## Runner และ stage\nRUN_API=False อ่านผลที่มีอยู่ ตั้ง Trueเฉพาะเมื่อต้องการเรียก API โดย fresh runnerตรวจ frozen200/config/sourceและงบรวม Notebookเรียกเฉพาะ new50 เท่านั้น ไม่แก้ parent rows; parent M3และ controlsดำเนินผ่าน scripts/run_study_v2.pyตาม test lockเดิม เมื่อครบสร้าง final projectionด้วยคำสั่ง offlineด้านล่าง\nParent4 workersและ fresh12 workersบันทึกแยกใน manifest ประวัติแต่ละวิธี/บทสนทนายังคงเรียงตามเทิร์น M3rerank2คำขอต่อคำถามเหมือนเดิม เวลาอาจได้รับผลจากloadต่างกัน จึงไม่อ้างผู้ชนะด้านความเร็วระหว่าง concurrencyที่ต่างกัน"),
            ("code", '''import subprocess
STAGE = "new50"
WORKERS = 12  # fresh execution workers; parent generation lockยังคง4
if RUN_API:
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_fresh_baselines_v2.py'), STAGE, '--workers', str(WORKERS)], cwd=ROOT, check=True)
projection_path = OUTPUT / 'final_projection/manifest.json'
results = read_jsonl(OUTPUT / 'final_projection/results.jsonl') if projection_path.exists() else []
if not results:
    print('Final projectionยังไม่พร้อม ดู parent และ fresh checkpoints แยกกัน คำตอบเดิม450รวมอยู่ในผลหลักตั้งแต่เริ่ม')
print("Saved answer rows:", len(results))
if results:
    display(pd.crosstab(pd.Series([r['method'] for r in results], name='method'), pd.Series([r['split'] for r in results], name='split')))
    print("Grades needing review:", sum(bool(r.get('grade_needs_review')) for r in results))
    print("Reused original answers:", sum(bool(r.get('reused_from_run')) for r in results))'''),
            ("code", '''# Offline finalization: เปิดเมื่อ new50 stage200 +842 parent gradingครบเท่านั้น ไม่ต้องครบ fresh650 ไม่มี API
BUILD_FINAL_PROJECTION = False
if BUILD_FINAL_PROJECTION:
    subprocess.run([sys.executable, str(ROOT / 'scripts/study_v2_final_projection.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_study_v2_final_projection.py')], cwd=ROOT, check=True)'''),
            ("code", '''for path in [OUTPUT / "checkpoint_status.json", OUTPUT / "forecast.json", DATA / "run_lock.json"]:
    if path.exists():
        display(read_json(path))'''),
            ("md", "## คำตอบและ History ที่ใช้จริง\nเลือก METHOD และ QUESTION_ID คะแนน final v2 แยกจาก old_ai_grade และเก็บคำอ้างของผู้ประเมินแต่ละรอบ"),
            ("code", '''METHOD = "M3"
QUESTION_ID = results[0]['question_id'] if results else ""
selected = [r for r in results if r['method'] == METHOD and r['question_id'] == QUESTION_ID]
for r in selected:
    display(Markdown(f"**{r['question']}**\\n\\n{r['answer']['answer']}"))
    display({'reused_from_run': r.get('reused_from_run'), 'resolved_query': r.get('resolved_query'), 'history': r.get('history_visible'), 'memory': r.get('memory'), 'old_ai_grade': r.get('old_ai_grade'), 'final_v2': r.get('ai_grade'), 'needs_review': r.get('grade_needs_review'), 'rounds': r.get('grade_rounds')})''')],
        "04_analyze_results_v2.ipynb": [
            ("md", "# Study v2: วิเคราะห์ผล\nคะแนนเฉลี่ย overall ทุก 200 ข้อเป้าหมาย 3.3/4 พร้อมช่วงความเชื่อมั่นแบบกลุ่ม และผลแยก dev / test / new50 ไม่มีการเลือกวิธีสำหรับเว็บอัตโนมัติ"),
            ("code", SETUP),
            ("code", '''from raglab.study_v2.report import summarize
if (DATA / 'snapshot.json').exists() and (OUTPUT / 'final_projection/manifest.json').exists():
    status = summarize(ROOT, require_complete=False)
    display(status)
    display(pd.read_csv(OUTPUT / 'summary.csv'))
    display(Image(filename=str(OUTPUT / 'comparison.png')))
else:
    print('ยังไม่มี snapshot/ผลจริงสำหรับรายงาน ไม่มีการใช้ข้อมูลสมมติ')'''),
            ("code", '''if (OUTPUT / 'comparisons.json').exists():
    display(pd.DataFrame(read_json(OUTPUT / 'comparisons.json')))
if (OUTPUT / 'gold_audit_changes.json').exists():
    display(pd.DataFrame(read_json(OUTPUT / 'gold_audit_changes.json')))
if (OUTPUT / 'provenance_limitations.json').exists():
    display(read_json(OUTPUT / 'provenance_limitations.json'))
if (OUTPUT / 'grading_changes.csv').exists():
    changes = pd.read_csv(OUTPUT / 'grading_changes.csv')
    display(changes)
    print('Legacy same-answer regrading แยกจากผลเพิ่มคุณภาพของ M3')
for filename in ['legacy_ablation_comparisons.json', 'calibration_diagnostics.json']:
    path = OUTPUT / filename
    if path.exists():
        display(pd.read_csv(path) if path.suffix == '.csv' else read_json(path))'''),
            ("code", '''for path in [OUTPUT / 'cost_summary.json', OUTPUT / 'recommendation.json', OUTPUT / 'method_profiles.json']:
    if path.exists():
        display(read_json(path))
if (OUTPUT / 'cost_by_phase.csv').exists():
    display(pd.read_csv(OUTPUT / 'cost_by_phase.csv'))'''),
            ("md", "## ข้อที่ต้องตรวจเพิ่ม\nGrader v2.8ไม่ผ่าน known dev correctness diagnostic: ค่าเฉลี่ย/CIเป็น provisional AIและไม่อ้างถึง3.3หรือผู้ชนะ คะแนนดิบคงไว้ หากยังมี grade_needs_review/reference conflictจะถูก maskเพิ่มเติม Legacy logical costและเวลารอบเดิมยังเก็บแยกจาก fresh generation"),
            ("code", '''if (OUTPUT / 'error_examples.json').exists():
    for e in read_json(OUTPUT / 'error_examples.json')[:5]:
        display(Markdown(f"**{e['question_id']} / {e['method']}** {e['question']}\\n\\n{e['answer']['answer']}"))
        display({'evaluation': e['evaluation'], 'old_evaluation': e.get('old_evaluation'), 'needs_review': e.get('grade_needs_review'), 'grade_rounds': e.get('grade_rounds')})''')]
    }
    for name, cells in files.items():
        nb = notebook(cells)
        for folder in [ROOT / "notebooks/study_v2", ROOT / "outputs/study_v2/notebooks"]:
            folder.mkdir(parents=True, exist_ok=True)
            nbf.write(nb, folder / name)
        print(name)


if __name__ == "__main__":
    build()
