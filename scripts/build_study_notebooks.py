"""Safe-default notebooks for the AI-verified three-method conversation study."""
from pathlib import Path
import shutil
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
from raglab.study_data import paths
ROOT, config = setup(ROOT)
DATA, OUTPUT = paths(ROOT)
import pandas as pd
from IPython.display import display, Markdown, Image
RUN_API = False  # True เรียก API; ใช้ preparation-v1 ledger และเพดานรวมจาก config
print("Budget cap:", config.max_batch_usd, "USD; model:", config.answer_model)
'''


def build_one(name):
    common = [("code", SETUP)]
    if name.startswith("02"):
        cells = [("md", "# 02 ชุดทดสอบ 150 Q/A และบทสนทนา\n90 คำถามเดี่ยว + 20 บทสนทนา × 3 เทิร์น; dev 30 / test 120; สถานะ AI verified แยกจากมนุษย์ตรวจ\n\nบัญชีศัพท์สร้างจาก corpus ก่อนคำถาม ตรวจคำอ้างกับข้อความจริงและตรวจเฉลยด้วย AI อีกครั้ง; คำถามที่ไม่ผ่านไม่เข้า snapshot")]+common+[
            ("code", '''from raglab.study_data import build_glossary, create_questions
if RUN_API:
    build_glossary(ROOT, config)
    create_questions(ROOT, config)
glossary = read_jsonl(DATA / "glossary.jsonl")
print("AI-verified glossary:", len(glossary))
display(pd.DataFrame(glossary).head(15))'''),
            ("code", '''questions = read_jsonl(OUTPUT / "questions.jsonl")
if questions:
    qa = pd.DataFrame(questions)
    display(pd.crosstab(qa.category, qa.split))
    print("Unique conversations:", qa.conversation_id.nunique())
    print("Human reviewed:", int(qa.human_reviewed.sum()))
else:
    print("ยังสร้าง/ตรวจ Q/A ไม่ครบ ดู checkpoint_status.json; ไม่มีการใช้ข้อมูลสมมติ")'''),
            ("md", "## ดูครั้งละ 5 คู่\nแก้ START เพื่อดูชุดถัดไป; Answer คือเฉลยก่อนทดลอง ไม่ใช่คำตอบของวิธีใด; อย่าแก้ snapshot หลังเริ่มรัน"),
            ("code", '''START = 0
for q in questions[START:START+5]:
    display(Markdown(f"### {q['question_id']} · {q['category']} · {q['split']}\\n**Question:** {q['question']}\\n\\n**Answer:** {q['reference_answer']}"))
    print(json.dumps({"facets": q["facets"], "history_evidence": q["history_evidence"]}, ensure_ascii=False, indent=2))'''),
            ("code", '''if (DATA / "snapshot.json").exists():
    from raglab.study_data import load_snapshot
    frozen = load_snapshot(ROOT)
    display({k:v for k,v in frozen.items() if k != "questions"})
    print("Export:", OUTPUT / "questions.csv")''')]
    elif name.startswith("03"):
        cells=[("md", "# 03 รัน B0 / M1 / M2 พร้อม history\nทุกวิธีใช้คำตอบจริงก่อนหน้าของตนเอง เก็บ PostgreSQL แยก run_id/method/conversation_id; history+memory ≤ 2,048 tokens และหลักฐาน ≤ 4,096 tokens\n\nรันซ้ำจาก checkpoint ได้; การ Run All ค่าเริ่มต้นไม่เรียก paid API")]+common+[
            ("code", '''from raglab.study import run_stage, forecast, budget_status
display(budget_status(ROOT, config))
if (OUTPUT / "checkpoint_status.json").exists():
    display(read_json(OUTPUT / "checkpoint_status.json"))'''),
            ("md", "## Pilot 9 คู่ × 3 วิธี\n3 คำถามเดี่ยว + 2 บทสนทนา; จากนั้นประมาณค่าใช้จ่ายก่อนรันที่เหลือ"),
            ("code", '''if RUN_API:
    run_stage(ROOT, config, "pilot")
    estimate = forecast(ROOT, config)
    display(estimate)
    if not estimate["enough_credit"] or not estimate["within_cap"]:
        raise RuntimeError("หยุด checkpoint: เครดิตหรืองบไม่พอ")
elif (OUTPUT / "forecast.json").exists():
    display(read_json(OUTPUT / "forecast.json"))'''),
            ("md", "## Dev → Ablation → History off → Test\nตัวควบคุมใช้ history ก่อนเทิร์นจากรอบหลักเพื่อไม่ให้คำตอบที่เปลี่ยนในเทิร์นก่อนหน้าปนผล; ล็อก config/prompt/code ก่อน test"),
            ("code", '''if RUN_API:
    for stage in ["dev", "ablations", "history-off", "test"]:
        run_stage(ROOT, config, stage)
results = read_jsonl(OUTPUT / "results.jsonl")
if results:
    display(pd.crosstab(pd.Series([r["method"] for r in results],name="method"), pd.Series([r["split"] for r in results],name="split")))
    print("Main target: 450; component ablation target: 150; history-off target: 24")'''),
            ("code", '''CONVERSATION_ID = "c07"
METHOD = "M1"
for r in results:
    if r["conversation_id"] == CONVERSATION_ID and r["method"] == METHOD:
        display(Markdown(f"**Turn {r['turn_index']}:** {r['question']}\\n\\n{r['answer']['answer']}"))
        display({"resolved_query":r["resolved_query"],"history_tokens":r["history_tokens"],"context_tokens":r["context_tokens"],"AI grade":r["ai_grade"]})''')]
    else:
        cells=[("md", "# 04 วิเคราะห์ผลที่ AI ประเมิน\nคะแนนหลักความถูกต้องและครบถ้วน 0–4; ปิดชื่อวิธีก่อนส่งผู้ประเมิน AI; ไม่ถือว่าเป็นคะแนนจากมนุษย์\n\nBootstrap เป็นกลุ่มบทสนทนา/หลักฐานร่วม; history-only ไม่รวม retrieval averages; ถ้าคุณภาพแยกไม่ชัดให้พิจารณาต้นทุนและเวลา")]+common+[
            ("code", '''from raglab.study_report import summarize
rows = read_jsonl(OUTPUT / "results.jsonl")
if rows:
    summary_status = summarize(ROOT, require_complete=False)
    display(summary_status)
    display(pd.read_csv(OUTPUT / "summary.csv"))
    display(Image(filename=str(OUTPUT / "comparison.png")))
else:
    print("ยังไม่มีผลจริงสำหรับวิเคราะห์")'''),
            ("code", '''if (OUTPUT / "comparisons.json").exists():
    display(pd.DataFrame(read_json(OUTPUT / "comparisons.json")))
if (OUTPUT / "recommendation.json").exists():
    display(read_json(OUTPUT / "recommendation.json"))'''),
            ("md", "## ข้อดี–ข้อเสียเพื่อเลือกไปทำเว็บ\nวิธีใหม่ไม่จำเป็นต้องได้คะแนนสูงที่สุด ให้ตรวจคำตอบจริง ต้นทุน ความเร็ว และภาระดูแลก่อนเลือก ข้อเสนอจาก AI เป็นข้อมูลประกอบ การตัดสินใจเลือกวิธีเป็นของผู้ใช้"),
            ("code", '''if (OUTPUT / "method_profiles.json").exists():
    profiles = read_json(OUTPUT / "method_profiles.json")
    display(pd.DataFrame([{"method":method, "ข้อดีด้านการออกแบบ":"; ".join(p["advantages"]),
        "ข้อจำกัดด้านการออกแบบ":"; ".join(p["limitations"]),
        "ข้อที่พบอ้างอิงผิดใน test":p["answer_citation_error_cases"]} for method,p in profiles.items()]))'''),
            ("code", '''if (OUTPUT / "by_category.csv").exists():
    display(pd.read_csv(OUTPUT / "by_category.csv"))
if (OUTPUT / "error_examples.json").exists():
    for e in read_json(OUTPUT / "error_examples.json")[:5]:
        display(Markdown(f"**{e['question_id']} / {e['method']}** {e['question']}\\n\\n{e['answer']['answer']}"))
        display(e["evaluation"])
        print(e["context"][:2500])'''),
            ("md", "## ข้อจำกัดการตีความ\nเฉลยและคะแนนใช้ AI ตระกูลเดียวกัน อาจมีอคติร่วมกัน; gold evidence ไม่ใช่ qrels ครบทุกข้อความที่เป็นคำตอบได้; เวลา uncached เป็นค่าประมาณจาก ledger; corpus ได้รับการยอมรับแบบรวมและยังเก็บ OCR warnings เดิมไว้\n\nผลครบเมื่อ 150 × 3 = 450 คำตอบ ไม่มีเทิร์นหาย; เว็บและ Supabase เป็นระยะถัดไป")]
    path=ROOT/"notebooks"/name
    backup=ROOT/"outputs/notebook_backups/pre_conversation_study"/name
    if path.exists() and not backup.exists():
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,backup)
    nb=nbf.v4.new_notebook()
    nb.metadata={"kernelspec":{"display_name":"Thai RAG Lab","language":"python","name":"thai-rag-lab"},"language_info":{"name":"python","version":"3.12"}}
    nb.cells=[nbf.v4.new_markdown_cell(t) if k=="md" else nbf.v4.new_code_cell(t) for k,t in cells]
    nbf.validate(nb)
    nbf.write(nb,path)


if __name__ == "__main__":
    for name in ["02_review_gold.ipynb","03_run_experiments.ipynb","04_analyze_results.ipynb"]:
        build_one(name)
        print(name)
