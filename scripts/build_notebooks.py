"""Generate the four editable research notebooks; no network or paid calls."""
from pathlib import Path
import argparse
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--only", choices=("01_prepare_corpus.ipynb", "02_review_gold.ipynb",
                                      "03_run_experiments.ipynb", "04_analyze_results.ipynb"),
                    help="Regenerate only this notebook; leave other edited notebooks untouched.")
ONLY_NOTEBOOK = parser.parse_args().only
GENERATED_NOTEBOOKS = []
SETUP = '''from pathlib import Path
import os, sys, json
ROOT = Path.cwd().resolve()
if not (ROOT / "config.json").exists():
    ROOT = next(p for p in ROOT.parents if (p / "config.json").exists())
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from raglab.cli import setup, readiness
from raglab.core import read_json, read_jsonl, write_jsonl, Config, TokenCounter
ROOT, config = setup(ROOT)
import pandas as pd
from IPython.display import display, Markdown, Image
RUN_API = False  # เปลี่ยนเป็น True เพื่อเรียก API ในขั้นนี้ หลังตั้งค่า .env
display(pd.Series(readiness(ROOT), name="Current readiness"))
'''


def notebook(name, cells):
    if ONLY_NOTEBOOK and name != ONLY_NOTEBOOK:
        return
    if not name.startswith("01"):
        from build_study_notebooks import build_one
        build_one(name)
        GENERATED_NOTEBOOKS.append(name)
        return
    nb = nbf.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "Thai RAG Lab", "language": "python", "name": "thai-rag-lab"},
                   "language_info": {"name": "python", "version": "3.12"}}
    nb.cells = [nbf.v4.new_markdown_cell(text) if kind == "md" else nbf.v4.new_code_cell(text) for kind, text in cells]
    nbf.validate(nb)
    path = ROOT / "notebooks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)
    GENERATED_NOTEBOOKS.append(name)


notebook("01_prepare_corpus.ipynb", [
    ("md", "# 01 เตรียม corpus\nเก็บต้นฉบับและภาพก่อน อ่านข้อความ/สูตร/ตาราง/ภาพผ่าน vision แล้วให้คุณตรวจ ก่อน freeze corpus ร่วมกันทุกวิธี\n\nกด Run All ได้โดยไม่เรียก paid API เมื่อ `RUN_API=False` ไม่ถือว่าข้อความ native เป็นข้อมูลทดลองที่ตรวจแล้ว"),
    ("code", SETUP),
    ("md", "## สกัดข้อความและ render\nขั้นนี้ใช้ไฟล์ในเครื่อง ไม่เรียก API และไม่แก้หนังสือเดิม"),
    ("code", '''from raglab.ingest import prepare_native, page_review_table
manifest_path = ROOT / "data/prepared/manifest.json"
if not manifest_path.exists():
    prepare_native(ROOT, config, render=True)
manifest = read_json(manifest_path)
from raglab.database import sync_prepared
display(sync_prepared(ROOT))
display(pd.DataFrame(manifest["documents"])[["filename", "pages"]])
print("Total PDF pages:", manifest["total_pages"])
display(page_review_table(ROOT))'''),
    ("md", "## ตรวจข้อความกับภาพ\nตัวอย่างหน้าที่มี KR-20/KR-21 แสดงข้อความจาก PDF ครบทั้งหน้า โดยไม่ตัดท้าย อักขระสูตรที่สกัดโดยตรงอาจอ่านไม่ถูก ให้ตรวจสูตร LaTeX และนิยามตัวแปรในส่วน pilot ด้านล่างด้วย เลขหน้า PDF ต่างจากเลขหน้าหนังสือ\n\nการแสดงข้อความใน Notebook ใช้ข้อมูลที่บันทึกแล้ว ไม่เรียก API เพิ่ม"),
    ("code", '''pages = read_jsonl(ROOT / "data/prepared/pages.jsonl")
sample = next((p for p in pages if p["filename"].startswith("5 ") and p["pdf_page"] == 21), pages[0])
print(sample["page_id"], sample["filename"], "PDF page", sample["pdf_page"])
display(Image(filename=str(ROOT / sample["image_path"]), width=650))
native_text = (ROOT / sample["normalized_path"]).read_text(encoding="utf-8")
print(f"ข้อความจาก PDF ครบทั้งหน้า: {len(native_text):,} อักขระ")
print(native_text)'''),
    ("md", "## ประมาณค่าอ่านภาพ และทำ pilot\nอัตราใน config เป็นเพดานประมาณแบบเผื่อ แต่ละภาพสำรองสูงสุด 32,768 input tokens เพิ่มจากข้อความ งบอยู่ใน PostgreSQL และต่อเนื่องเมื่อใช้ batch ID เดิม"),
    ("code", '''from raglab.api import OpenRouter
from raglab.ingest import vision_extract
PREPARATION_BATCH = "preparation-v1"
PAGE_LIMIT = 3  # หลังตรวจ pilot แล้วเปลี่ยนเป็น None เพื่อประมวลผลหน้าที่เหลือ
PAGE_IDS = None  # หรือระบุ page_id ที่ต้องการทำ pilot
pending = [p for p in pages if p.get("vision") is None and (PAGE_IDS is None or p["page_id"] in PAGE_IDS)]
client = OpenRouter(ROOT, config, PREPARATION_BATCH, "vision", manifest["source_hash"])
planned = pending[:PAGE_LIMIT] if PAGE_LIMIT is not None else pending
estimate = sum(client.estimate("vision", 32768 + len((ROOT / p["normalized_path"]).read_bytes()) + 5000, 12000) for p in planned)
print(f"Planning estimate: ${estimate:.3f}; batch cap: ${config.max_batch_usd:.2f}")
if RUN_API:
    display(vision_extract(ROOT, client, PAGE_LIMIT, page_ids=PAGE_IDS))
else:
    print("Vision API ยังไม่รัน: ตั้ง key ใน .env และเปิด RUN_API เมื่อพร้อม")'''),
    ("md", "## ตรวจ pilot กับต้นฉบับ\nดูภาพคู่กับ draft ก่อนอนุมัติ โมเดลอาจแก้ตัวเลขในตารางตามความคุ้นเคยหรืออ่านซ้ำ ตรวจแถวที่แจ้งปัญหาและสัญลักษณ์ของสูตรโดยตรง"),
    ("code", r'''current_pages = read_jsonl(ROOT / "data/prepared/pages.jsonl")
pilot_report = read_json(ROOT / "outputs/pilot/vision.json") if (ROOT / "outputs/pilot/vision.json").exists() else {}
pilot_ids = set(pilot_report.get("pages", []))
review_samples = [p for p in current_pages if p.get("vision") and (not pilot_ids or p["page_id"] in pilot_ids)][:3]
for p in review_samples:
    from raglab.review import display_page
    display_page(ROOT, p["page_id"])
if not review_samples:
    print("ยังไม่มี pilot draft")'''),
    ("md", "## ตรวจหน้าที่ต้องตรวจเพิ่มเติม ทีละ 5 หน้า\nแสดงภาพและข้อมูลครบทุกบล็อกของ 5 หน้าที่ระบุในตาราง ตามด้วย JSON ของทั้ง 5 หน้าในเซลล์ถัดไป เริ่มจาก native coverage ต่ำกว่า 85% ซึ่งเป็นตัวช่วยตรวจการตกหล่น ไม่ใช่คะแนนความถูกต้อง OCR\n\nหลังอนุมัติชุดนี้ รันเซลล์เลือกหน้าซ้ำโดยคง `REVIEW_BATCH_START=0` จะได้ 5 หน้าถัดไปที่ยังไม่อนุมัติ ถ้าต้องการข้ามไปดูก่อนโดยยังไม่อนุมัติ ให้เปลี่ยนเป็น 5, 10, … เปลี่ยน `REVIEW_FILTER` เป็น `all_flagged` เพื่อดูคำเตือนอื่นที่ไม่มีค่า coverage การเปิดดูไม่เรียก API"),
    ("code", '''progress_path = ROOT / "outputs/preparation/vision_progress.json"
if progress_path.exists():
    progress = read_json(progress_path)
    summary_path = ROOT / "outputs/preparation/summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    if summary.get("checked_at", "") >= progress.get("updated_at", ""):
        latest = summary["readiness"]
        values = {"status": summary["status"], "vision_pages": latest["vision_pages"],
            "remaining_pages": len(summary["missing_draft_page_ids"]),
            "accepted_pages": summary.get("accepted_pages", latest["reviewed_pages"]),
            "approval_basis_counts": summary.get("approval_basis_counts", {}), "flagged_pages": summary["flagged_pages"],
            "corpus_frozen": latest["corpus_frozen"], "index_ready": latest["index_ready"],
            "paid_cost_usd": summary["confirmed_billed_cost_usd"],
            "retained_or_active_reservations_usd": summary["retained_or_active_reservations_usd"],
            "spend_and_reservations_usd": summary["spend_and_reservations_usd"]}
    else:
        values = {key: progress.get(key) for key in ("status", "vision_pages", "remaining_pages", "human_reviewed_pages", "flagged_pages", "paid_cost_usd", "spend_and_reservations_usd")}
    display(pd.Series(values))
from copy import deepcopy
from raglab.core import digest, write_json
from raglab.review import display_page, flagged_review_pages, saved_native_coverage
REVIEW_FILTER = "native_below_85"  # หรือ "all_flagged"
REVIEW_BATCH_START = 0
REVIEW_BATCH_SIZE = 5
flagged = flagged_review_pages(ROOT)
if REVIEW_FILTER == "native_below_85":
    review_queue = [p for p in flagged if saved_native_coverage(p) is not None and saved_native_coverage(p) < 85]
elif REVIEW_FILTER == "all_flagged":
    review_queue = flagged
else:
    raise ValueError("REVIEW_FILTER ต้องเป็น native_below_85 หรือ all_flagged")
review_batch = review_queue[REVIEW_BATCH_START:REVIEW_BATCH_START + REVIEW_BATCH_SIZE]
REVIEW_PAGE_IDS = [p["page_id"] for p in review_batch]
REVIEW_DRAFTS = {p["page_id"]: deepcopy(p["vision"]) for p in review_batch}
REVIEW_DRAFT_HASHES = {page_id: digest(vision) for page_id, vision in REVIEW_DRAFTS.items()}
print(f"คำเตือนที่ยังไม่อนุมัติทั้งหมด {len(flagged)} หน้า; ตรงตัวกรอง {len(review_queue)} หน้า; ชุดนี้ {len(review_batch)} หน้า")
if review_batch:
    display(pd.DataFrame([{"page_id": p["page_id"], "filename": p["filename"], "pdf_page": p["pdf_page"],
        "printed_page": p["vision"].get("printed_page"), "native_coverage_percent": saved_native_coverage(p)} for p in review_batch]))
    write_json(ROOT / "outputs/review/displayed_batch.json", {"filter": REVIEW_FILTER,
        "batch_start": REVIEW_BATCH_START, "page_ids": REVIEW_PAGE_IDS, "draft_hashes": REVIEW_DRAFT_HASHES,
        "rendered_only": True, "approved": False})
    for page_id in REVIEW_PAGE_IDS:
        display_page(ROOT, page_id)
else:
    latest_pages = read_jsonl(ROOT / "data/prepared/pages.jsonl")
    all_accepted = bool(latest_pages) and all(p.get("reviewed") for p in latest_pages)
    write_json(ROOT / "outputs/review/displayed_batch.json", {"filter": REVIEW_FILTER,
        "batch_start": REVIEW_BATCH_START, "page_ids": [], "draft_hashes": {},
        "rendered_only": True, "approved": False, "corpus_acceptance_complete": all_accepted})
    print("ทุกหน้าบันทึกผ่านแล้ว ไม่มีหน้ารอตรวจ" if all_accepted else "ไม่มีหน้าที่รอตรวจในช่วงที่เลือก")'''),
    ("md", "## ตรวจ JSON และบันทึกเฉพาะชุดที่แสดง\nJSON ด้านล่างมีเฉพาะ 5 หน้าตามตารางด้านบน ไม่ใช่ทั้งหมดของหนังสือ แก้ `corrected_pages[page_id]` ที่ตำแหน่งคอมเมนต์ เช่น LaTeX ตัวแปร หรือแถวตาราง เมื่อเทียบภาพและยืนยันครบทุกหน้าของชุดนี้แล้ว ตั้ง `APPROVE_BATCH=True` และรันเซลล์นี้ เพื่อปิดคำเตือนที่ตรวจแล้ว บันทึกเฉพาะหน้าของชุดนี้ และ sync PostgreSQL ไม่มีการอนุมัติหน้าที่ไม่ได้แสดง"),
    ("code", '''from raglab.ingest import review_page
APPROVE_BATCH = False
corrected_pages = deepcopy(REVIEW_DRAFTS)
for page_id in REVIEW_PAGE_IDS:
    print("PAGE_ID:", page_id)
    print(json.dumps(corrected_pages[page_id], ensure_ascii=False, indent=2))
# แก้ corrected_pages[page_id] ที่นี่ก่อนยืนยัน เช่น ...["blocks"][0]["latex"] = r"..."
if APPROVE_BATCH and REVIEW_PAGE_IDS:
    fresh = {p["page_id"]: p for p in read_jsonl(ROOT / "data/prepared/pages.jsonl")}
    for page_id in REVIEW_PAGE_IDS:
        if digest(fresh[page_id]["vision"]) != REVIEW_DRAFT_HASHES[page_id]:
            raise ValueError("ข้อมูลเปลี่ยนหลังแสดงภาพ กรุณาเลือกและตรวจชุดใหม่ก่อนอนุมัติ")
    for page_id in REVIEW_PAGE_IDS:
        corrected = corrected_pages[page_id]
        corrected["issues"] = []
        for block in corrected["blocks"]:
            block["uncertain"] = False
            block["issue"] = ""
        review_page(ROOT, page_id, approved=True, corrected_vision=corrected,
                    note="ตรวจภาพต้นฉบับและข้อมูลในชุดที่แสดงแล้ว ยืนยันเฉพาะ page_id นี้")
    display(sync_prepared(ROOT, REVIEW_PAGE_IDS))
    print("อนุมัติแล้ว:", REVIEW_PAGE_IDS)
else:
    print("ไม่มีชุดหน้ารอตรวจในเซลล์นี้" if not REVIEW_PAGE_IDS else "แสดงข้อมูลเท่านั้น ยังไม่อนุมัติชุดนี้")'''),
    ("md", "## Freeze corpus และสร้างเวกเตอร์\nทำได้เมื่อ vision และการตรวจครบทุกหน้าเท่านั้น Tokenizer ใช้ของ Qwen จริง ไม่โหลด model weights เวกเตอร์จาก API ต้องมี 4096 มิติ"),
    ("code", '''from raglab.ingest import freeze_corpus
from raglab.retrieval import build_vector_index
FREEZE_CORPUS = False
BUILD_INDEX = False
if FREEZE_CORPUS:
    display(freeze_corpus(ROOT, config, TokenCounter(config.embedding_model, ROOT / "data/tokenizers")))
if RUN_API and BUILD_INDEX:
    corpus = read_json(ROOT / "data/corpus.json")
    embed_client = OpenRouter(ROOT, config, PREPARATION_BATCH, "embedding", corpus["corpus_hash"])
    display(build_vector_index(ROOT, embed_client, config))
display(pd.Series(readiness(ROOT)))''')])

notebook("02_review_gold.ipynb", [
    ("md", "# 02 จัดทำและตรวจคำถามอ้างอิง\nAI ร่าง glossary และคำถาม 150 ข้อ คุณตรวจคำตอบ หลักฐาน และคำถามที่ตอบไม่ได้ ก่อนแบ่ง dev 30 / test 120 ไม่ตั้ง reviewed ให้เอง"),
    ("code", SETUP),
    ("md", "## AI ร่างข้อมูล\nต้องมี corpus ที่ freeze แล้วก่อน LIMIT_BATCHES=1 ใช้ตรวจตัวอย่างชุดละ 5 ข้อ หลังตรวจแล้วเปลี่ยนเป็น None"),
    ("code", '''from raglab.api import OpenRouter
from raglab.ingest import draft_glossary
from raglab.workflow import draft_questions
LIMIT_BATCHES = 1
PREPARATION_BATCH = "preparation-v1"
if RUN_API:
    corpus = read_json(ROOT / "data/corpus.json")
    client = OpenRouter(ROOT, config, PREPARATION_BATCH, "gold_draft", corpus["corpus_hash"])
    print("Draft terms:", draft_glossary(ROOT, client))
    display(draft_questions(ROOT, client, config, limit_batches=LIMIT_BATCHES))
else:
    print("ยังไม่ร่างด้วย API; ต้องมี corpus ที่ตรวจแล้ว และเปิด RUN_API")'''),
    ("md", "## ตรวจ glossary\nแก้รายการใน data/review/glossary.jsonl ให้ aliases หมายถึงแนวคิดเดียวกันจริง เช่น KR-20 และ KR-21 ต้องเป็นคนละรายการ ตรวจ source_units ก่อนตั้ง reviewed=true"),
    ("code", '''glossary_path = ROOT / "data/review/glossary.jsonl"
terms = read_jsonl(glossary_path)
display(pd.DataFrame(terms) if terms else Markdown("ยังไม่มี glossary draft"))'''),
    ("md", "## ตรวจคำถามและแหล่งอ้างอิง\nอ่านข้อมูลใน questions.jsonl ปรับ reference_answer/facets/quotes และตั้ง reviewed=true เฉพาะข้อที่ตรวจแล้ว สำหรับ unanswerable ให้ตรวจทั้ง corpus ไม่ใช่แค่หน้าเดียว"),
    ("code", '''questions_path = ROOT / "data/review/questions.jsonl"
drafts = read_jsonl(questions_path)
display(pd.DataFrame(drafts)[["question_id", "question", "category", "reviewed"]] if drafts else Markdown("ยังไม่มีคำถาม draft"))
if drafts:
    QUESTION_ID = drafts[0]["question_id"]  # เปลี่ยนเป็นข้อที่ต้องการตรวจ
    q = next(q for q in drafts if q["question_id"] == QUESTION_ID)
    print(json.dumps(q, ensure_ascii=False, indent=2))
    units = {u["unit_id"]: u for u in read_json(ROOT / "data/corpus.json")["units"]}
    for facet in q["facets"]:
        for evidence in facet["evidence"]:
            u = units[evidence["unit_id"]]
            display(Markdown(f"**{u['filename']} — PDF page {u['pdf_page']}**"))
            print(u["text"])
            page = next(p for p in read_jsonl(ROOT / "data/prepared/pages.jsonl") if p["document_id"] == u["document_id"] and p["pdf_page"] == u["pdf_page"])
            display(Image(filename=str(ROOT / page["image_path"]), width=600))'''),
    ("md", "## บันทึกการตรวจทีละข้อ\nเซลล์นี้ไม่ยืนยันอัตโนมัติ แก้ q จากเซลล์ก่อนหน้าแล้วตั้ง SAVE_REVIEW=True เมื่อคุณตรวจแล้ว"),
    ("code", '''SAVE_REVIEW = False
if SAVE_REVIEW:
    from raglab.core import GoldQuestion
    q["reviewed"] = True
    GoldQuestion.model_validate(q)
    write_jsonl(questions_path, [q if item["question_id"] == q["question_id"] else item for item in drafts])'''),
    ("md", "## Freeze gold\nต้องครบ 150 ข้อและ glossary ที่ตรวจแล้ว ระบบตรวจคำอ้างจริงและรวมคำถามที่ใช้หลักฐานเดียวกันก่อนแบ่งชุด ถ้าแยก 30/120 ไม่ได้จะหยุดให้แก้ grouping"),
    ("code", '''from raglab.workflow import freeze_gold
FREEZE_GOLD = False
if FREEZE_GOLD:
    display(freeze_gold(ROOT, config))
if (ROOT / "data/gold.json").exists():
    gold = read_json(ROOT / "data/gold.json")
    display(pd.Series([s["split"] for s in gold["splits"].values()]).value_counts())
display(pd.Series(readiness(ROOT)))''')])

notebook("03_run_experiments.ipynb", [
    ("md", "# 03 ทดลองและล็อก test\nเริ่มด้วย pilot บน dev แล้วปรับค่าจาก dev เท่านั้น ทุกวิธีใช้ corpus, embedding, answer prompt และงบ context ร่วมกัน Test ห้ามปรับค่าหลังเห็นผล"),
    ("code", SETUP),
    ("md", "## ประมาณงบและเลือกวิธี\nM2_rank/MMR ใช้ candidate universe เดียวกับ M2 ค่า estimate เผื่อสูง ไม่ใช่ราคาผู้ให้บริการ Cache ใช้ซ้ำได้ทั้ง query embeddings และคำขอที่เหมือนกัน"),
    ("code", '''from raglab.workflow import estimate_batch, run_experiment, MAIN_METHODS, ALL_METHODS
METHODS = ALL_METHODS
RUN_ID = "pilot-v1"
EVALUATION_BATCH = "evaluation-v1"
SPLIT = "dev"
QUESTION_LIMIT = 3  # None สำหรับทุกข้อใน split
display(estimate_batch(config, QUESTION_LIMIT or (30 if SPLIT == "dev" else 120), METHODS))'''),
    ("md", "## รัน pilot / dev\nลำดับวิธีสุ่มอย่างทำซ้ำได้ บันทึกผลทีละข้อเพื่อ resume เมื่อเกิด error จะเก็บ failure และหยุด ไม่คัดข้อยากออกจากผล"),
    ("code", '''if RUN_API:
    directory = run_experiment(ROOT, config, run_id=RUN_ID, batch_id=EVALUATION_BATCH,
                               split=SPLIT, methods=METHODS, limit=QUESTION_LIMIT)
    print(directory)
else:
    print("Experiment ยังไม่รัน: เปิด RUN_API หลังตรวจ corpus/gold และดูงบแล้ว")'''),
    ("md", "## ตรวจ trace ก่อนปรับค่าบน dev\nM1 แสดง anchors และน้ำหนัก; M2 แสดง facets, quoted support, dependency bundles และขั้นตอนเลือก อย่าใช้ gold facets เป็น input retrieval"),
    ("code", '''run_dir = ROOT / "outputs/runs" / RUN_ID
rows = read_jsonl(run_dir / "results.jsonl")
if rows:
    display(pd.DataFrame([{k: r.get(k) for k in ("question_id", "method", "status", "context_tokens", "elapsed_seconds")} for r in rows]))
    print(json.dumps(rows[0].get("trace", {}), ensure_ascii=False, indent=2))
else:
    print("ยังไม่มีผลใน run นี้")'''),
    ("md", "## Lock และรัน test\nหลังปรับจาก dev เสร็จ ตั้ง LOCK_TEST=True เพื่อล็อก config/prompt/gold/corpus แล้วใช้ชื่อ run ใหม่ test-v1 ไม่ปลด lock เพื่อปรับตามผล test"),
    ("code", '''from raglab.workflow import lock_test
LOCK_TEST = False
RUN_TEST = False
if LOCK_TEST:
    display(lock_test(ROOT, config))
if RUN_API and RUN_TEST:
    directory = run_experiment(ROOT, config, run_id="test-v1", batch_id=EVALUATION_BATCH,
                               split="test", methods=ALL_METHODS, limit=None)
    print(directory)'''),
    ("md", "## แบบประเมินปิดชื่อวิธีและ ledger\nCSV มี question/answer/evidence ไม่แสดง method อย่าเปิด blind_mapping.json ระหว่างให้คะแนน ไฟล์คะแนนเดิมไม่ถูกเขียนทับ"),
    ("code", '''from raglab.evaluation import export_blind_review
from raglab.database import open_store
EXPORT_REVIEW = False
REVIEW_RUN = "test-v1"
if EXPORT_REVIEW:
    print(export_blind_review(ROOT / "outputs/runs" / REVIEW_RUN, config.seed))
ledger = open_store(ROOT).ledger()
if ledger:
    display(pd.DataFrame(ledger).groupby(["batch", "phase"])["cost"].sum())
else:
    print("ยังไม่มี paid API calls ใน ledger")''')])

notebook("04_analyze_results.ipynb", [
    ("md", "# 04 วิเคราะห์ผล\nRetrieval metrics เป็นผลเบื้องต้น ตัวชี้วัดหลักใช้คะแนนคำตอบที่คุณตรวจแบบปิดชื่อวิธี จึงยังไม่เลือกผู้ชนะก่อนตรวจครบ"),
    ("code", SETUP),
    ("md", "## วิเคราะห์ retrieval ก่อน\nRecall/nDCG ใช้ source-unit qrels ที่ตรวจแล้ว หลักฐานซ้ำไม่เพิ่มเครดิต Bootstrap ระดับกลุ่มหลักฐาน คำถาม unanswerable ไม่มี retrieval score"),
    ("code", '''from raglab.evaluation import summarize, plot_results
RUN_ID = "test-v1"
run_dir = ROOT / "outputs/runs" / RUN_ID
rows = read_jsonl(run_dir / "results.jsonl")
if rows:
    frame, summary, comparisons, recommendation = summarize(run_dir, require_human=False, seed=config.seed)
    display(summary)
    display(pd.DataFrame(comparisons))
    display(Image(filename=str(plot_results(run_dir, frame, summary))))
    print("ผลนำร่อง: ยังไม่มี human score จึงไม่เสนอผู้ชนะ")
else:
    print("ยังไม่มีผลจริง ไม่มีการสร้างคะแนนสมมติ")'''),
    ("md", "## กรอก blind_review.csv\nคะแนน 0–4: 0 ผิด/ไม่ตอบแม้มีข้อมูล; 1 ผิดหรือขาดสำคัญมาก; 2 ถูกบางส่วน; 3 ถูกเกือบครบ; 4 ถูกครบและมีหลักฐาน สำหรับข้อ unanswerable ให้การยอมรับว่าไม่มีข้อมูลและไม่แต่งคำตอบได้ 4\n\nกรอก citation_support_fraction_0_1, unsupported_claims, reviewed=true และ note ให้ครบ แสดงหลักฐานใน CSV เพื่อประเมินการอ้างอิงจากหนังสือ"),
    ("code", '''review_path = run_dir / "blind_review.csv"
if review_path.exists():
    review = pd.read_csv(review_path)
    display(review.drop(columns=["evidence"]).head())
    print("Answers for review:", len(review))
else:
    print("ส่งออกแบบประเมินจาก Notebook 03 ก่อน")'''),
    ("md", "## วิเคราะห์คะแนนหลักและเลือกวิธี\nทำเมื่อคุณตรวจครบแล้วเท่านั้น หากช่วงความเชื่อมั่นคร่อม 0 จะไม่อ้างว่าคุณภาพต่างกันชัด เลือกต้นทุนต่ำกว่าก่อน เวลา uncached เป็นค่าประมาณจาก ledger ไม่ใช่ cold benchmark"),
    ("code", '''HUMAN_REVIEW_COMPLETE = False
if HUMAN_REVIEW_COMPLETE:
    frame, summary, comparisons, recommendation = summarize(run_dir, require_human=True, seed=config.seed)
    display(summary)
    display(pd.DataFrame(comparisons))
    print(json.dumps(recommendation, ensure_ascii=False, indent=2))
    display(Image(filename=str(plot_results(run_dir, frame, summary))))'''),
    ("md", "## ดูผลแยกประเภทและข้อผิดพลาด\nเก็บตัวอย่างที่ coverage ต่ำ/คำตอบผิด เพื่ออธิบายว่าแต่ละวิธีเหมาะกับโจทย์ไหน ผลของ corpus เดียวกับผู้ตรวจหนึ่งคนยังไม่ใช่ข้อสรุปทุกโดเมน"),
    ("code", '''if (run_dir / "by_category.csv").exists():
    display(pd.read_csv(run_dir / "by_category.csv"))
if (run_dir / "per_question.csv").exists():
    detail = pd.read_csv(run_dir / "per_question.csv")
    metric = "human_score" if "human_score" in detail else "context_facet_coverage"
    display(detail.sort_values(metric).head(10))
    for _, problem in detail.sort_values(metric).head(3).iterrows():
        source = next(r for r in rows if r["question_id"] == problem.question_id and r["method"] == problem.method)
        display(Markdown(f"**{source['question_id']} / {source['method']}** — {source['question']}"))
        display(Markdown(source["answer"]["answer"]))
        print(source["context"][:3000])
print("ระยะถัดไป: เลือกวิธีจากผลจริง แล้วจึงทำเว็บ + Supabase")''')])

print("Generated notebooks:", ", ".join(GENERATED_NOTEBOOKS))
