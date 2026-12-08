# Thai Textbook RAG Lab

รอบทดลองใหม่ **study_v2: B0/M1/M2/M3, 200 Q/A, 800 คำตอบหลัก** ใช้ผลเดิมซ้ำและเก็บการตรวจเฉลย/คะแนนเป็นเวอร์ชันแยก ดูลำดับรันและการตรวจผลใน [docs/STUDY_V2.md](docs/STUDY_V2.md) และ Notebook `notebooks/study_v2/` ผลเดิมและ Excel เดิมยังคงอยู่ครบ

ชุดทดลองงานวิจัยประยุกต์ภาษาไทย: B0 Dense, B1 Hybrid, M1 ศัพท์เฉพาะ และ M2 ความครบของหลักฐาน พร้อม ablation และ Notebook 4 ขั้น

โค้ดทดลองเพิ่มเติมสำหรับบทความ PA0124 ดูได้ใน [PA0124 experiments](experiments/pa0124/README.md)

## รอบปัจจุบัน: 3 วิธี + 150 Q/A + history

ใช้ `scripts/run_study.py` และ Notebook 02–04 รุ่นใหม่ เปรียบเทียบ **B0 / M1 / M2**; B1 เป็นองค์ประกอบภายใน มี 90 คำถามเดี่ยวและ 20 บทสนทนา × 3 เทิร์น แบ่ง dev 30 / test 120 โดยกันหน้าและหลักฐานที่เชื่อมกันไว้ฝั่งเดียว ข้อมูลเก็บใน `data/study_v1/` และผลใน `outputs/study_v1/` ไม่ทับ corpus/index เดิม

รอบนี้ผู้ใช้เลือกให้ AI ตรวจเฉลยและประเมินแทนมนุษย์ ทุกแถวระบุ `verification_status=ai_verified`, `human_reviewed=false` คำตอบแต่ละวิธีใช้ **คำตอบจริงก่อนหน้าของตนเอง**; history/memory รวม 2,048 tokens พร้อม turn provenance เก็บ PostgreSQL แยก run/method/conversation การอ้างอิงหนังสือยังต้องอาศัยหลักฐานค้นคืน 4,096 tokens

แหล่งข้อเท็จจริงและเฉลยจำกัดเฉพาะหนังสือ PDF ทั้ง 10 ไฟล์ที่ผู้ใช้ให้ ไม่มี web search หรือเอกสารภายนอกใน corpus/prompt ตอบ ข้อมูลรหัสโครงการและจำนวนตัวอย่างในเคส memory เป็นข้อมูลสมมติที่ผู้ใช้ในบทสนทนาทดสอบระบุไว้ และอ้างเทิร์นแยกจากหนังสือ ถ้าหลักฐานไม่พอให้ระบุส่วนที่ขาดหรือถามเพิ่ม

M2 เลือก ID ของข้อความย่อยจากหลักฐาน แล้วโปรแกรมคืนคำอ้างจากข้อความเดิมโดยตรง เพื่อหลีกเลี่ยงปัญหาโมเดลพิมพ์ LaTeX ซ้ำ ข้อความต้นทางทุกตัวอักษรยังอยู่ครบและตรวจ ID ว่าอยู่ใน bundle นั้นจริง การอ้างอิงผิดในคำตอบจริงจะเก็บไว้พร้อม `citation_validation_errors` ให้ผู้ประเมินให้คะแนน ไม่ตัดคำตอบที่ผิดออกจากผลทดลองหรือแก้เนื้อหาคำตอบภายหลัง

ทุกวิธีใช้ขอบเขตคำตอบเดียวกันไม่เกิน 4,000 อักขระ พร้อมจำนวนรายการอ้างอิงจำกัด เพื่อป้องกัน guided decoder พิมพ์ ID ซ้ำไม่จบ งบหลักฐานยังเป็น 4,096 tokens การแก้ตัวรันระหว่างพัฒนาแยก run/source snapshot และเก็บค่าใช้จ่ายเดิมทั้งหมด; ชุด test ล็อก implementation ก่อนเริ่มรัน ข้อดีข้อเสียในรายงานใช้ประกอบการตรวจของผู้ใช้ ไม่เลือกวิธีหรือนำไปทำเว็บอัตโนมัติ

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/run_study.py all
# หรือรันทีละขั้นและกลับมารันซ้ำจาก checkpoint:
# glossary → questions → pilot → forecast → dev → ablations → history-off → test → report
```

เพดานปัจจุบัน **US$30 รวมยอดเดิมใน batch `preparation-v1`** ตามที่ผู้ใช้อนุญาต ไม่ใช่เป้าหมายที่จะใช้ให้ครบ ประมาณค่าใช้จ่ายจาก pilot 27 คำตอบและตรวจเครดิตก่อนรันเต็ม ทุก API call จองงบใน ledger ก่อนส่งจริง คำขอที่ขาดการยืนยัน billing ยังคงเงินสำรองไว้ ห้ามเปลี่ยน batch เพื่อหลบเพดาน ถ้าหยุดให้ดู `checkpoint_status.json` แล้วรัน stage เดิมต่อ

รอบหลักครบเมื่อได้ 450 คำตอบ; component ablation บน dev อีก 150 และ history-off อีก 24 คำตอบ ตัวควบคุมใช้ history snapshot ก่อนเทิร์นจากรอบหลัก; gold ไม่เข้า `ConversationRunner.ask` หรือ retrieval ผู้ประเมิน AI ไม่เห็นชื่อวิธี รายงานแยก test/dev, คะแนน 0–4, evidence coverage, history accuracy, citations, clustered bootstrap 95%, API cost จริง/ก่อนหัก cache และเวลา p50/p95 ผลนี้มีข้อจำกัดจากการใช้ AI ตระกูลเดียวกันสร้าง/ตรวจ/ประเมิน ยังไม่ใช่การยืนยันคุณภาพโดยมนุษย์

ตรวจผลที่บันทึกไว้โดยไม่เรียกโมเดลเพิ่มด้วย `scripts/verify_study_results.py --stage pilot` หรือ `--stage final` ตรวจจำนวนคู่ คำอ้างจริง งบ tokens ประวัติจริงของแต่ละวิธี และการใช้ candidate/history เดียวกันใน ablation เมื่อผลครบจึงส่งออก Excel สำหรับกรอกคะแนนและหมายเหตุจากมนุษย์แยกจากคะแนน AI

CLI รุ่นเดิมด้านล่างยังเก็บไว้สำหรับ workflow 4 วิธีที่ใช้ human review; ไม่ใช่คำสั่งรอบปัจจุบัน สำเนา Notebook เดิมอยู่ใน `outputs/notebook_backups/pre_conversation_study/`

## เปิดใช้งาน

บนเครื่องนี้ติดตั้ง environment ไว้ใน `.venv` แล้ว เปิด `launch-jupyter.cmd` และเลือก Notebook ใน `notebooks/` ตามลำดับ ใช้ kernel **Thai RAG Lab**

ใช้ **PostgreSQL 16.15 + pgvector 0.8.6** แบบ native Windows แยกในโปรเจกต์ ที่ `127.0.0.1:55432` ฐานชื่อ `raglab` และ schema `raglab` รหัสฐานใหม่ถูกสร้างไว้ใน `.env` แล้ว PostgreSQL 18 เดิมที่พอร์ต 5432 ไม่ถูกแก้ไข

```powershell
.\.venv\Scripts\python.exe -m raglab db-status
.\.venv\Scripts\python.exe -m raglab local-db start
# หยุดเฉพาะฐานของโปรเจกต์เมื่อเลิกใช้งาน:
.\.venv\Scripts\python.exe -m raglab local-db stop
```

ข้อมูลฐานอยู่ใน `data/postgres/` และ runtime อยู่ใน `data/runtime/postgres/` การปิด Jupyter ไม่ได้หยุดฐานโดยอัตโนมัติ สำหรับเชื่อมผ่าน pgAdmin ใช้ host `127.0.0.1`, port `55432`, maintenance database `raglab`, username `raglab_owner` และรหัสจาก `DATABASE_URL` ใน `.env`

ติดตั้งบนเครื่องใหม่ด้วย Python 3.11 ขึ้นไป:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name thai-rag-lab --display-name "Thai RAG Lab"
Copy-Item .env.example .env
# ติดตั้ง PostgreSQL/pgvector ที่เข้าคู่กัน และสร้างฐานแยกในโปรเจกต์:
.\scripts\install-local-postgres.ps1
```

กรอก `OPENROUTER_API_KEY` ใน `.env` เท่านั้น ไม่ใส่ key ใน Notebook จากนั้นดาวน์โหลดเฉพาะ tokenizer (ไม่มี model weights):

```powershell
.\.venv\Scripts\python.exe -m raglab tokenizers
.\.venv\Scripts\python.exe -m raglab status
```

Notebook เริ่มต้นด้วย `RUN_API = False` และไม่ส่งข้อมูลออกเมื่อกด Run All ถ้ายังไม่เปิดค่านี้ ดูประมาณงบก่อนรัน เปลี่ยนเป็น `True` เฉพาะขั้นที่ต้องการประมวลผล

## ลำดับงาน

1. **01_prepare_corpus.ipynb** สกัดข้อความดิบและ render ทั้ง 294 หน้า → อ่านผ่าน vision → ตรวจภาพ/สูตร/ตาราง → freeze corpus → สร้าง embedding
2. **02_review_gold.ipynb** AI ร่าง glossary และคำถาม 150 ข้อ → คุณตรวจแหล่งอ้างอิงและข้อที่ตอบไม่ได้ → freeze ชุด dev 30 / test 120
3. **03_run_experiments.ipynb** รัน pilot และปรับค่าบน dev → lock test → รัน 4 วิธีและ ablation → ส่งออกแบบประเมินปิดชื่อวิธี
4. **04_analyze_results.ipynb** วิเคราะห์ retrieval ก่อน เมื่อคุณกรอกคะแนนคำตอบครบจึงวิเคราะห์ตัวชี้วัดหลักและเสนอวิธีสำหรับทำเว็บ

คำสั่ง CLI เทียบเท่า:

```powershell
.\.venv\Scripts\python.exe -m raglab prepare
.\.venv\Scripts\python.exe -m raglab vision --batch preparation-v1 --limit 3
# ตรวจ 3 หน้าแรก แล้วใช้ batch เดิมประมวลผลต่อ
.\.venv\Scripts\python.exe -m raglab vision --batch preparation-v1
.\.venv\Scripts\python.exe -m raglab freeze-corpus
.\.venv\Scripts\python.exe -m raglab embed --batch preparation-v1
.\.venv\Scripts\python.exe -m raglab glossary --batch preparation-v1
.\.venv\Scripts\python.exe -m raglab draft-gold --batch preparation-v1
# ตรวจ questions.jsonl และ glossary.jsonl ตาม Notebook 02
.\.venv\Scripts\python.exe -m raglab freeze-gold
.\.venv\Scripts\python.exe -m raglab estimate --questions 3
.\.venv\Scripts\python.exe -m raglab run --run-id pilot-v1 --batch evaluation-v1 --split dev --limit 3 --ablation
# ปรับ configuration บน dev ได้ และใช้ run ID ใหม่สำหรับ configuration ใหม่
.\.venv\Scripts\python.exe -m raglab lock-test
.\.venv\Scripts\python.exe -m raglab run --run-id test-v1 --batch evaluation-v1 --split test --ablation
.\.venv\Scripts\python.exe -m raglab blind-review --run-id test-v1
.\.venv\Scripts\python.exe -m raglab report --run-id test-v1 --preliminary
# กรอก blind_review.csv ครบแล้ว:
.\.venv\Scripts\python.exe -m raglab report --run-id test-v1
```

## การตรวจข้อมูล

ทุกหน้าต้องมี vision และ `reviewed=true` ก่อน freeze ไม่มีการใช้ข้อความ native ที่สูตรหายเป็นข้อมูลทดลองโดยอัตโนมัติ ใช้ `review_page()` ใน Notebook 01 เพื่อแก้ข้อมูลและยืนยันหน้าที่ตรวจแล้ว Resolve `issues`, `issue`, `uncertain` หลังแก้จุดที่อ่านผิด ไม่ลบรายการปัญหาเพียงเพื่อผ่านการตรวจ

Notebook 01 แสดงหน้าที่ต้องตรวจเพิ่มเติมครั้งละ 5 หน้า พร้อมภาพ ข้อความ สูตร ตัวแปร ตาราง และ JSON ครบทุกบล็อก ค่าเริ่มต้น `REVIEW_FILTER="native_below_85"` เลือกเฉพาะ native-text coverage ต่ำกว่า 85% ซึ่งเป็นตัวช่วยตรวจการตกหล่น ไม่ใช่ความแม่นยำหรือ confidence ของ OCR เปลี่ยนเป็น `all_flagged` เพื่อดูคำเตือนอื่นที่ไม่มีค่าเปอร์เซ็นต์ หลังตรวจครบชุด ตั้ง `APPROVE_BATCH=True` ในเซลล์บันทึก แล้วรันเซลล์เลือกหน้าซ้ำโดยคง `REVIEW_BATCH_START=0` เพื่อดูชุดถัดไป ระบบบันทึกเฉพาะ page_id ที่แสดง และปฏิเสธการอนุมัติหาก draft เปลี่ยนไปหลังแสดงภาพ การแสดงข้อมูลไม่เรียก API และไม่อนุมัติหน้าที่เหลือ

Glossary และคำถามเป็น JSONL ที่แก้ไขได้ใน `data/review/` ก่อนตั้ง `reviewed=true` ตรวจสูตร เลขยกกำลัง ตัวเลข หน่วย นิยาม และเงื่อนไขใช้จากภาพต้นฉบับ สำหรับ unanswerable ต้องตรวจทั้ง corpus ว่าไม่มีคำตอบจริง การแยก dev/test รวมคำถามที่ใช้หลักฐานเดียวกันไว้กลุ่มเดียว ถ้าแยก 30/120 ไม่ได้ โปรแกรมจะบอกให้แก้กลุ่ม ไม่แอบแยกเพื่อให้ครบจำนวน

ตารางที่ยาวถูกแบ่งตามแถวและแนบหัวตาราง/หน่วยซ้ำให้ **ทุกวิธี** สูตรไม่ถูกตัดกลางนิพจน์ M2 จึงได้ประโยชน์จากการเลือกหลักฐานประกอบจริง ไม่ได้อาศัย baseline ที่เสียโครงสร้างตั้งแต่ต้น

`dependencies` ใช้ local_id ของบล็อกในหน้าเดียวกัน หากนิยาม/หมายเหตุอยู่คนละหน้า ให้คุณใส่ source-unit ID เต็ม เช่น `0123456789abcdef.p0002.definition` ตอนตรวจ ระบบตรวจว่ามีบล็อกปลายทางอยู่ใน corpus จริงก่อน freeze ข้อมูลระหว่างตรวจถูก sync เข้า PostgreSQL และสั่งซ้ำได้ด้วย `raglab sync-prepared`

## วิธีและตัวควบคุม

ทุกระบบใช้ Qwen Embedding 8B 4096 มิติ, query instruction เดียวกัน, corpus เดียวกัน, answer model/prompt เดียวกัน และงบ evidence 4096 tokens ซึ่งนับหัวอ้างอิงด้วย Dense retrieval ใช้ **pgvector exact cosine** ผ่าน SQL function `raglab.match_chunks` ไม่มี ANN approximation เวกเตอร์เก็บเต็มใน `vector(4096)` และส่งออก `.npy` สำหรับตรวจย้อนกลับ/ย้ายข้อมูล NumPy ใช้คำนวณ redundancy ของ candidate

- **B0:** Dense top-50
- **B1:** Dense/BM25 อย่างละ 50 → RRF constant 60 น้ำหนัก .5/.5
- **M1:** ความจำเพาะ = mean IDF ของศัพท์ที่พบในคำถาม / log(N+1), clip ที่ 1; น้ำหนัก BM25 = .25 + .5 × ความจำเพาะ; คะแนน = .8 × normalized weighted RRF + .2 × IDF-weighted term coverage ถ้าไม่มีศัพท์ใช้ B1
- **M2:** คำถามย่อยไม่เกิน 4 → B1 → candidate seeds ไม่เกิน 100 → dependency bundles → exact-quote support → greedy coverage/relevance/redundancy ต่อ token โปรแกรมไม่ใช้ gold facets ในขั้นนี้
- **Ablation:** M1_no_adaptive, M1_no_terms, M2_rank, M2_mmr, M2_no_dependencies โดย rank/MMR ใช้ query decomposition, candidate universe และ dependency bundles เดียวกับ M2

M2 support เป็น **คะแนนประเมินจากโมเดล** ไม่ใช่ความจริงอ้างอิง โปรแกรมตรวจว่าคำอ้างมีอยู่จริง แต่ความหมายว่ารองรับคำตอบหรือไม่ต้องตรวจในงานประเมินมนุษย์

## ผลประเมินและการเลือกวิธี

Recall@5/10 และ nDCG@5/10 ใช้ source-unit qrels ของคำตอบอ้างอิงที่ตรวจแล้ว ไม่ใช่คำตัดสินความเกี่ยวข้องแบบ exhaustive ของทั้ง corpus คำอ้างที่จำเป็นต้องอยู่ใน retrieved chunks จึงนับว่าพบหลักฐาน และ unit ซ้ำไม่เพิ่มคะแนน คำถาม unanswerable ไม่มีคะแนน retrieval เหล่านี้ แต่รวมอยู่ในการประเมินคำตอบ 0–4

สำหรับ M2 และตัวควบคุม การจัดอันดับรายงานลำดับหลักฐานที่เลือกเข้าจริงก่อน แล้วตามด้วย candidate ที่ยังไม่ได้เลือกตาม RRF เก็บ `candidate_ranking` เดิมและ exact quotes ของ support judgement ไว้ใน trace เพื่อแยกผลของการค้น candidate ออกจากการเลือกชุดหลักฐาน

คะแนนหลักใน `blind_review.csv`: 0 ผิด/ไม่ตอบแม้มีหลักฐาน, 1 ผิดหรือขาดส่วนสำคัญมาก, 2 ถูกบางส่วน, 3 ถูกเกือบครบ, 4 ถูกและครบโดยมีหลักฐาน (สำหรับ unanswerable: การยอมรับว่าไม่มีข้อมูลพร้อมไม่แต่งคำตอบได้ 4) ตรวจการอ้างอิงและจำนวน unsupported claims แยกจากคะแนนหลัก

ช่วงความเชื่อมั่นใช้ paired bootstrap **ระดับกลุ่มหลักฐาน** 5000 รอบเพื่อรักษาความสัมพันธ์ของคำถาม คุณภาพที่แยกไม่ได้จากช่วงความเชื่อมั่นให้พิจารณาต้นทุนและเวลา ผลเป็นการศึกษาใน corpus เดียวและผู้ตรวจหนึ่งคน ไม่อ้างว่าชนะทุกโดเมน

`elapsed_seconds` คือเวลาที่วัดจริงในรอบนั้น และมี cache-hit count ประกอบ `estimated_uncached_seconds` เป็นการประมาณจากเวลาของ API ที่บันทึกไว้ ไม่ใช่การยิง API ใหม่เพื่อ benchmark ต้นทุนจริง (`paid_cost_usd`) แยกจากต้นทุนหากประมวลผลคำขอซ้ำทั้งหมด (`logical_cost_usd`) ดังนั้นการรัน cache ครั้งที่สองไม่ถูกตีความว่า API ถูกและเร็วขึ้นโดยธรรมชาติ

## งบ Cache และข้อมูลที่เก็บ

PostgreSQL เก็บ cache, ledger, corpus รุ่นที่ freeze แล้ว, page metadata, chunks/เวกเตอร์, gold และผลทดลองใน schema `raglab` ตาม `sql/001_raglab.sql` เก็บ model/provider, request hash, usage, cost และ phase ใช้ batch ID เดิมเมื่อ resume เพดานต่อ batch เริ่มต้น US$10 การสำรองงบใช้ advisory transaction lock เพื่อป้องกันหลาย Notebook จองงบพร้อมกัน หาก network timeout จะเก็บยอดสำรองไว้ เพราะคำขออาจถูกคิดเงินแล้ว หาก API ไม่คืน billing cost จะบันทึกยอดสำรองพร้อมป้าย estimated

ไฟล์ PDF, ภาพหน้า, ข้อความดิบ/normalized, JSONL ที่ใช้ตรวจ และไฟล์ส่งออกผลยังเก็บใน workspace ส่วน SQLite ใช้เฉพาะ fixture ของ unit tests ที่ไม่เชื่อมเครือข่าย

อัตราใน `config.json` เป็นเพดานประมาณแบบเผื่อ ไม่ใช่ราคาที่รับรองจากผู้ให้บริการ สามารถตั้งใหม่ตามราคาที่บัญชีคุณได้รับ ตัวจำกัดนี้ตรวจยอดที่ทราบ/สำรองก่อนส่งคำขอ ไม่ใช่การตั้งวงเงินที่บัญชี OpenRouter การเปลี่ยน batch ID เป็นการเริ่มเพดานใหม่ ตรวจ ledger รวมด้วยคำสั่ง `raglab ledger`

Pilot ที่เตรียมไว้เลือกข้อความทั่วไป, ตาราง Krejcie/Morgan (PDF หน้า 14 ของบท 3) และสูตร KR-20/KR-21 (PDF หน้า 21 ของบท 5) รันด้วย `python scripts/run_vision_pilot.py` หากพบ HTTP 402 ให้ตรวจเครดิตและ spending limit ของ key ที่ OpenRouter แล้วรันคำสั่งเดิมต่อ ข้อมูลและ cache ที่ได้แล้วจะไม่ถูกประมวลผลซ้ำ หน้าที่อ่านแล้วก็ยังต้องให้คุณตรวจ

หลังตรวจ pilot แล้ว รันหน้าที่เหลือพร้อมกัน 6 หน้าได้ด้วย `.\.venv\Scripts\python.exe scripts/run_vision_batch.py --workers 6` ใช้ batch `preparation-v1` เดิม บันทึกความคืบหน้าใน `outputs/preparation/vision_progress.json` และคิวตรวจใน `review_queue.csv`/`.jsonl` ภายในไดเรกทอรีเดียวกัน สคริปต์ไม่อนุมัติหน้าที่ยังไม่ได้ตรวจ และหยุดจ่ายคำขอใหม่เมื่อถึงเพดานงบ หากต้องการหยุดอย่างรอคำขอที่กำลังทำให้จบ ให้สร้างไฟล์ `outputs/preparation/STOP_VISION_BATCH` แล้วนำไฟล์นี้ออกก่อนเริ่มต่อ

การอ่านภาพรุ่น v3 ใช้คำสั่งภาษาไทยและให้โมเดลถอดจากภาพโดยตรง เก็บ raw/normalized ต้นฉบับครบไว้ตรวจเทียบในเครื่อง เพราะการทดลองส่งข้อความ PDF คู่กับภาพทำให้โมเดลคัดลอกอักขระฟอนต์เสียและถอดย่อหน้าซ้ำ แม้เปลี่ยนคำสั่งแล้ว ไม่มีการเดาว่า private-use glyph คืออักษรใด ผลที่คัดลอก glyph/placeholder ยังไม่ผ่านการตรวจ โปรแกรมเตือนเมื่อพบลำดับอักขระ 5 ตัวจาก native text ในผลอ่านภาพน้อยกว่า 85% คำเตือนนี้ช่วยหาเนื้อหาที่อาจตกหล่น ไม่ใช่คะแนนความถูกต้อง เพราะลำดับสูตร ฟอนต์ และตารางของ native text ก็ผิดได้ `--repair-drafts` อ่านใหม่เฉพาะ draft ที่ยังไม่อนุมัติจากวิธีส่งข้อมูลรุ่นเดิม พร้อมเก็บฉบับก่อนแก้ไว้ ตรวจหน้าที่เหลือใน Notebook 01 โดยเลือก `REVIEW_INDEX` หรือ `REVIEW_PAGE_ID`

ตั้ง `OPENROUTER_VISION_PROVIDERS` เพื่อจำกัดผู้ให้บริการสำหรับงานอ่านภาพโดยเฉพาะ ค่านี้ไม่เปลี่ยนเส้นทาง embedding/answer หากว่างจะใช้ `OPENROUTER_PROVIDERS` ตามเดิม บันทึกชื่อผู้ให้บริการจริงและ input policy ใน metadata รายหน้า ต้องยืนยันการส่งเนื้อหาให้ผู้ให้บริการที่เลือกเมื่อระบบตรวจอนุมัติร้องขอ

Cache key รวม input, model, provider routing, config, prompt version และ corpus namespace Corpus/gold/index มี hash ตรวจการเปลี่ยนข้อมูล Model API อาจเปลี่ยน backend ได้ จึงบันทึก provider ที่ตอบทุกครั้ง ถ้าต้องตรึง provider ตั้ง `OPENROUTER_PROVIDERS` แล้ว freeze configuration ของการทดลองใหม่

คำขอที่สำเร็จเก็บ prompt/schema ที่ส่งจริงใน cache พร้อม hash ของภาพ (ไม่เก็บ key) การรันทดลองมีสำเนา Python module และ hash ของ source code และ test lock ตรวจ code hash ด้วย ข้อมูล corpus ที่ freeze เก็บ snapshot ของการตรวจรายหน้าไว้ ส่วน draft ที่อ่านใหม่ถูกเก็บเป็นเวอร์ชันเดิมก่อนแก้ไข การอ่านภาพและการยืนยันหน้าใช้ file lock เพื่อไม่เขียนทับการตรวจของคุณระหว่าง batch

## การตรวจโค้ด

หลัง OCR จบ ให้รัน `.\.venv\Scripts\python.exe scripts/summarize_preparation.py` เพื่อรวมสถานะ draft ปัจจุบัน คิวตรวจ และค่าใช้จ่ายใน `outputs/preparation/summary.json` กับ `page_audit.jsonl` โดยไม่เรียก API รายงานนี้แยกข้อผิดพลาดเดิมของ batch ออกจาก draft ที่กู้จาก cache หรือแก้จากต้นฉบับแล้ว และแยกยอดที่ API แจ้งจริงจากวงเงินที่ยังสำรองไว้ของคำขอที่ถูกขัดจังหวะ

หน้าที่แก้ด้วยการตรวจภาพและข้อความ PDF มี `vision_meta.origin` ระบุที่มา พร้อม hash ต้นฉบับ และยังไม่เป็นหน้าที่มนุษย์ตรวจรับ สคริปต์ `repair_*_drafts.py` บันทึกการแก้เฉพาะหน้าที่ระบุไว้ ไม่เรียก API เก็บ draft ก่อนแก้ใน `review_history/` และไม่ถือว่าการผ่าน schema ยืนยันความถูกต้องของ OCR เปิด Notebook 01 ตรวจคิวครั้งละ 25 แถวด้วย `REVIEW_QUEUE_START` และตรวจการเชื่อมสูตรกับนิยามตัวแปรก่อนอนุมัติ

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/verify_postgres.py
.\.venv\Scripts\python.exe scripts/verify_notebooks.py
```

ชุดทดสอบใช้ fixture ที่ระบุชัดเพื่อพิสูจน์พฤติกรรมโค้ด และไม่เขียนผลจำลองลง `outputs/runs/` ผลทดสอบเหล่านี้ไม่ใช่ผลว่า M1/M2 ชนะ baseline

การตรวจ PostgreSQL ใช้ฐานทดสอบชั่วคราวบน instance ของโปรเจกต์ และลบเฉพาะฐานที่สร้างในครั้งนั้น ทดสอบ vector 4096 มิติ, SQL cosine, cache JSON ภาษาไทย, การจองงบพร้อมกัน และการบันทึก gold/ผล ไม่เขียน fixture ลงฐานวิจัยจริง รายการเวอร์ชัน Python อยู่ใน `requirements-lock.txt` และแพ็กเกจ PostgreSQL อยู่ใน `data/runtime/postgres-packages.json`

## ขอบเขตระยะนี้

เก็บ interface `retrieve(query, context_budget)` และ `answer(query, evidence, client)` ให้ย้ายไปใช้เว็บได้ Schema และ SQL function ใช้ PostgreSQL/pgvector เช่นเดียวกับ Supabase การนำขึ้น Supabase, RLS และสิทธิ์ผู้ใช้เป็นระยะถัดไป คำสั่ง `db-init` จำกัดให้ใช้กับฐาน local ชื่อ raglab เท่านั้น จึงไม่ apply ไป cloud โดยอัตโนมัติ เวกเตอร์ 4096 มิติใช้ exact search รอบนี้ เพราะ HNSW รองรับ vector สูงสุด 2000 มิติ และ halfvec สูงสุด 4000 มิติ

ส่วนประกอบการปรับน้ำหนักและการเลือก coverage มีงานเดิม เป้าหมายเป็น contribution เชิงประยุกต์กับศัพท์ภาษาไทยและโครงสร้างหลักฐานของตำรา:

- [QuDAR](https://aclanthology.org/2026.acl-long.1791/)
- [Sub-Question Coverage](https://arxiv.org/abs/2410.15531/)
- [GeoRAG: Information Demand Coverage Optimization](https://arxiv.org/abs/2606.29328)
- [Qwen Embedding instructions](https://huggingface.co/Qwen/Qwen3-Embedding-8B)
- [OpenRouter Embeddings](https://openrouter.ai/docs/api_reference/embeddings)
- [pgvector: exact search, index limits and conda-forge installation](https://github.com/pgvector/pgvector)

ข้อมูลจริงและผลทดลองอยู่ใน `data/` และ `outputs/` ซึ่งถูก git-ignore หนังสือเดิมคงอยู่ใน `book/`
