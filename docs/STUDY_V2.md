# การทดลอง RAG รุ่น 2

เปรียบเทียบ B0, M1, M2 และ M3 บน 200 Q/A โดยใช้ corpus 294 หน้าและ embedding 3,157 ชิ้นเดิม ไม่ทำ OCR หรือ embedding ใหม่ ข้อเท็จจริงทางวิชาการอ้างเฉพาะหนังสือ ส่วนข้อมูลส่วนตัวในบทสนทนาเป็นข้อมูลทดสอบที่ผู้ใช้กำหนดในเทิร์นจริง

M3 ดึง Dense/BM25 อย่างละ 50 อันดับ รวมด้วย RRF 60 น้ำหนัก 0.5/0.5 แล้วใช้ Qwen รุ่นเดิมประเมิน 50 candidate ครั้งละ 5 รายการ พร้อมกันไม่เกิน 2 คำขอต่อคำถาม เก็บ span ที่อ้างจริง และเลือกตามคะแนนพร้อมบริบทของสูตร ตาราง ภาพ และ dependencies ภายใต้งบหลักฐาน 4,096 tokens การตัดบริบทข้างเคียงต้องไม่ตัดส่วนหลักหรือแถวตารางกลางส่วน History/memory ใช้งบ 2,048 tokens และแยก run/method/conversation

คำตอบที่เปรียบเทียบเป็นผลจริงที่แต่ละวิธีสร้างเอง ไม่มีโมเดลอื่นซ่อมคำตอบ ไม่มีเฉลยหรือคำตอบของคู่แข่งเข้า retrieval/reranker/answer และไม่เลือกคำตอบจากคะแนนประเมิน ผู้ประเมินทำงานภายหลังแบบแยกข้อมูล ไม่ส่งข้อเสนอหรือคะแนนกลับไปช่วยตอบ การลองแก้โครงสร้างรหัสใน dev ก่อนล็อกเวอร์ชันไม่ใช่การแก้เนื้อหาคำตอบที่ใช้วัดผล

คำถามเดิม 150 ข้อ คำตอบหลักเดิม 450 รายการ และ Excel เดิมถูกเก็บไว้ครบ การตรวจเฉลยใช้ชั้นข้อมูลใหม่ที่ไม่มีคำตอบผู้แข่งขัน กรณี OCR ขัดกับต้นฉบับเก็บหลักฐานภาพและข้อความที่ตรวจแยกจาก corpus พร้อมระบุว่าเป็นการตรวจโดย AI การตรวจคะแนนใช้ prompt/cache สองชุดที่ไม่เห็นชื่อวิธี คะแนนเก่า หรือเป้าหมาย 3.3 และใช้รอบตัดสินกับมัธยฐานสามคะแนนเมื่อผลต่างกันหรือขัดแย้ง

ผลหลักต้องครบ 800 คำตอบ: ใช้คำตอบเดิม B0/M1/M2 วิธีละ 150 ข้อ รวม 450 คำตอบ แล้วเพิ่ม M3 บนข้อเดิม 150 ข้อ และทั้งสี่วิธีบนข้อใหม่ 50 ข้อ รวมคำตอบที่เพิ่ม 350 รายการ ผู้ใช้ยืนยันให้เริ่มนับจาก 450 คำตอบที่ทำเสร็จแล้ว คำตอบเดิมเป็นผลจริงที่แต่ละวิธีสร้างเอง ไม่ใช่ข้อมูลที่ส่งให้ M3 ช่วยตอบ การสร้างคำตอบใหม่ใช้ cache และ history แยกตาม run/method/conversation

ผลควบคุมเดิม 174 รายการจับคู่กับคำตอบเดิมของ run เดิมที่นำมาใช้ในผลหลัก ส่วนผลควบคุม M3 ใหม่ 68 รายการจับคู่กับ M3 dev ของ run ที่ล็อกไว้ คะแนนรวม 200 ข้อเป็นเป้าหมายเลือกวิธีสำหรับงานนี้ และรายงาน dev 30 / test 120 / new50 แยกกัน ข้อใหม่สร้างหลังล็อกการพัฒนาและไม่ใช้ปรับวิธีย้อนกลับ หากยังมีข้อขัดแย้งในเฉลยหรือการประเมิน รายงานจะแสดงสถานะชั่วคราวโดยไม่ประกาศผ่านเป้าหมาย

มีคำตอบเดิมที่เผลอสร้างซ้ำ 97 รายการจากการตีความ old150 ผิด งานนี้ถูกหยุดเมื่อผู้ใช้แก้ความเข้าใจ ผลซ้ำเก็บไว้แยกโดยไม่เลือกจากคะแนนและไม่ใช้ในผลหลัก 800 รายการ ค่าใช้จ่ายและยอดสำรองทั้งหมดของงานนี้ยังอยู่ใน ledger รวม การเลือกผลหลักใช้ชั้นข้อมูล final_selection.json แยกจาก manifest ของงานที่เริ่มไปแล้ว

## การรันต่อและตรวจผล

ใช้ Python ใน `.venv` และ key จาก `.env` เท่านั้น เพดานรวม US$30 ใช้ ledger `preparation-v1` รวมงานเดิมและยอดสำรองที่ยังไม่ยืนยัน ระบบประมาณต้นทุนจาก pilot เผื่อ 50% และหยุดพร้อม checkpoint เมื่อเครดิตหรืองบไม่พอ

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py preflight
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py audit
# ตรวจภาพต้นฉบับสำหรับข้อขัดแย้งก่อน resolve
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py resolve
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py reuse
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py pilot
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py pilot-grade
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py forecast
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py dev
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py ablations
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py history-off
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py lock
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py questions
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py freeze
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py test
# ประเมินคำตอบเดิมที่นำมาใช้ต่อ เก็บคะแนนเก่า/ใหม่บนคำตอบเดียวกัน
.\.venv\Scripts\python.exe -X utf8 scripts/regrade_legacy_study_v2.py
# run แยกเฉพาะข้อใหม่ 50 ข้อ × 4 วิธี = 200 คำตอบ
.\.venv\Scripts\python.exe -X utf8 scripts/run_fresh_baselines_v2.py prepare --workers 12
.\.venv\Scripts\python.exe -X utf8 scripts/run_fresh_baselines_v2.py new50 --workers 12
.\.venv\Scripts\python.exe -X utf8 scripts/study_v2_final_projection.py
.\.venv\Scripts\python.exe -X utf8 scripts/verify_study_v2_final_projection.py
.\.venv\Scripts\python.exe -X utf8 scripts/run_study_v2.py report
.\.venv\Scripts\python.exe -X utf8 scripts/verify_study_v2_reports.py
```

แต่ละ stage รันต่อจาก checkpoint ได้ คำตอบที่บันทึกแล้วไม่ถูกสร้างใหม่ การเปลี่ยน source/config/prompt หลังล็อกถูกปฏิเสธ ข้อมูล PostgreSQL และ JSONL เก็บคำตอบจริง ประวัติ หลักฐาน ลำดับอันดับ tokens และต้นทุนไว้ตรวจย้อนกลับ

Notebook อยู่ใน `notebooks/study_v2/` และสำเนาส่งมอบใน `outputs/study_v2/notebooks/` โดย `RUN_API=False` เป็นค่าเริ่มต้น กด Run All เพื่ออ่านข้อมูลที่บันทึกไว้ได้ การรัน API ต้องเลือก stage ชัดเจน

ผล JSONL/CSV รายงานและกราฟอยู่ใน `outputs/study_v2/` ส่วน Excel รุ่นใหม่ใช้ชื่อ `RAG_v2_200_QA_800_answers_review.xlsx` แยกจาก Excel เดิม มีช่องให้ผู้ใช้ตรวจคะแนนและเลือกวิธีทำเว็บ ผลทุกส่วนระบุ **AI evaluated / ยังไม่ตรวจโดยมนุษย์** การเลือกวิธีและพัฒนาเว็บ/Supabase เป็นระยะถัดไป

## การแก้ในช่วงพัฒนาโดยรักษาคำตอบจริง

Pilot พบผู้ประเมินพิมพ์คำอ้างแบบย่อและสลับรหัส unit/chunk จึงเปลี่ยนเฉพาะรูปแบบหลักฐานของผู้ประเมินให้เลือก span ID จากข้อความที่มีอยู่จริง เก็บผลดิบและคะแนน pilot รุ่นก่อนแยกไว้ใน development_revisions และ PostgreSQL ไม่แก้คำตอบหรือเลือกคะแนนสูงกว่า การแก้ก่อน test lock รักษา run ID ของการสร้างคำตอบได้เฉพาะเมื่อ hash ของโค้ดสร้างคำตอบ ค้นคืน โมเดล provider corpus เฉลย และ configuration ยังตรงกับ lock ที่เก็บไว้ ทั้ง lock รุ่นใหม่และ source snapshot มี hash ครบ และการเปลี่ยนหลัง test lock ยังคงถูกปฏิเสธ

Dev ของ M3 รุ่นแรกหยุดเพราะโมเดลเลือก span ของ candidate อื่น จึงแยก enum ของ span ตาม candidate ใน schema รุ่น `m3-pointwise-v2.1` และพบอีกกรณีที่ส่งคะแนน 2–4 แต่ span ว่าง จึงเพิ่มข้อบังคับตามคะแนนไว้ใน schema รุ่นถัดไป โดยคงอัลกอริทึมและเกณฑ์ relevance เดิม การเปลี่ยนโค้ดค้นคืนเริ่ม generation run ใหม่ก่อนเปิด test/new50 และเก็บคำตอบ M3 dev รุ่นก่อนแยกไว้ใน development_revisions กับ PostgreSQL ไม่ใช้ปะปนในผลหลักและไม่เลือกจากคะแนน

กำหนด run คำตอบบนข้อใหม่ 50 ข้อให้ทำงานพร้อมกันได้ 12 คำถาม เพื่อลดเวลารอ API โดยไม่เปลี่ยนโมเดล prompt วิธีค้นคืน หรืองบ tokens การจัดอันดับ M3 ยังคงพร้อมกันไม่เกินสองคำขอต่อคำถาม Parent M3 ใช้การทำงานพร้อมกันสี่คำถามตาม lock เดิม รายงานแยกค่า concurrency ตาม run และไม่ใช้ความเร็วที่วัดต่างเงื่อนไขนี้สรุปว่าวิธีใดเร็วกว่า

ข้อจำกัดการตรวจคุณภาพของ grader และการระงับข้อสรุปคะแนนอธิบายเพิ่มเติมใน `STUDY_V2_GRADER_LIMITATION.md`
