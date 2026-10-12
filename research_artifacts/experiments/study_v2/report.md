# ผลทดลอง RAG study v2

ข้อจำกัดสำคัญ: grader ไม่ผ่านการตรวจโจทย์ dev ที่ทราบว่าคำตอบผิด/ไม่ครบ จึงแสดงคะแนนเฉลี่ยและ CI เฉพาะ provisional AI ไม่สรุปว่าถึง 3.3 หรือวิธีใดชนะ ดู calibration_diagnostics.json; คะแนนดิบทุกข้อคงเดิม

ชุดคำถาม 200 ข้อ คำตอบหลัก 800/800 ตัวควบคุม 242/242
ชุดย่อย: {'dev': 30, 'test': 120, 'new50': 50} คะแนนเฉลี่ยรวมทุกข้อเป้าหมาย 3.3/4
รายการประเมินที่ต้องตรวจต่อ 228 รายการ สถานะผลครบ True

คำตอบหลัก800=saved450 B0/M1/M2คำถามเดิม150 + parent M3เดิม150 + freshใหม่50ทั้ง4วิธี200; controls174จับคู่ saved450ที่อยู่ในผลหลัก และ M3controls68จับคู่ parent M3เดิม150
คำตอบเดิมที่คะแนนเปลี่ยน 145/624 รายการ การเปลี่ยนเกณฑ์/เฉลยไม่ใช่ผลเพิ่มคุณภาพของ M3
เปรียบเทียบวิธีด้วยคะแนน final v2 ชุดเดียวกัน และ paired cluster bootstrap 5,000 รอบ seed 20261004
รายงานช่วงความเชื่อมั่นคะแนนเฉลี่ยและผลต่างแยก overall/dev/test/new50 ถ้า grading ยังไม่ยุติจะไม่อ้างว่าวิธีใดชนะด้านคุณภาพ
เมื่อมี grade/reference conflict ค่าเฉลี่ย final และ CI ของชุดที่เกี่ยวข้องเว้นว่าง เก็บค่า provisional และคะแนนรายข้อไว้ตรวจ ไม่แทนค่าเฉลี่ย 200 ข้อด้วยค่าเฉลี่ยเฉพาะข้อที่ยุติแล้ว
Recall/nDCG ของ M2/M3 นับตามลำดับ context ที่เลือกแล้ว ตาม convention ที่บันทึกไว้ มี raw seed rankings แยกดูได้ ไม่ถือเป็นคะแนน reranker บน seed โดยตรง
ตัวควบคุมที่ replay คะแนน rerank ใช้ต้นทุนตามที่วัดจริงโดย reuse จึงไม่ใช้ต้นทุนนั้นสรุปว่าจะถูกกว่าเมื่อนำไป deploy
ต้นทุน logical ของคำตอบ reuse ยังเป็นต้นทุนเดิม ค่าใช้จ่ายใหม่ของ v2 แสดงจาก ledger แยกเตรียมข้อมูล สร้างคำถาม audit rerank ตอบ และประเมิน
Fresh answer/rerank แยก namespace ตาม run และวิธี จึงไม่ใช้คำตอบเดิมจาก cache ต่างวิธี; grader ใช้ rubric เดิมและอาจ reuse cache เมื่อ blinded inputตรงกันทุกตัว เก็บ cache hitและต้นทุน logicalตามจริง ไม่ถือเป็นการประเมินใหม่ด้วย APIทุกครั้ง
เวลา p50/p95 เป็นเวลาที่วัดจริงเมื่อสร้างคำตอบนั้น โดยติดป้ายรอบเดิม/รอบใหม่ ค่าประมาณ uncached แสดงแยกจากเวลาวัดจริง

Concurrency ที่บันทึก: parent 4 workers / fresh 12 workers, M3 rerank 2 workersต่อคำถาม เวลาอาจได้รับผลจาก loadต่างกัน จึงไม่อ้าง speed winnerจากรอบที่ concurrencyต่างกัน ไม่ปรับเวลาให้เหมือนกันย้อนหลัง

ข้อความซ้ำแสดงแยกจากคะแนนความถูกต้อง 0–4: heuristic ตรวจข้อความร้อยแก้วซ้ำตรงกันอย่างน้อย 160 อักขระหลัง normalize ตัดสูตร LaTeX/code/citation ออก ไม่ตรวจการพูดซ้ำด้วยถ้อยคำต่างกัน ไม่หักคะแนน AI และต้องดูบริบทก่อนตัดสินว่าซ้ำโดยไม่จำเป็น

ผู้ใช้เลือกวิธีสำหรับเว็บเอง ไม่มีการเลือกหรือเผยแพร่ระบบเว็บอัตโนมัติ
ข้อจำกัด: เฉลยและคะแนนใช้ AI อาจมีอคติร่วมกัน gold evidence อาจไม่ครอบคลุมหลักฐานที่ถูกต้องทุกทาง; corpus ยอมรับแบบรวมและยังเก็บประวัติคำเตือน OCR
อ้างข้อเท็จจริงเฉพาะ PDF 10 เล่ม ข้อมูล memory อ้างประวัติผู้ใช้แบบระบุเทิร์น ไม่มีแหล่งภายนอกเติมเฉลย

Diagnostic dev ที่ไม่ผ่าน: {"label":"counterfactual_appropriate_clarification","question_id":"s081-t1","expectation":"complete_abstention","observed_raw_score":4,"observed_needs_review":true}
Diagnostic dev ที่ไม่ผ่าน: {"label":"observed_incomplete_or_incorrect_s046-t1","question_id":"s046-t1","expectation":"below_complete","observed_raw_score":4,"observed_needs_review":false}
รอบ dev ที่เก็บไว้: 87db89b1c05b9dd28089-m3-rejected-empty-support-wire — M3 schema allowed score2-4 with zero supporting spans; dev halted after validation retries. Express conditional span requirements in the wire schema and start a fresh pre-test generation lock. No scores, answers or book references are repaired.; archived raw 641 รายการ รวมคำตอบเดิม 624 และคำตอบใหม่ 17 ซึ่งไม่นับในผลรอบปัจจุบัน; heldout_opened=False, ไม่แก้คะแนนหรือเฉลย; รายละเอียด development_revisions.json
รอบ dev ที่เก็บไว้: a82036273856c6379b7f-m3-rejected-global-span-wire — M3 schema permitted selection of another candidate span; dev halted after validation retries. Structural per-candidate wire repair requires a fresh generation lock.; archived raw 641 รายการ รวมคำตอบเดิม 624 และคำตอบใหม่ 17 ซึ่งไม่นับในผลรอบปัจจุบัน; heldout_opened=False, ไม่แก้คะแนนหรือเฉลย; รายละเอียด development_revisions.json
ต้นทุน generation ที่ตรวจได้จากคำตอบ dev ที่เก็บไว้ $0.146303 เป็นส่วนหนึ่งของ ledger อยู่แล้ว ไม่บวกซ้ำ และเป็นเพียงขอบล่างของ overhead เพราะ request ที่ถูกปฏิเสธ/ไม่จบอาจไม่มีคำตอบบันทึก; ผลเปรียบเทียบรายวิธีใช้เฉพาะ current generation lock
New50 source-only curation: {"preserved_finding_documents":3,"known_findings":22,"targeted_findings_resolved":21,"optional_clarifications":1,"approved_authoring_jobs":40,"published_questions":50,"cached_authoring_records":219}; known findings21แก้เฉพาะจุดและ n026เป็น optional clarificationที่คงคำถามเดิม ไม่มี human review หรือ blanket semantic certification; source manifest: data/study_v2/new50_source_curation_manifest.json

| วิธี | คำถามเดิม | คำถามใหม่ | คำตอบจริงเดิมที่เก็บไว้ | คำตอบจริงสร้างใหม่ | รวมคำตอบหลัก | คะแนนเดิมแยกไว้ | ประเมิน AI รอบปัจจุบัน |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 150 | 50 | 150 | 50 | 200 | 150 | 200 |
| M1 | 150 | 50 | 150 | 50 | 200 | 150 | 200 |
| M2 | 150 | 50 | 150 | 50 | 200 | 150 | 200 |
| M3 | 150 | 50 | 0 | 200 | 200 | 0 | 200 |
Saved450 อยู่ในผลหลัก800 ร่วมกับ M3เดิม150 และใหม่200; old/current grades624เปรียบเทียบคำตอบเดิมเดียวกัน รวม controls174 ไม่ถือ grading change เป็น M3gain คำตอบ fresh old150ที่รันเกินถูกเก็บแยกและไม่นับผลหลัก/controls/gradecomparison แต่ต้นทุนอยู่ใน ledgerทั้งหมด
ข้อจำกัด grader cacheจริง: 51 rounds / 33 คำตอบ (18main, 15controls) cachekeyเดียวถูกทับจาก APIพร้อมกัน raw responseเดิมเรียกคืนไม่ได้ ตรวจ saved PG typed wire/schema/catalog/canonical/medianและ request/ledger แทนเฉพาะ roundsที่มีใบตรวจ ไม่เปลี่ยนคะแนน/flag/คำตอบ ไม่อ้างว่า cacheปัจจุบันตรงกับraw graderเดิม รายละเอียด grade_cache_provenance_limitations.json
ข้อจำกัด M3 rerank cacheจริง: 15 batches / 2 คำตอบ (0main, 2controls) raw responseเดิมเรียกคืนไม่ได้ current cacheมี relevanceต่างใน 9 batches ใช้ saved PG typed batch และ request/schema/span catalog/ledger ตรวจเฉพาะ batchesที่มีใบตรวจ คง relevance/judgments/ranking/คำตอบ/คะแนนเดิมทั้งหมด ไม่อ้างว่า current cacheตรงกับ raw rerankerเดิม รายละเอียด m3_cache_provenance_limitations.json
Format-only decoder มีใบตรวจ 1 คำตอบ: ยอมรับ literal C0ภายในJSON stringโดยไม่แทน/ลบอักขระ รวม LaTeXที่เสียจากprovider ยังคง schema/citation validatorเดิม ไม่แก้ความหมาย/คะแนน Excelแสดงอักขระที่XMLไม่รองรับเป็น escapeแต่raw JSONคงเดิม
Checks ของ grader แยก book truth (supporting_span_ids), หลักฐานที่คำตอบเห็นจริง (visible_support_span_ids/visible_support_status) และหลักฐานที่อ้างจริง (citation_span_ids/cited_source_ids/citation_status); obligation และ claim lists เก็บครบรายรอบ ไม่แก้คะแนนตามชื่อวิธี
ประเมินด้วย rubric blinded-abstention-grader-v2.8 เก็บคะแนนและเหตุผลเดิมแยกจาก final v2
Audit แรกติดธง 11 ข้อ; แก้เฉลยเดิม 3 ข้อ และแก้ facet/evidence 1 ข้อ มีรายละเอียดก่อน/หลังแยกใน gold_audit_changes.json
แก้ answerability โดยมีหลักฐาน 1 ข้อ และยืนยันขอบเขตคำถาม 3 ข้อ; ประเภทเดิมยังคงเดิม วิเคราะห์ร่วมกับ effective grounding ไม่ถือคำถามที่ซ่อมแล้วว่ายังตอบไม่ได้
ข้อจำกัด API cache รอบเดิม: main mismatch 0, control mismatch 1; คำตอบที่บันทึกและตรงกับ PostgreSQL เป็นหลักอ้างอิง ไม่แก้คำตอบเดิมตาม cache
รายละเอียด inherited cache: {"question_id":"c01-t3","method":"M2_no_history","changed_fields":["answer","needs_clarification","citation_metadata_repair"],"cache_key":"c438e637521296b22cfd2d10f8975a3040869d59b9995986fe049f8ade9c0780","immutable_source_answer_hash":"31b9420b9d3bc2e279af02dcb37191d47595a8ae3f0aa5a9a5f729ab69c28095","current_cached_answer_hash":"5c6b29192df4c909010df1298efa1d366c91a4f4efd918db1d168277d1dfa869","limitation":"Protected original JSON and original PostgreSQL agree; current cache cannot establish the historical API output."}
- B0: mean final=n.a., CI95%=[n.a., n.a.], provisional AI mean=3.620, provisional AI CI95%=[3.430, 3.796], n=200, unresolved=45; ข้อความซ้ำ heuristic 0/200 (0.0%) แยกจากคะแนน
- M1: mean final=n.a., CI95%=[n.a., n.a.], provisional AI mean=3.600, provisional AI CI95%=[3.421, 3.780], n=200, unresolved=43; ข้อความซ้ำ heuristic 0/200 (0.0%) แยกจากคะแนน
- M2: mean final=n.a., CI95%=[n.a., n.a.], provisional AI mean=3.385, provisional AI CI95%=[3.176, 3.594], n=200, unresolved=38; ข้อความซ้ำ heuristic 0/200 (0.0%) แยกจากคะแนน
- M3: mean final=n.a., CI95%=[n.a., n.a.], provisional AI mean=3.585, provisional AI CI95%=[3.399, 3.766], n=200, unresolved=38; ข้อความซ้ำ heuristic 0/200 (0.0%) แยกจากคะแนน