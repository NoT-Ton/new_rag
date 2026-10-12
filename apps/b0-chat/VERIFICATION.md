# ผลตรวจ B0 Chat — 4 ตุลาคม 2026

ทำและทดสอบใน `D:\research\new_rag\b0-chat` พร้อมรัน production build ที่ http://127.0.0.1:3100

| การตรวจ | ผล |
|---|---|
| TypeScript typecheck | ผ่าน |
| Next.js production build | ผ่าน; API เป็น Node functions |
| Tokenizer / B0 packing / dialogue / citation + OpenRouter SDK transport | 14 tests ผ่าน |
| PostgreSQL integration ใน b0_chat_test | 9 tests ผ่าน |
| Production HTTP + desktop/mobile UI | 6 tests ผ่าน |
| Exact cosine parity กับฐานวิจัยจริง | 3 query vectors; ครบ 50 IDs/คะแนนตรงกันทุกชุด (tolerance 1e-12) |
| นำเข้าข้อมูล Local | 10 หนังสือ, 294 หน้า, 3,157 chunks, vector 4,096 มิติ; ตรวจทุกแถวสำเร็จ |
| รัน importer ซ้ำ | ผ่าน; จำนวน/metadata/vector เดิมตรงกัน ไม่มีการ overwrite |
| Vercel function tracing | tokenizer อยู่ใน route.js.nft.json แล้ว |

รวม automated tests ที่ผ่าน **29 รายการ**: 14 unit/transport + 9 database + 6 HTTP/UI (3 scenarios × desktop/mobile)

Corpus hash: `4ea1c9bc2f25db9d7c46bc83dce5f4dd206bb0032157437a570b58f600f06cee`

Tokenizer SHA-256: `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`

PostgreSQL tests ยืนยัน: แยก browser/รหัส, leading zero, ownership ทั้งอ่าน/เริ่ม/ปิดคำขอ, concurrency, replay, retry/usage หลาย attempts, เปลี่ยนรหัสระหว่างมีคำขอ, rate limit ข้ามห้อง, stale lease, exact cosine tie order และปิด table/RPC access สำหรับ role ที่ไม่มีสิทธิ์

Browser tests ยืนยัน: หน้ารหัส, ความคืบหน้าคำตอบ, Markdown ตาราง/KaTeX, แหล่งอ้างอิง, reload ประวัติ, เปลี่ยนรหัส, browser ใหม่, ไม่มี horizontal overflow บนมือถือ, failure/retry ไม่ซ้ำ user turn, cookie HttpOnly/SameSite, validation 400 และ cross-origin/foreign-owner rejection

ภาพตรวจหน้าจออยู่ใน `test-results/desktop-welcome.png`, `desktop-chat.png`, `desktop-source.png` และไฟล์ `mobile-*` ที่ตรงกัน ใช้ UI fixture ที่มีป้ายระบุชัด ไม่มี paid API call ระหว่างทดสอบ

ฐานเว็บ Local ใช้ **b0_chat_dev** และฐานทดสอบ **b0_chat_test** ตารางวิจัย `raglab.*` เป็นแหล่งอ่านข้อมูลเท่านั้น ระหว่าง setup พบ instance PostgreSQL หยุดอยู่ จึงเริ่ม process เดิมและรอให้ recovery ของ PostgreSQL เสร็จ ไม่ reset WAL หรือแก้ตารางวิจัย

## ตรวจ env จริงเพิ่มเติม

ทดสอบ env ที่ผู้ใช้ใส่ใน `.env` โดยอ่านร่วมกับ `.env.local` ตาม Next.js: answer provider `Nebius`, vision provider `DeepInfra`, store `local`, model mode `fixture` รูปแบบ quote ของ provider ถูกอ่านเป็นชื่อที่ไม่มี quote แล้ว

- OpenRouter key: HTTP 200; โมเดลตอบเดิมมี Nebius endpoint และรองรับ structured outputs
- OpenRouter live smoke: **2 เทิร์น / 5 API calls ผ่าน** ใช้ข้อมูลสมมติที่สร้างขึ้นใหม่; embedding 4,096 มิติ, answer/query resolution จาก Nebius, temperature 0, citation ไม่มีรายการนอกหลักฐาน ค่า usage.cost รวม **USD 0.00024865** (เฉพาะคำขอชุดนี้)
- Supabase project `paixjvgiozcmtetfmncb`: service-role key ใช้ได้; อ่านตาราง 9 ตาราง และ `b0_dispatch(session_get)` / `b0_match_chunks` ผ่าน HTTP 200 ไม่สร้างหรือเปลี่ยนข้อมูลบน cloud
- ตอนตรวจ env ครั้งแรก cloud corpus ยังไม่มีข้อมูล: `b0_corpora=0`, `b0_chunks=0`; ผลหลังนำเข้าอยู่ด้านล่าง
- Source importer dry-run: 10 หนังสือ / 294 หน้า / 3,157 chunks / 4,096 มิติ ผ่าน
- หลังปรับ routing: unit/transport **15 tests ผ่าน**, integration **9 tests ผ่าน**, HTTP/UI **6 tests ผ่าน**, import target guards **2 tests ผ่าน**, production build และ typecheck ผ่าน

รายงานที่ไม่บันทึก credentials อยู่ใน `verification/services.json` และ `verification/openrouter-live.json` คำขอ embedding ใน smoke test ถูก OpenRouter เลือก Nebius และ DeepInfra เพราะไม่ได้กำหนด embedding provider ส่วนคำตอบและ resolution ถูกจำกัด Nebius ทุกคำขอ

ยังไม่ได้ทดสอบ OpenRouter กับ corpus วิจัยจริง: automatic approval review ปฏิเสธการส่งหลักฐานหนังสือไป OpenRouter/Nebius โดยให้เหตุผลว่าต้องมีการอนุญาตส่งข้อมูลชุดนี้ไปบริการภายนอกชัดเจน จึงใช้ข้อมูลสมมติทดสอบ env แทน ผลนี้ไม่ยืนยันคุณภาพคำตอบจากหนังสือจริงหรือ cloud acceptance และยังไม่มี Vercel deployment

## นำ corpus เข้า Supabase หลังผู้ใช้อนุญาต

4 ตุลาคม 2026 ประมาณ 19:59 น. (Asia/Bangkok): อ่าน `B0_IMPORT_DATABASE_URL` ที่ผู้ใช้ใส่ใน `.env` ตรวจว่า URI ตรง project `paixjvgiozcmtetfmncb` ใช้ TLS และนำเข้าภายใน transaction สำเร็จ สคริปต์ตรวจ corpus hash, chunk IDs, metadata และเวกเตอร์ทุกแถวก่อน commit

- `b0_corpora`: 1 แถว; `b0_chunks`: 3,157 แถว; 10 หนังสือ / 294 หน้า / 4,096 มิติ
- อ่านผ่าน Supabase HTTPS API และ RPC สำเร็จ `b0_match_chunks` คืน 50 candidates
- เทียบ retrieval ผ่าน cloud RPC กับฐานวิจัย Local 3 real vectors: chunk IDs และลำดับทั้ง 50 ตรงกันทุกชุด; context 4,095 / 4,003 / 4,054 tokens
- คะแนน cloud ต่างจาก Local สูงสุด `1.1920932940778783e-7`; strict tolerance `1e-12` ไม่ผ่าน จึงบันทึกผลนี้แยกจากเกณฑ์ cloud tolerance `1e-6` ที่ผ่าน ไม่อ้างคะแนนเหมือนกันทุกบิต
- Local: PostgreSQL 16.15 / pgvector 0.8.6 / Windows; cloud: PostgreSQL 17.11 / pgvector 0.8.2 / Linux คะแนนที่ต่างอาจเกิดจากการคำนวณ float32 ข้าม build/เวอร์ชัน แต่ไม่ได้พิสูจน์สาเหตุเฉพาะ
- รายงาน: `verification/services.json`, `verification/cloud-parity.json`; ไม่มีการสร้าง embeddings หนังสือใหม่ ไม่มี OCR และไม่เรียกโมเดลแบบเสียเงินระหว่างนำเข้า/ตรวจ cloud

เว็บยังตั้ง `B0_STORE=local`, `B0_MODEL_MODE=fixture` ตามเดิม การนำเข้าครั้งนี้ไม่ได้เปลี่ยนโหมดเว็บหรือ deploy Vercel และยังไม่ได้ทดสอบโมเดลจริงกับหลักฐานหนังสือ

จนถึงขั้นตอน cloud import ยังไม่มี Git repository, commit หรือ publish; cloud migration ผู้ใช้เตรียมไว้แล้วก่อนตรวจ และ cloud import ดำเนินการหลังได้รับคำสั่งจากผู้ใช้

## เตรียม GitHub / Vercel หลังผู้ใช้สั่งอัปโหลด

ผู้ใช้อนุญาตให้อัปโหลดเฉพาะ `b0-chat` ขึ้น GitHub จึงเริ่ม repository แยกภายใน folder นี้ เตรียม `.env.vercel.example` และ `DEPLOY_VERCEL.md` สำหรับ repository ที่ Root Directory `./` ไฟล์ `.env` / `.env.local`, credentials, cache, runtime และรายงาน JSON ไม่ถูกนำเข้า Git ส่วน source, SQL migration, package lock และ tokenizer อยู่ใน repository

การเตรียม source ขึ้น GitHub ไม่ได้ยืนยันการ deploy หรือการถามหนังสือจริงผ่าน Vercel

## แก้คำถามต่อเนื่องและรหัสอ้างอิงบนหน้าเว็บ

4 ตุลาคม 2026: ตรวจสถานะและ usage ของห้องที่ผู้ใช้แจ้งจาก Supabase แบบ read-only พบว่าเทิร์น 4 ล้มเหลวหลังเรียก memory 3 ครั้งต่อการลองแต่ละครั้ง โดยไม่มี resolution, embedding หรือ answer ตามมา ตรงกับ validation ของ memory quote ที่ไม่ตรงข้อความต้นฉบับ

- เมื่อ memory ไม่ผ่านการตรวจข้อความต้นฉบับหรือรูปแบบ JSON หลัง retry ใช้ข้อความต้นฉบับที่ตัดตาม tokenizer พร้อม source turn แทน คงเพดาน memory 512 และ history/memory รวม 2,048 tokens ไม่กลืนข้อผิดพลาด network/billing
- ซ่อน chunk ID ที่ตรวจสอบไม่ได้ในคำตอบและประวัติเดิม; รักษาปุ่มอ้างอิงเฉพาะ sources ที่ตรวจผ่านและคำเตือนแหล่งอ้างอิงเดิม
- แยกข้อผิดพลาด model output และ timeout; server log เก็บเฉพาะขั้นตอนและรหัสผิดพลาด ไม่เก็บ prompts, responses, keys หรือรหัสนักศึกษา
- Regression tests 21 รายการผ่าน รวมกรณี memory เรียบเรียงใหม่/ผิดเทิร์น, การแก้ข้อมูลท้ายข้อความยาว, ถามต่อให้ทำตารางหลัง memory ไม่ผ่าน และการแสดง citation ของประวัติเดิม; typecheck และ production build ผ่าน

การตรวจครั้งนี้ยังไม่ได้เรียกโมเดล live ซ้ำกับหลักฐานหนังสือจริง และยังไม่ใช่ผลยืนยันการ retry ห้องเดิมบน Vercel หลัง deploy รุ่นแก้ไข

## Live regression หลังได้รับอนุญาตส่งหลักฐานหนังสือ

4 ตุลาคม 2026 เวลา 22:26–22:33 น. (Asia/Bangkok): ใช้ OpenRouter/Nebius จริงกับ corpus Supabase เดิม ผ่านแอป production build ที่ Local พอร์ต 3101 สร้างห้องทดสอบใหม่และถาม 4 คำถามเดิมต่อกัน ตามด้วยการขอภาพกรอบแนวคิดพร้อมคำอธิบาย

- ครบ 5 เทิร์น: 9.6 / 10.5 / 14.1 / 42.5 / 27.6 วินาที ผล HTTP stream ไม่มี error event และข้อความ/metadata ที่โหลดกลับจาก Supabase ตรงกับผลตอบ ข้อ 4 มีตารางหลายแถว ข้อ 5 มีโครงสร้างภาพและคำอธิบาย ไม่มี Mermaid code fence
- context 4,036 / 4,077 / 4,096 / 4,063 / 4,040 tokens; history/memory 7 / 680 / 1,589 / 1,868 / 1,761 tokens ไม่เกินเพดานเดิม ทุก answer call ใช้ Nebius, citation IDs อยู่ในหลักฐานปัจจุบัน
- ค่า usage.cost ที่ provider รายงานเฉพาะรอบนี้ USD 0.0084453; ไม่รวมรอบวินิจฉัยก่อนหน้า และไม่ใช่การประมาณค่าใช้จ่ายต่อผู้ใช้ทั่วไป
- หลังตรวจเนื้อหา เพิ่มการป้องกันเกณฑ์ตัวเลขที่ไม่มีในหลักฐาน และ replay ข้อ 4 กับประวัติทดสอบเดิมจริงอีกครั้งผ่าน: ไม่แนะนำเกณฑ์ 0.7 ที่ไม่มีหลักฐาน คำตอบยังมีตารางและคำอธิบาย
- Unit/transport 30 tests, typecheck และ production build ผ่าน ฐานวิจัยและ embeddings หนังสือไม่ได้ถูกแก้ ไม่มี migration เพิ่ม
- ภาพ UI fixture แสดงบนเว็บและดาวน์โหลด PNG สำเร็จ (1,120 × 982 pixels) เป็นหลักฐานการ render/download เท่านั้น ไม่ใช่ผลตอบจากโมเดล

สาเหตุที่ตรวจพบจากผลจริง: constrained JSON generation ให้เพียงบรรทัดเกริ่นเมื่อใช้ string maxLength และยังมีรอบที่จบข้อความกลางประโยค/วน whitespace จึงใช้ JSON object mode สำหรับ answer พร้อมตรวจ schema/เนื้อหาฝั่ง server, ส่งประวัติเป็นบทบาท user/assistant จริง, ตรวจตารางและ citation ก่อนบันทึก, ลด memory ที่ไม่ผ่านการตรวจเหลือหนึ่งครั้งก่อนใช้ข้อความต้นฉบับ

รายงาน raw ที่ Git-ignore: `verification/local-five-turns-json-mode.json`, `verification/table-model-result.json` และรายงานรอบล้มเหลวแยกไว้ ไม่บันทึก key หรือ cookie ผลนี้ยืนยันเคสการทำงานและรูปแบบคำตอบ ไม่ใช่การตรวจ entailment ทุกประโยคหรือรับรองความถูกต้องทางวิชาการทั้งหมด การตรวจ Production UI ทำแยกหลัง deploy

การตรวจ Production UI รอบแรกพบข้อ 3 ยังล้มเหลวเพราะโมเดลสร้าง chunk ID ที่ไม่มีในชุดหลักฐาน แม้ retry แล้ว จึงเปลี่ยนเฉพาะป้ายอ้างอิงใน prompt ของ answer เป็น S1, S2 ตามลำดับหลักฐาน และแปลงกลับเป็น chunk ID จริงก่อนตรวจ/บันทึก ป้ายที่ไม่อยู่ในชุดปัจจุบันยังถูกปฏิเสธ ไม่เปลี่ยน corpus, ranking, context packing หรือ token budget การ replay ข้อ 3 ด้วยประวัติชุดที่ล้มเหลวจริงผ่านหลังแก้ (45.98 วินาที, citationErrors ว่าง); regression 31 tests และ build ผ่าน ผล UI บน Vercel หลังการแก้นี้บันทึกแยกใน `verification/production-ui-live.json`


## เลือกบริบทและค้นหัวข้อของเว็บ — 5 ตุลาคม 2026

วิธีเว็บ `web-context-sections-v1` เลือก standalone/followup/recall/clarify ก่อนย่อประวัติ ตรวจรหัสเทิร์นกับห้องจริง เก็บ dependency ของคำถามต่อเนื่องและคำแก้ไขล่าสุด คำถามใหม่ยังอยู่ในห้องเดิมแต่ไม่ส่งประวัติที่ไม่เกี่ยวข้องไปสร้างคำตอบ ดัชนี 233 หัวข้อเชื่อม chunk เดิมตามลำดับและข้ามหน้า ก่อนเติม exact-cosine candidates ภายใน 4,096 tokens ประวัติรวม memory ไม่เกิน 2,048 tokens

- คง Qwen models, corpus hash `4ea1c9bc2f25db9d7c46bc83dce5f4dd206bb0032157437a570b58f600f06cee`, 3,157 chunks และ vectors เดิม ไม่มี re-embedding หรือแก้ผลทดลอง B0 วิจัย
- Migration 002 เพิ่ม diagnostics ฝั่ง server และ RPC อ่าน chunks จาก IDs ทดสอบ SQL จริงใน schema ชั่วคราวแล้ว rollback: migration, retry lease, failed-history exclusion, replay, จำนวนข้อความหลัง retry, diagnostics หลาย attempts, legacy history และสิทธิ์ RPC ผ่าน จากนั้น apply แบบ additive บน Supabase project ที่ตรวจตรงกับ configuration แล้ว; corpus ก่อน/หลังยัง 3,157 chunks และประวัติเดิมคงอยู่
- PostgreSQL runtime Local ถูก Windows Code Integrity ปฏิเสธการโหลด DLL จึงไม่อ้างว่า local DB integration ผ่าน การตรวจ SQL ใช้ schema ชั่วคราวข้างต้น และ Preview ใช้ฐานเว็บ Supabase พร้อมโมเดลจริง ไม่มีการปิดระบบป้องกันของ Windows
- Offline unit/transport 57 ข้อผ่าน, 12 ข้อที่ต้องเปิด opt-in ข้าม; typecheck และ production build ผ่าน ชุดเหล่านี้ไม่ใช่หลักฐานว่าโมเดลจริงตอบถูกทุกประโยค
- Desktop Preview ตรวจเปลี่ยนหัวข้อ, ตารางของหัวข้อล่าสุด, เปิด source, reload และ retry คำถามเดิมได้ กรณี “ขั้นตอนการวิจัย” ตอบครบ 4 ขั้นหลัก: เตรียมการวิจัย / เข้าถึงแหล่งข้อมูล / ดำเนินการด้านสารสนเทศ / ส่งถ่ายความรู้ จาก PDF 9–10 และแยก 10 ขั้นตอนย่อยออกต่างหาก
- ตรวจพบ citation arrays แบบ `[S2]` และการใส่ history citation เฉพาะใน metadata: แปลงเฉพาะรูปแบบวงเล็บ และขอ repair เครื่องหมาย inline ที่ขาด ไม่ยอมรับรหัสหลักฐานนอกชุด; schema failures แจ้งฟิลด์/กฎที่ผิด และหยุดเมื่อข้อความเดิมผิดกฎเดิมซ้ำ
- System Approach มีข้อความ OCR เดิม “เป็นพีชีการ” ที่โมเดลเคยตีความเป็น “พีชคณิต”: ปิดบังเฉพาะคำอ่านไม่ชัดด้วย … ในข้อความที่ส่งให้โมเดล และเพิ่ม validation กันการอนุมานนั้นเมื่อไม่มีหลักฐานรองรับ โดยต้นฉบับ chunk/corpus/ข้อความที่แสดงใน source panel ยังคงเดิม การแทนด้วย … ลด token count จึงไม่เกินงบ ส่วน Data Flow พบชื่อในตัวอย่างคำถามเปรียบเทียบ DFD/Flowchart หน้า PDF 5 แต่ไม่ใช่นิยาม จึงเพิ่มกรณีทดสอบที่ต้องแจ้งหลักฐานไม่พอ

ขอบเขต: ยังไม่ deploy source รุ่นนี้ขึ้น Vercel การตรวจ corpus/citation IDs ไม่ใช่การรับรอง entailment ทุกประโยคหรือ OCR ทั้งเล่ม รายงานโมเดลจริงและภาพ Desktop อยู่ในโฟลเดอร์ `verification/` ที่ Git-ignore; ไม่มี keys/cookies ในรายงาน


### รอบยืนยันสุดท้ายบน Preview

5 ตุลาคม 2026 เริ่มเวลา 22:54 น. (Asia/Bangkok): ใช้คำตอบที่เคยผ่าน live แล้ว 5 เทิร์นเป็นประวัติจำลองในห้องทดสอบใหม่ (`seeded` ไม่ใช่การเรียกโมเดลใหม่) จากนั้นถามต่อจริง 15 เทิร์น และถามในห้องใหม่ 7 เคส ผ่านรวม 22 เคส ไม่เกิด failed request ในรอบสุดท้าย มีการ repair citation inline ภายในหนึ่ง attempt sequence ก่อนบันทึกผลสำเร็จ

- ครอบคลุมสถิติหลังประวัติเดิม 5 เทิร์น, ตารางของหัวข้อล่าสุด, คุณลักษณะการวิจัย, จุดมุ่งหมายทั่วไป/ชื่อย่อ, System Approach, แก้ 120 เป็น 150 และทวนล่าสุด, คำอ้างกำกวม, ย้อนกลับหัวข้อเก่า, 4 ขั้นตอนหลัก และ Data Flow ที่มีเพียงตัวอย่างคำถาม
- ตรวจหลังบันทึก Supabase: 27 requests complete (5 seeded + 22 live), 54 messages complete, ทุก request มี 2 ข้อความพอดี และ corpus ยัง 3,157 chunks ไม่มีข้อความซ้ำ
- รอบ live ใช้ context สูงสุด 4,095 tokens และ history/memory สูงสุด 1,213 tokens อยู่ในงบเดิม ไม่มีคำถามอิสระพ่วง selected_turn_ids จากหัวข้อเก่า
- รายงาน: `verification/context-live.json`, `verification/context-live-summary.json`; ภาพ desktop: `verification/context-four-research-steps.png`, `verification/context-statistics-source.png`, `verification/context-topic-switch-table.png`
- รอบวินิจฉัยก่อนหน้านี้พบทั้ง upstream errors, schema errors, inline citation หาย และการอนุมานคำ OCR ผิด ไม่รวมรอบเหล่านั้นเป็นผลผ่าน และเก็บรายงานเก่าแยกไว้ การยืนยัน 22 เคสไม่ใช่การรับรอง entailment ทุกประโยคของโมเดลหรือคุณภาพ OCR ทุกหน้า
