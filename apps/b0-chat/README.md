# B0 Chat

เว็บสนทนาภาษาไทยบน Next.js 16 / React 19 / assistant-ui / AI SDK 7 เชื่อม OpenRouter และ Supabase ฝั่ง server ใช้ Node.js 22 ขึ้นไป Dependencies ตรึงเวอร์ชันใน package.json และ package-lock.json ดูขั้นตอนขึ้น Vercel ใน [DEPLOY_VERCEL.md](DEPLOY_VERCEL.md) โดย repository แยกของแอปใช้ Root Directory `./` และ monorepo ทั้ง workspace ใช้ `b0-chat`

## เริ่ม Local บนเครื่องนี้

ใช้ PostgreSQL instance เดิมพอร์ต 55432 แต่ฐานเว็บ **b0_chat_dev** และฐานทดสอบ **b0_chat_test** แยกจากฐาน **raglab** การ setup/import ไม่แก้ตารางวิจัย และไม่เรียก paid API

จาก `D:\research\new_rag`:

```powershell
.\.venv\Scripts\python.exe -X utf8 b0-chat/scripts/prepare_assets.py
.\.venv\Scripts\python.exe -X utf8 b0-chat/scripts/setup_local.py
.\.venv\Scripts\python.exe -X utf8 b0-chat/scripts/setup_local.py --test
.\.venv\Scripts\python.exe -X utf8 b0-chat/scripts/import_corpus.py --dry-run
.\.venv\Scripts\python.exe -X utf8 b0-chat/scripts/import_corpus.py --target local --apply
```

จาก `D:\research\new_rag\b0-chat`:

```powershell
npm.cmd ci
npm.cmd run dev
```

เปิด http://127.0.0.1:3100 กรอกรหัสนักศึกษาเป็นข้อความ เช่น `DEMO-001` หรือรหัสตัวอย่างอื่น หน้าเว็บจำ browser cookie แบบ HttpOnly ไว้ 180 วัน ประวัติแยกตาม browser + รหัส ไม่ยืนยันตัวตนบุคคล ใครใช้ browser profile เดียวกันและรหัสเดียวกันเปิดประวัติเดียวกันได้ เปลี่ยน browser/ล้าง cookie จะไม่กู้ประวัติเก่าด้วยรหัสอย่างเดียว

`.env.local` เริ่มที่ **B0_MODEL_MODE=fixture** หน้าเว็บมีแถบระบุว่าคำตอบเป็นตัวอย่างสำหรับทดสอบ UI โหมดนี้ใช้ข้อมูลหนังสือจริงและเวกเตอร์คำถาม fixture จึงไม่ใช่การทดสอบคุณภาพโมเดลหรือความเกี่ยวข้องของผลค้น สามารถใช้คำถาม `ทดสอบข้อผิดพลาด` เพื่อทดลอง UI เมื่อบริการล้มเหลว

เมื่อต้องการใช้ OpenRouter จริง ให้ตั้ง `B0_MODEL_MODE=live` และ `OPENROUTER_API_KEY` ใน `.env.local` แล้ว restart server การถามจริงมีค่า API ตามบัญชี OpenRouter **เพดานงบ research ledger เดิมไม่ได้ครอบคลุมเว็บนี้** ควรใช้ key ที่ตั้ง spending limit สำหรับเว็บไว้ ค่าจ่ายที่ provider ไม่แจ้งเก็บเป็น null ไม่ใช่ศูนย์

ค่า provider ใช้เหมือนงานเดิม: `OPENROUTER_ANSWER_PROVIDERS=Nebius`, `OPENROUTER_VISION_PROVIDERS=DeepInfra` โดย B0 Chat ไม่มีงาน vision/OCR จึงไม่ส่งคำขอภาพ คำตอบ/query resolution/memory จำกัด provider ด้วย `allow_fallbacks=false` และ `require_parameters=true` ตาม Python เดิม Embedding ใช้ `OPENROUTER_EMBEDDING_PROVIDERS` ถ้ามี มิฉะนั้นใช้ `OPENROUTER_PROVIDERS`; หากว่างทั้งคู่ให้ OpenRouter เลือก endpoint สำหรับ embedding

Next.js อ่าน `.env.local` ก่อน `.env` ค่าที่กำหนดใน `.env.local` จะทับค่าเดียวกันใน `.env` รูปแบบ `OPENROUTER_ANSWER_PROVIDERS='Nebius'` ใช้ได้ เพราะตัวอ่าน env ตัดเครื่องหมาย quote ออก

ตรวจ env จริงจาก folder แอป:

```powershell
npm.cmd run check:services
npm.cmd run test:live
```

`check:services` อ่านสถานะ key, ตาราง/RPC และ corpus ใน Supabase โดยไม่เขียนข้อมูล `test:live` เป็น paid API smoke test สองเทิร์น ใช้เอกสารสมมติที่สร้างขึ้นใหม่เป็นค่าเริ่มต้น ไม่อ่าน corpus วิจัย ตรวจ 4,096-D embedding, Nebius structured JSON, คำถามต่อเนื่อง, tokens และ citation ของข้อมูลสมมติ ผลที่ไม่บันทึก secrets อยู่ใน `verification/services.json` และ `verification/openrouter-live.json` การทดสอบนี้ไม่ได้ยืนยันคุณภาพคำตอบจากหนังสือจริง

เมื่อได้รับอนุญาตส่งข้อความหลักฐานจาก corpus จริงไป OpenRouter/Nebius แล้ว จึงตั้ง `$env:B0_LIVE_CORPUS='1'` ก่อน `npm.cmd run test:live` เพื่อทดสอบ corpus Local และเอาตัวแปรนี้ออกหลังทดสอบ โหมดนี้ไม่เขียน Supabase cloud

## วิธีค้นและบริบทของเว็บ

เว็บใช้เวอร์ชัน `web-context-sections-v1` แยกจาก B0 วิจัยเดิม: คงโมเดล/เวกเตอร์เดิม แต่เลือกเทิร์นที่เกี่ยวข้องก่อนย่อประวัติ และจัดเนื้อหาต่อจากหัวข้อที่ตรงคำถามไว้ก่อนผลค้นเวกเตอร์ คำถามที่จบในตัวเริ่มบริบทใหม่ภายในห้องเดิม ไม่ลบข้อความหรือสร้างห้องอัตโนมัติ; คำอ้างกำกวมถามให้ระบุหัวข้อ

`assets/sections.json` สร้างจากลำดับ units ของ corpus ที่ล็อกไว้ด้วย `python scripts/prepare_sections.py` (รวมอยู่ใน `prepare_assets.py`) ไม่มีการ OCR หรือ embedding ใหม่ เมื่อ section เกินงบจะแสดงข้อจำกัดว่าได้หลักฐานเพียงบางส่วน แสดงชื่อวิธีใน metadata เท่านั้น

ฐานเว็บเดิมต้องใช้ `supabase/migrations/002_context_sections.sql` ก่อนรันเว็บเวอร์ชันนี้: เพิ่ม `b0_requests.diagnostics` และ RPC อ่าน chunk IDs โดยปิดสิทธิ์ anon/authenticated เก็บ diagnostics ทุก lease/retry ฝั่ง server ไม่ส่งข้อความโมเดลหรือข้อมูลลับลง log สคริปต์ `verify_context_migration.py` ทดสอบใน schema ชั่วคราวและ rollback; `apply_context_migration.py` ตรวจ project/corpus/function เดิมก่อน apply แบบ additive

`B0_CONTEXT_LIVE=1 node scripts/verify-context-live.mjs` เป็น paid regression 20 เทิร์นและหัวข้อใหม่อีก 7 ห้อง รวม 4 ขั้นตอนหลักและ Data Flow ใช้ Preview `http://127.0.0.1:3101` เท่านั้น และสร้างข้อมูลทดสอบใหม่ในฐานเว็บ เปิด Preview ด้วย `node scripts/start-context-preview.mjs`; ผลอยู่ใน `verification/context-live.json` การเปิด server ไม่ deploy production หากตั้ง `B0_CONTEXT_INTERACTIVE_RETRY=1` สคริปต์จะรอ Enter หลัง error เพื่อทดสอบ retry ด้วย request ID เดิมและบันทึกรอบที่ล้มเหลวไว้ด้วย cookie อยู่ในหน่วยความจำเท่านั้น สคริปต์รอเมื่อพบ HTTP 429 โดยไม่เปลี่ยน rate limit; `B0_CONTEXT_SEED_FIVE=1` ใช้ 5 เทิร์นแรกที่เคยผ่านในรายงานก่อนหน้าเป็นประวัติจำลองในห้องทดสอบใหม่ แล้วถามต่อจริง 15 เทิร์น พร้อมแยกสถานะ `seeded` ออกจาก `passed`

การตรวจอ้างอิงยังบังคับให้รหัสอยู่ในหลักฐานปัจจุบันและมีเครื่องหมายอ้างอิงในเนื้อหาจริง รองรับการคืนรหัสแบบ `"[S1]"` โดยแปลงรูปแบบก่อนตรวจ เมื่อพบคำศัพท์ภาษาอังกฤษในตัวอย่างคำถามอย่างเดียว จะไม่ใช้ตัวอย่างนั้นเป็นนิยาม; กรณี Data Flow ปัจจุบันแจ้งว่าหลักฐานยังไม่พอ ข้อความ OCR ที่ยังไม่ชัดใน System Approach มีตัวกันการเดาศัพท์ผิดเฉพาะกรณีที่ตรวจพบ โดยไม่แก้ corpus

- Corpus เดิม 10 หนังสือ / 294 หน้า / 3,157 chunks; hash ใน `.env.example` ไม่มี OCR หรือ embedding หนังสือใหม่
- Query embedding: `qwen/qwen3-embedding-8b` 4,096 มิติ พร้อม instruction เดิม; vector candidates ใช้ exact cosine top 50, tie ตาม chunk ID ด้วย C collation ไม่มี ANN index; เว็บจัด section evidence ก่อนบรรจุ context
- คัด/จัดหลักฐาน ≤4,096 tokens และ history+memory ≤2,048 tokens ด้วยไฟล์ Qwen tokenizer เดิมที่อยู่ใน `assets/qwen-tokenizer.json` (ไม่มี model weights)
- Answer/query resolution/memory ใช้ `qwen/qwen3-30b-a3b-instruct-2507`, temperature 0; memory อนุญาตเฉพาะคำอ้างตรงจากเทิร์นที่ส่งมา คำถามทางวิชาการยังค้นหนังสือเมื่อ resolver ระบุ history-only ผิด
- เก็บคำตอบจริงและ citation errors; ทำปุ่มอ้างอิงเฉพาะ chunk ที่อยู่ในหลักฐาน คำอ้างประวัติใช้ turn ID ของห้องนั้น
- API ส่งสถานะด้วย NDJSON แล้วส่งคำตอบ JSON ที่สมบูรณ์; ไม่ stream JSON ครึ่งคำตอบให้แสดงเป็นข้อความ

## Supabase และ Vercel

1. เลือก Supabase project สำหรับเว็บนี้ เปิด SQL Editor แล้วรัน `supabase/migrations/001_b0_chat.sql` ทั้งไฟล์ ตรวจว่าตาราง `b0_*` และสอง functions สร้างครบ SQL เปิด RLS ทุกตารางและปิดสิทธิ์ PUBLIC/anon/authenticated; runtime อ่านและเขียนผ่าน Next.js server ด้วย service role เท่านั้น
2. ตั้งค่าต่อไปนี้ **ฝั่ง server** ใน `.env.local` หรือ Vercel Environment Variables ไม่มีตัวใดใช้ prefix NEXT_PUBLIC:

| ตัวแปร | ค่า |
|---|---|
| `B0_STORE` | `supabase` |
| `B0_MODEL_MODE` | `live` |
| `SUPABASE_URL` | Project URL |
| `SUPABASE_SERVICE_ROLE_KEY` | secret/service_role key ที่มีสิทธิ์ Bypass RLS |
| `OPENROUTER_API_KEY` | key สำหรับเว็บ |
| `OPENROUTER_ANSWER_PROVIDERS` | `Nebius` |
| `OPENROUTER_VISION_PROVIDERS` | `DeepInfra` (ยังไม่มีการเรียก vision ในเว็บ) |
| `B0_CORPUS_HASH` | hash จาก `.env.example` |
| `B0_RATE_LIMIT_PER_MINUTE` | `10` |
| `B0_REQUEST_TIMEOUT_SECONDS` | `180` (สูงสุด 240) |

3. นำเข้าจากเครื่อง Local: เปิดโปรเจกต์ Supabase → **Connect** → **Session pooler** → รูปแบบ **URI** (พอร์ต 5432) คัดลอก connection string แล้วแทน `[YOUR-PASSWORD]` ด้วยรหัสผ่านฐานข้อมูลที่ URL-encode แล้ว ตั้ง `B0_IMPORT_DATABASE_URL` ใน `.env.local` หรือ `.env` ของแอป สคริปต์ตรวจว่า username/host ตรงกับ project ใน `SUPABASE_URL` และใช้ TLS ([คู่มือ Supabase](https://supabase.com/docs/guides/database/connecting-to-postgres)) จาก folder `b0-chat` รัน:

```powershell
..\.venv\Scripts\python.exe -X utf8 scripts/import_corpus.py --dry-run
..\.venv\Scripts\python.exe -X utf8 scripts/import_corpus.py --target supabase --apply
```

Importer ตรวจ source hash/metadata/chunk IDs/dimensions/finite vectors และตรวจข้อมูลปลายทางทุกแถวใน transaction เดียว ถ้าข้อมูลเดิมต่างจะ rollback ไม่ overwrite; รันซ้ำเมื่อข้อมูลตรงกันไม่เพิ่มรายการ

`--dry-run` ตรวจ corpus ต้นทางอย่างเดียวโดยไม่เชื่อมต่อหรือเขียนปลายทาง หลังนำเข้าสำเร็จ project นี้ควรมี `b0_corpora` 1 แถว และ `b0_chunks` 3,157 แถวสำหรับ hash นี้ ใช้ `npm.cmd run check:services` ตรวจ header/count/RPC อีกครั้ง จึงเปลี่ยนเว็บเป็น `B0_STORE=supabase`, `B0_MODEL_MODE=live` แล้ว restart ค่าเริ่มต้น Local ยังคงเดิมจนทำขั้นตอนนี้

ตรวจ retrieval บน cloud เทียบฐานวิจัยเดิมแบบ read-only: `..\.venv\Scripts\python.exe -X utf8 scripts/verify_cloud_parity.py` ผลอยู่ใน `verification/cloud-parity.json` ตรวจ chunk IDs/ลำดับ top 50 ตรงกันทุก query และใช้ score tolerance `1e-6` สำหรับ pgvector ข้ามเวอร์ชัน/แพลตฟอร์ม พร้อมรายงานผล strict local tolerance `1e-12` แยกไว้ ไม่อ้างว่าคะแนน cloud เหมือน Local ทุกบิต

4. ใน Vercel เลือก Next.js, Node 22/24, Root Directory `./` สำหรับ repository แยกของแอป (`b0-chat` เมื่อใช้ monorepo), Install `npm ci`, Build `npm run build` ต้องรวม `assets/qwen-tokenizer.json` และ `assets/manifest.json` ใน source ที่ส่ง deploy (ไม่ถูก git-ignore) Functions ใช้ Node runtime, maxDuration=300 และไม่มีข้อมูลถาวรใน disk ของ Vercel
5. หลัง deploy ตรวจจริง: กรอกรหัส → ถาม → เปิดอ้างอิง → reload → เปลี่ยนรหัส → ทดลอง browser ใหม่ → ตรวจ query/citation/usage และ errors ใน server logs โดยไม่ log secrets

ไม่ต้องเปิด Supabase Auth หรือสร้าง Storage bucket สำหรับรุ่นนี้ การอ้างอิงเปิด excerpt และเลขหน้า ไม่เผยแพร่ PDF ต้นฉบับ ไม่มีขั้นตอน cloud import/deploy ถูกดำเนินการในงานนี้

## API / ข้อมูล

| Endpoint | พฤติกรรม |
|---|---|
| GET/POST `/api/session` | อ่าน session / เลือกรหัส `{studentCode}` พร้อม HttpOnly cookie |
| GET/POST `/api/conversations` | รายการห้อง / สร้างห้องด้วย JSON `{}` |
| GET `/api/conversations/:id/messages` | ประวัติของห้องใน session ที่เลือก |
| POST `/api/chat` | `{conversationId,message,requestId}`; NDJSON `status`, `heartbeat`, `result` หรือ `error` |

ตาราง `b0_corpora`, `b0_chunks`, `b0_browsers`, `b0_participants`, `b0_conversations`, `b0_requests`, `b0_messages`, `b0_usage`, `b0_rate_events` แยกจาก research schema คำถามในห้องประมวลผลทีละรายการโดย DB transaction/lease; requestId เดิมที่เสร็จแล้ว replay ผลเดิมไม่เรียก API; ข้อความที่เปลี่ยนแต่ requestId เดิมถูกปฏิเสธ คำขอล้มเหลวล่าสุด retry ได้ด้วย ID เดิม ใช้ lease ใหม่ เก็บ usage ทุก attempt ข้อความ failed ไม่เข้าประวัติที่ส่งโมเดล คำขอ pending ที่หายไปกู้หลัง 300 วินาที ป้องกัน completion จาก lease เก่า

ประวัติและผลคำถามไม่ถูกลบเมื่อเปลี่ยนรหัสหรือหมดอายุ cookie ระบบยังไม่มีหน้าจัดการการลบ/retention ในรุ่นนี้

## ส่งออกบทสนทนาเพื่อประเมินภายนอก

ใช้ [scripts/export_conversations.sql](scripts/export_conversations.sql) ใน **Supabase SQL Editor** ของ project เว็บนี้ SQL มีเฉพาะ `SELECT` อ่านตารางเดิม และส่งออก **1 แถวต่อคำถาม–คำตอบ 1 เทิร์น** รวมทุกสถานะและข้อมูลทดสอบ ภาระอ่านข้อมูลเกิดตอนรัน export เท่านั้น

1. คัดลอก SQL ทั้งไฟล์ไปยัง SQL Editor ค่าเริ่มต้น `NULL` ใน `params` ส่งออกทุกคนและทุกห้อง หากต้องการเฉพาะรหัสให้เปลี่ยน `NULL::text AS student_code` เป็น `'00123'::text AS student_code`; หากต้องการเฉพาะห้องให้เปลี่ยน `NULL::uuid AS conversation_id` เป็น `'รหัส UUID ของห้อง'::uuid AS conversation_id` เมื่อกำหนดทั้งสองค่า ระบบเลือกเฉพาะรายการที่ตรงทั้งสองเงื่อนไข
2. กด **Run** แล้วดาวน์โหลดผลลัพธ์เป็น **CSV** ไฟล์มีรหัสนักศึกษา, `participant_id`, `conversation_id`, ชื่อห้อง, `request_id`, `turn_index`, เวลาสร้างคำขอแบบ UTC, `status`, `question`, `answer`, `error_message` และ `mode`
3. ตรวจจำนวนข้อมูลโดยเก็บ `WITH` และค่า filter เดิมไว้ แล้วแทน `SELECT` สุดท้ายพร้อม `ORDER BY` ด้วยคำสั่งนับด้านล่าง จำนวน `exported_rows` และ `unique_requests` ต้องเท่ากัน และจำนวนแถวข้อมูลใน CSV (ไม่รวม header) ต้องตรงกัน หากผลลัพธ์ถูกจำกัดจำนวนแถว ให้ปรับ limit ของ SQL Editor หรือส่งออกทีละห้อง แล้วตรวจจำนวนใหม่ หากมีการใช้งานเว็บระหว่างสองคำสั่ง จำนวนอาจเปลี่ยนตามคำขอใหม่

```sql
SELECT count(*) AS exported_rows,
       count(DISTINCT request_id) AS unique_requests
FROM export_rows;
```

คอลัมน์ JSON เก็บข้อมูลที่บันทึกจริง: `result_json` มีคำตอบเต็ม แหล่งอ้างอิงและข้อมูลโมเดล; `usage_json` เป็นรายการแถว usage พร้อม `lease`, เวลา และ `payload` ของแต่ละ API call รวม attempt ที่ retry; `diagnostics_json` เก็บรายละเอียดการตรวจและ retry ตามฐานเดิม การรวม usage ก่อนเชื่อมข้อความทำให้หลาย API calls ไม่เพิ่มจำนวนแถวคำถาม ค่าที่ไม่มีข้อมูลเป็นว่าง ส่วน JSON ว่างที่ฐานบันทึกไว้ยังคงเดิม

`failed` และ `pending` มีช่อง `answer` ว่าง ข้อผิดพลาดอยู่ใน `error_message`; `mode` อ่านจากผลตอบกลับที่บันทึก จึงอาจว่างเมื่อคำขอไม่มีผลตอบกลับ อย่าใช้ `mode` เพียงอย่างเดียวเพื่อตัดสินว่าเป็นข้อมูลผู้ใช้จริงหรือข้อมูลทดสอบ ใช้ `participant_id` และ `conversation_id` อ่านประวัติแยกกัน รหัสนักศึกษาเดียวกันต่าง browser ยังเป็นคนละ participant เรียงข้อความภายในห้องด้วย `turn_index`

เมื่อนำ CSV ไปประมวลผล ให้อ่านรหัสนักศึกษาและ IDs เป็น **ข้อความ** เพื่อรักษาเลขศูนย์นำหน้า ใช้ตัวอ่าน CSV ที่รองรับ UTF-8, เครื่องหมายคำพูดและข้อความหลายบรรทัด แล้ว parse คอลัมน์ JSON ตามต้องการ ตัวอย่าง Python:

```python
import csv
import json

with open("conversations.csv", encoding="utf-8-sig", newline="") as source:
    rows = list(csv.DictReader(source))

for row in rows:
    for column in ("result_json", "usage_json", "diagnostics_json"):
        row[column] = json.loads(row[column]) if row[column] else None

print("จำนวนเทิร์น:", len(rows))
assert len(rows) == len({row["request_id"] for row in rows})
```

ไฟล์นี้ใช้ schema เดิมที่มี migration `002_context_sections.sql` แล้ว ไม่คำนวณเวลาประมวลผลหรือคะแนนประเมินย้อนหลัง และไม่เปลี่ยนข้อมูลหรือสิทธิ์ในฐาน

## Verification

```powershell
npm.cmd run typecheck
npm.cmd test
$env:B0_INTEGRATION='1'
npm.cmd run test:integration
Remove-Item Env:B0_INTEGRATION
..\.venv\Scripts\python.exe -X utf8 scripts/verify_db_parity.py
npm.cmd run build
# เปิด Preview แยก terminal ก่อนทดสอบ UI
$env:PLAYWRIGHT_BROWSERS_PATH="$PWD\.playwright-browsers"
npx.cmd playwright install chromium
npm.cmd run test:ui
```

Unit tests เทียบ token IDs และ packed context กับ Python เดิมโดยใช้ fixtures จาก corpus จริง; model transport tests ใช้ provider SDK จริงกับ HTTP fixture ไม่ส่ง API; integration ตรวจ ownership/concurrency/replay/retry/lease/rate/RLS ใน b0_chat_test; DB parity เทียบ 3 real vectors และ 50 IDs/scores กับ research exact search แบบ read-only; UI tests ตรวจ desktop/mobile สูตร ตาราง อ้างอิง reload แยก browser และข้อผิดพลาด ภาพ/trace อยู่ใน `test-results/`

ผล Local และ fixture ไม่ยืนยัน Vercel deployment หรือคุณภาพคำตอบจากหนังสือจริง ผลตรวจ OpenRouter live ด้วยข้อมูลสมมติและ Supabase แบบ read-only แยกไว้ใน `VERIFICATION.md`

### ทดสอบบทสนทนาจริงที่เคยล้มเหลว

`npm.cmd run test:live:deployed` ส่ง 4 คำถามตามเคสเดิมผ่าน HTTP ไปยัง `https://b0-chat-orcin.vercel.app` สร้างรหัสทดสอบและห้องใหม่ เก็บประวัติใน Supabase และใช้หลักฐานหนังสือจริงกับ OpenRouter/Nebius จึงมีค่า API ต้องได้รับอนุญาตส่งข้อมูลก่อนรัน

ทดสอบ Local ด้วย backend จริงได้โดยเปิด server พอร์ต 3101 ด้วย `B0_STORE=supabase`, `B0_MODEL_MODE=live` แล้วตั้ง `B0_DEPLOYED_TEST_URL=http://127.0.0.1:3101` ก่อนรัน ใช้ `B0_LIVE_DIAGRAM=1` เพื่อเพิ่มข้อ 5 ที่ขอภาพกรอบแนวคิดพร้อมคำอธิบาย ผลอยู่ใน `verification/deployed-four-turns.json` ซึ่งไม่เก็บ cookie หรือ key และถูก Git-ignore

การตรวจนี้ตรวจ error event ภายใน stream, คำตอบที่บันทึกสำเร็จจริง, แหล่งอ้างอิง, provider, งบ tokens, เนื้อหาของข้อ 3, ตารางและวิธีตรวจคุณภาพในข้อ 4 และโครงสร้างภาพข้อ 5 ต้องอ่านเนื้อหาจริงและตรวจหน้าจอเพิ่มเติม เพราะการผ่าน schema ไม่รับประกันความถูกต้องของข้อเสนอวิจัยทุกประโยค

### ภาพผลลัพธ์

พิมพ์ เช่น “จากหัวข้อเดิม ทำเป็นภาพกรอบแนวคิดการวิจัยพร้อมคำอธิบาย” ระบบให้โมเดลส่งโครงสร้างแผนภาพมาพร้อมคำตอบใน API call เดียว เว็บวาดเป็น SVG ที่ดาวน์โหลดเป็น PNG/SVG ได้ และเก็บโครงสร้างภาพในประวัติเดิม ไม่ใช้บริการสร้างภาพเพิ่มเติม ไม่เพิ่ม vision call และไม่รับไฟล์ภาพแนบ

ภาพรองรับแผนภาพ/ผังความสัมพันธ์แบบ 2–6 กล่องพร้อมลูกศร เป็นภาพอธิบายจากข้อมูลและข้อเสนอในคำตอบ ไม่ใช่ผลวิเคราะห์เชิงสถิติที่คำนวณจากข้อมูลจริงโดยอัตโนมัติ ข้อเสนอและข้อมูลที่ยังไม่ได้กำหนดต้องระบุในคำอธิบาย
