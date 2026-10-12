# นำ B0 Chat ขึ้น Vercel

Corpus บน Supabase พร้อมแล้ว: 10 หนังสือ / 294 หน้า / 3,157 chunks / embeddings เดิม 4,096 มิติ

1. Vercel → Add New → Project → Import repository `b0-chat`
2. Framework Preset: **Next.js**; Root Directory: **`./`** เพราะ repository นี้มีไฟล์แอปอยู่ระดับ root หากเก็บทั้ง workspace เป็น monorepo จึงใช้ `b0-chat`
3. Node.js: **24.x** (22.x ก็รองรับ); Install Command: `npm ci`; Build Command: `npm run build`; Output Directory: ใช้ค่า Next.js อัตโนมัติ
4. เพิ่ม Environment Variables ตาม `.env.vercel.example` เลือก **Production และ Preview** แล้วแทน `CHANGE_ME` สองค่า ด้วย keys จาก `.env` ที่เก็บในเครื่อง
5. ตั้ง `B0_STORE=supabase` และ `B0_MODEL_MODE=live` บน Vercel; ค่าของ Local ใน `.env.local` ไม่ได้ถูกนำขึ้น GitHub
6. ตรวจว่า **Fluid Compute เปิดอยู่** เพื่อรองรับ API `maxDuration=300` ตามที่แอปกำหนด
7. Deploy แล้วทดสอบ: กรอกรหัส → ถามหนังสือ → ถามต่อ → เปิดอ้างอิง → reload → เปลี่ยนรหัส → เปิดอีก browser ตรวจว่าประวัติไม่ปะปน

ไฟล์ `assets/qwen-tokenizer.json` ต้องอยู่ใน repository และถูก trace เข้า `/api/chat` แล้ว ไม่ต้องรันสคริปต์ Python ตอน build บน Vercel และไม่ต้องนำเข้าข้อมูลซ้ำ

Keys ใช้ชื่อ `SUPABASE_SERVICE_ROLE_KEY` กับ `OPENROUTER_API_KEY` ตามเดิม ไม่มี prefix `NEXT_PUBLIC_` และไม่ต้องใส่ `B0_IMPORT_DATABASE_URL` / `B0_LOCAL_DATABASE_URL` บน Vercel

ตรวจแล้ว: production build, tokenizer tracing, OpenRouter live ด้วยข้อมูลสมมติ, Supabase corpus และ retrieval RPC การถามหนังสือจริงผ่านเว็บบน Vercel ยังต้องตรวจหลัง deploy

คู่มืออ้างอิง: [Project settings](https://vercel.com/docs/project-configuration/project-settings), [Environment variables](https://vercel.com/docs/environment-variables), [Function duration / Fluid Compute](https://vercel.com/docs/functions/configuring-functions/duration)
