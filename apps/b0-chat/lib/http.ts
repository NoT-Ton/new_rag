import { NextRequest,NextResponse } from "next/server";
import { createHash,randomBytes } from "node:crypto";
import { z } from "zod";
import { AppError,publicError } from "./errors";
export const COOKIE='b0_browser';
export const uuid=z.string().uuid();
export function browserToken(request:NextRequest,create=false) {
  const value=request.cookies.get(COOKIE)?.value;
  if(value && /^[a-f0-9]{64}$/.test(value)) return value;
  if(create) return randomBytes(32).toString('hex');
  throw new AppError(401,'session','กรุณากรอกรหัสนักศึกษาก่อนเริ่มสนทนา');
}
export function hashToken(token:string) { return createHash('sha256').update(token).digest('hex'); }
export function json(data:unknown,status=200) { return NextResponse.json(data,{status,headers:{'Cache-Control':'no-store'}}); }
export function errorResponse(error:unknown) {
  const safe=publicError(error);
  return json({error:safe.message,code:safe.code},safe.status);
}
export async function body<T>(request:NextRequest,schema:z.ZodType<T>):Promise<T> {
  const origin=request.headers.get('origin');
  const requestOrigin=new URL(request.url);
  const host=request.headers.get('host');
  if(host) requestOrigin.host=host;
  if(origin && origin!==requestOrigin.origin) throw new AppError(403,'origin','คำขอจากเว็บไซต์อื่นไม่ได้รับอนุญาต');
  if(!request.headers.get('content-type')?.startsWith('application/json')) throw new AppError(400,'input','รูปแบบคำขอไม่ถูกต้อง');
  const raw=await request.text();
  if(raw.length>20000) throw new AppError(413,'input','คำถามยาวเกินไป กรุณาย่อคำถาม');
  try {return schema.parse(JSON.parse(raw));} catch {throw new AppError(400,'input','กรุณาตรวจข้อมูลที่ส่งอีกครั้ง');}
}
