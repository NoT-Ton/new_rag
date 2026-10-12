export class AppError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message); }
}
export class ModelOutputError extends AppError {
  constructor(public repairHint:string,message='โมเดลยังสร้างคำตอบไม่ครบ กรุณาลองใหม่',public rule='incomplete_answer') {
    super(502,'model_output',message);
    this.name='ModelOutputError';
  }
}
export function publicError(error: unknown): AppError {
  if (error instanceof AppError) return error;
  const message = error instanceof Error ? error.message : String(error);
  if(error instanceof Error && error.name==='ZodError') return new AppError(400,'input','รูปแบบข้อมูลไม่ถูกต้อง กรุณาตรวจคำขออีกครั้ง');
  if (message.includes("B0_NOT_FOUND")) return new AppError(404,"not_found","ไม่พบบทสนทนานี้ในประวัติของคุณ");
  if (message.includes("B0_SESSION")) return new AppError(401,"session","กรุณากรอกรหัสนักศึกษาก่อนเริ่มสนทนา");
  if (message.includes("B0_BUSY")) return new AppError(409,"busy","คำถามก่อนหน้ายังทำงานอยู่ กรุณารอสักครู่");
  if (message.includes("B0_CONFLICT")) return new AppError(409,"conflict","คำขอนี้เปลี่ยนไปหรือมีคำถามใหม่แล้ว กรุณาส่งเป็นคำถามใหม่");
  if (message.includes("B0_RATE")) return new AppError(429,"rate_limit","ส่งคำถามถี่เกินไป กรุณารอหนึ่งนาทีแล้วลองใหม่");
  if (message.includes("B0_TIMEOUT") || (error instanceof Error && ['AbortError','TimeoutError'].includes(error.name))) return new AppError(504,"timeout","ใช้เวลาตอบนานเกินไป กรุณาลองใหม่");
  return new AppError(503,"unavailable","บริการยังไม่พร้อม กรุณาลองใหม่อีกครั้ง");
}
// Never log prompts, responses, identifiers, headers or raw upstream error text.
export function reportServerError(error:unknown,stage:string) {
  const safe=publicError(error);
  console.error(JSON.stringify({event:'b0_error',stage,code:safe.code,status:safe.status,
    name:error instanceof Error&&/^[A-Za-z_]+Error$/.test(error.name)?error.name:'Error',
    ...(error instanceof ModelOutputError?{rule:error.rule}:{})}));
}
