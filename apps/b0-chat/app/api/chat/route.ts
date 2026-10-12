import { NextRequest } from "next/server";
import { z } from "zod";
import { body,browserToken,errorResponse,hashToken,uuid } from "@/lib/http";
import { dispatch,matchChunks,getChunks } from "@/lib/store";
import { corpusHash,modelMode,timeoutMs } from "@/lib/config";
import { FixtureClient,OpenRouterClient } from "@/lib/models";
import { countTokens } from "@/lib/tokenizer";
import { runB0 } from "@/lib/rag";
import { publicError,reportServerError } from "@/lib/errors";
import type { BeginResult } from "@/lib/types";
export const runtime='nodejs';
export const maxDuration=300;
export async function POST(request:NextRequest) {
  try {
    const input=await body(request,z.object({conversationId:uuid,requestId:uuid,message:z.string().trim().min(1).max(4000)}).strict());
    const tokenHash=hashToken(browserToken(request));
    const begin=await dispatch<BeginResult>('begin',{...input,rateLimit:Number(process.env.B0_RATE_LIMIT_PER_MINUTE)||10},tokenHash);
    const encoder=new TextEncoder();
    const stream=new ReadableStream({async start(controller) {
      let closed=false;
      const emit=(data:unknown)=>{if(!closed) try{controller.enqueue(encoder.encode(JSON.stringify(data)+'\n'));}catch{closed=true;}};
      const heartbeat=setInterval(()=>emit({type:'heartbeat'}),15000);
      const mode=modelMode();
      const client=mode==='fixture'?new FixtureClient():new OpenRouterClient(AbortSignal.timeout(timeoutMs()));
      let stage='history';
      try {
        if(begin.replay) {emit({type:'result',result:begin.result});return;}
        const result=await runB0({question:input.message,history:begin.history,turnIndex:begin.turnIndex,client,count:countTokens,
          retrieve:vector=>matchChunks(corpusHash(),vector),getChunks:ids=>getChunks(corpusHash(),ids),status:message=>{stage=message==='กำลังอ่านประวัติสนทนา'?'history':message==='กำลังค้นหลักฐานจากหนังสือ'?'retrieval':'answer';emit({type:'status',message});},mode});
        stage='persistence';
        await dispatch('finish',{conversationId:input.conversationId,requestId:input.requestId,lease:begin.lease,result,usage:client.usage,diagnostics:'diagnostics' in client?client.diagnostics:[]},tokenHash);
        emit({type:'result',result});
      } catch(error) {
        reportServerError(error,stage);
        const safe=publicError(error);
        const diagnostics='diagnostics' in client?[...client.diagnostics]:[];
        if(!diagnostics.length||diagnostics.at(-1)?.rule==='accepted')diagnostics.push({stage,attempt:1,rule:safe.code,finishReason:null,inputTokens:0,outputTokens:0,contextIds:[]});
        try{await dispatch('fail',{conversationId:input.conversationId,requestId:input.requestId,lease:begin.lease,error:safe.message,usage:client.usage,diagnostics},tokenHash);}catch{/* The DB lease will expire if persistence itself is unavailable. */}
        emit({type:'error',error:safe.message,code:safe.code});
      } finally {clearInterval(heartbeat);if(!closed) try{controller.close();}catch{closed=true;}}
    }});
    return new Response(stream,{headers:{'Content-Type':'application/x-ndjson; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'}});
  } catch(e) {reportServerError(e,'begin');return errorResponse(e);}
}
