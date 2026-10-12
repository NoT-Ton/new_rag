import { afterAll, describe, expect, it } from 'vitest';
import env from '@next/env';
import { mkdir, writeFile } from 'node:fs/promises';
import { OpenRouterClient } from '../lib/models';
import { B0 } from '../lib/config';
import { runB0 } from '../lib/rag';
import { countTokens } from '../lib/tokenizer';
import { localPool, matchChunks } from '../lib/store';
import type { Chunk, History } from '../lib/types';
const enabled=process.env.B0_LIVE_TESTS==='1';
const corpusEnabled=process.env.B0_LIVE_CORPUS==='1';
describe.skipIf(!enabled)('Paid OpenRouter smoke test with the supplied env',()=>{
  const results:Record<string,unknown>[]=[];
  let requestCount=0;
  const transport:typeof fetch=async(url,init)=>{
    requestCount++;
    return fetch(url,init);
  };
  afterAll(async()=>{
    if(corpusEnabled) await localPool().end();
    await mkdir('verification',{recursive:true});
    await writeFile('verification/openrouter-live.json',JSON.stringify({checkedAt:new Date().toISOString(),source:corpusEnabled?'local-research-corpus':'synthetic-test-data',requestCount,results},null,2)+'\n');
  });
  it('answers a textbook question then resolves a follow-up through Nebius',async()=>{
    env.loadEnvConfig(process.cwd(),false,{info(){},error(){}});
    if(corpusEnabled) process.env.B0_STORE='local'; // Cloud checks never create or update data.
    expect(process.env.OPENROUTER_ANSWER_PROVIDERS).toBe('Nebius');
    expect(process.env.OPENROUTER_VISION_PROVIDERS).toBe('DeepInfra');
    const history:History[]=[];
    const synthetic:Chunk[]=[{chunk_id:'synthetic.c000',filename:'เอกสารสมมติสำหรับทดสอบ.txt',pdf_page:1,printed_page:null,
      text:'ข้อมูลสมมติสำหรับทดสอบระบบ: ประชากรคือผู้เรียนทั้งหมด 100 คน กลุ่มตัวอย่างคือผู้เรียนที่เลือกมา 20 คน สัดส่วนกลุ่มตัวอย่างต่อประชากรเท่ากับ 20/100 หรือร้อยละ 20 ข้อความนี้สร้างขึ้นเพื่อทดสอบ ไม่ได้มาจากหนังสือหรืองานวิจัยจริง'}];
    const questions=corpusEnabled?['ประชากรและกลุ่มตัวอย่างในการวิจัยแตกต่างกันอย่างไร อ้างอิงหนังสือ','แล้วการสุ่มอย่างง่ายใช้กับกลุ่มตัวอย่างอย่างไร']:
      ['ตามเอกสารสมมติ ประชากรและกลุ่มตัวอย่างมีกี่คน','แล้วกลุ่มตัวอย่างคิดเป็นสัดส่วนเท่าใดของประชากร'];
    for(const [i,question] of questions.entries()) {
      const client=new OpenRouterClient(AbortSignal.timeout(180000),transport);
      const started=Date.now();
      try {
        const result=await runB0({question,history,turnIndex:i+1,client,count:countTokens,
          retrieve:v=>{
            expect(v).toHaveLength(B0.dimensions);expect(v.every(Number.isFinite)).toBe(true);expect(v.some(x=>x!==0)).toBe(true);
            return corpusEnabled?matchChunks(process.env.B0_CORPUS_HASH!,v):Promise.resolve(synthetic);
          },status(){},mode:'live'});
        expect(result.contextTokens).toBeLessThanOrEqual(B0.contextTokens);
        expect(result.historyTokens).toBeLessThanOrEqual(B0.historyTokens);
        expect(result.citationErrors).toEqual([]);
        expect(result.sources.length).toBeGreaterThan(0);
        const answers=client.usage.filter(u=>u.model===B0.answerModel);
        expect(answers.length).toBeGreaterThan(0);
        expect(answers.every(u=>u.provider?.toLowerCase().includes('nebius'))).toBe(true);
        results.push({question,status:'passed',elapsedMs:Date.now()-started,answer:result.answer.answer,
          contextTokens:result.contextTokens,historyTokens:result.historyTokens,contextIds:result.contextIds,
          citations:result.sources.map(s=>s.chunkId),citationErrors:result.citationErrors,resolution:result.resolution,usage:client.usage});
        history.push({turn_id:`t${i+1}:user`,role:'user',content:question},{turn_id:`t${i+1}:assistant`,role:'assistant',content:result.answer.answer});
        console.log(JSON.stringify({turn:i+1,status:'passed',elapsedMs:Date.now()-started,contextTokens:result.contextTokens,
          citationCount:result.sources.length,usage:client.usage}));
      } catch(e) {
        const error=e as Error & {statusCode?:number};
        results.push({question,status:'failed',error:error.name,httpStatus:error.statusCode || null,usage:client.usage});
        // SDK errors can include full request data; expose only safe classification.
        throw new Error(`Live turn ${i+1} failed: ${error.name}; HTTP ${error.statusCode || 'n/a'}`);
      }
    }
  },400000);
});
