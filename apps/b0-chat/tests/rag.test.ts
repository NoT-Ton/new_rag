import { describe,it,expect } from "vitest";
import { readFileSync } from "node:fs";
import { tokenIds,countTokens } from "../lib/tokenizer";
import { answerSchema,citationValidation,compactHistory,contextText,explicitUserRecall,memorySchema,packRanked,runB0,sourceQuoteMemory,resolveSourceLabels,type ModelClient } from "../lib/rag";
import { AppError,ModelOutputError } from "../lib/errors";
import type { ChatAnswer,Chunk,History,Usage } from "../lib/types";
import { z } from "zod";
const parity=JSON.parse(readFileSync('assets/parity.json','utf8')) as {texts:{text:string;ids:number[]}[];chunks:Chunk[];packCases:{budget:number;ids:string[];context:string;tokens:number}[]};
const base:ChatAnswer={answer:'หลักฐานไม่เพียงพอ',citations:[],history_citations:[],insufficient_evidence:true,missing_information:[],needs_clarification:false};
class ScriptClient implements ModelClient {
  usage:Usage[]=[];calls:{kind:string;prompt:string}[]=[];embeddings=0;
  constructor(private values:Record<string,unknown>){}
  async structured<T>(kind:string,prompt:string,schema:z.ZodType<T>,_max:number,validate?:(v:T)=>void) {
    this.calls.push({kind,prompt});let raw=this.values[kind];
    // Adapt the old policy fixtures to the new routing wire contract. Dedicated
    // context tests below exercise explicit selections and invalid IDs.
    if(kind==='resolution') {
      const old=raw as {standalone_query:string;needs_clarification:boolean;history_only:boolean;reason:string};
      raw={standalone_query:old.standalone_query,reason:old.reason,context_mode:old.needs_clarification?'clarify':old.history_only?'recall':'followup',selected_turn_ids:JSON.parse(prompt).catalogue.map((m:History)=>m.turn_id)};
    }
    const value=schema.parse(raw);validate?.(value);return value;
  }
  async embed() {this.embeddings++;return [1,...Array<number>(4095).fill(0)];}
}
describe('Parity with the actual Python B0 tokenizer and packing',()=>{
  it('matches every token ID for Thai, formulas, whitespace and corpus samples',()=>{for(const t of parity.texts)expect(tokenIds(t.text)).toEqual(t.ids);});
  it('matches selected IDs, exact context and token counts at every budget',()=>{for(const p of parity.packCases){const packed=packRanked(parity.chunks,countTokens,p.budget);expect(packed.map(c=>c.chunk_id)).toEqual(p.ids);expect(contextText(packed)).toBe(p.context);expect(countTokens(contextText(packed))).toBe(p.tokens);}});
});
describe('Conversation policy',()=>{
  it('does not treat a Data Flow example question as a textbook definition',async()=>{
    const chunk={...parity.chunks[0],text:'• การเขียนแผนภาพกระแสข้อมูล (Data Flow Diagram) กับผังไหล (Flowchart) ให้ผลแตกต่างอย่างไรในการพัฒนาโปรแกรม DBMS'};
    const client=new ScriptClient({});
    const result=await runB0({question:'dataflow คืออะไร',history:[],turnIndex:1,client,count:countTokens,retrieve:async()=>[chunk],status(){},mode:'fixture'});
    expect(result.answer.insufficient_evidence).toBe(true);expect(result.answer.answer).toContain('ตัวอย่างคำถาม');
    expect(result.sources.map(s=>s.chunkId)).toEqual([chunk.chunk_id]);expect(client.calls).toEqual([]);
  });
  it('requests the exact missing inline history marker instead of falsely reporting absent book evidence',async()=>{
    const client=new ScriptClient({resolution:{standalone_query:'ทวนค่าที่ผมบอกไว้',needs_clarification:false,history_only:true,reason:'recall'},answer:{...base,answer:'ล่าสุด 150 คน',history_citations:['t12:user'],insufficient_evidence:false}});
    await expect(runB0({question:'ทวนจำนวนที่ผมบอกไว้',history:[{turn_id:'t12:user',role:'user',content:'แก้เป็น 150 คน'}],turnIndex:13,client,count:countTokens,retrieve:async()=>[],status(){},mode:'fixture'})).rejects.toMatchObject({rule:'citation_inline',repairHint:expect.stringContaining('[t12:user]')});
  });
  it('does not turn corrupted source wording into an unsupported academic term',async()=>{
    const chunk={...parity.chunks[0],text:'เป็นการประยุกต์วิธีการทางวิทยาศาสตร์อย่างเป็นพีชีการและเป็นระบบ'};
    const run=(answer:string)=>runB0({question:'การวิจัยกับวิธีการระบบ',history:[],turnIndex:1,client:new ScriptClient({answer:{...base,answer,citations:['S1']}}),count:countTokens,retrieve:async()=>[chunk],status(){},mode:'fixture'});
    await expect(run('เป็นการศึกษาอย่างเป็นพีชคณิตและเป็นระบบ [S1]')).rejects.toMatchObject({rule:'source_ocr_inference'});
    await expect(run('เป็นพีชคณิต (ข้อความ OCR อาจเพี้ยน) [S1]')).rejects.toMatchObject({rule:'source_ocr_inference'});
    expect((await run('เป็นการประยุกต์วิธีการทางวิทยาศาสตร์อย่างเป็นระบบ [S1]')).sources).toHaveLength(1);
    expect(countTokens('…')).toBeLessThan(countTokens('เป็นพีชีการ'));
  });
  it('maps current short evidence labels back to exact corpus IDs and rejects invented labels',async()=>{
    const chunk=parity.chunks[0];
    const value={...base,answer:'คำตอบจากหลักฐาน [S1]',citations:['S1'],insufficient_evidence:false};
    const client=new ScriptClient({answer:value});
    const result=await runB0({question:'อธิบายแนวคิด',history:[],turnIndex:1,client,count:countTokens,retrieve:async()=>[chunk],status(){},mode:'fixture'});
    expect(result.answer.answer).toBe(`คำตอบจากหลักฐาน [${chunk.chunk_id}]`);
    expect(result.sources[0].chunkId).toBe(chunk.chunk_id);expect(result.citationErrors).toEqual([]);
    expect(JSON.parse(client.calls[0].prompt).textbook_evidence).toContain('[S1]');
    expect(JSON.parse(client.calls[0].prompt).textbook_evidence).not.toContain(chunk.chunk_id);
    expect(()=>resolveSourceLabels({...value,answer:'อ้างผิด [S99]'},[chunk])).toThrow(ModelOutputError);
    expect(()=>resolveSourceLabels({...value,citations:['S2']},[chunk])).toThrow(ModelOutputError);
    expect(value.answer).toBe('คำตอบจากหลักฐาน [S1]');
  });
  it('keeps short history unchanged without another model call',async()=>{const client=new ScriptClient({});const history:History[]=[{turn_id:'t1:user',role:'user',content:'จำนวน 120 คน'}];expect(await compactHistory(history,client,countTokens)).toEqual({history,memory:[]});expect(client.calls).toHaveLength(0);});
  it('compacts long history using exact source quotes within both budgets',async()=>{
    const history:History[]=Array.from({length:30},(_,i)=>({turn_id:`t${i+1}:user`,role:'user',content:`กลุ่มตัวอย่าง ${i+1} คน `+'งานวิจัย '.repeat(80)}));
    const client=new ScriptClient({memory:{facts:[{source_turn_id:'t1:user',role:'user',quote:'กลุ่มตัวอย่าง 1 คน'}]}});
    const result=await compactHistory(history,client,countTokens);expect(countTokens(JSON.stringify(result))).toBeLessThanOrEqual(2048);expect(countTokens(JSON.stringify(result.memory))).toBeLessThanOrEqual(512);expect(result.memory[0].quote).toBe('กลุ่มตัวอย่าง 1 คน');
  });
  it('recovers from invented, cross-session and paraphrased memory using only source quotes',async()=>{
    const history:History[]=[
      {turn_id:'t1:user',role:'user',content:'หัวข้อคือความพึงพอใจต่อแชตบอต '+ 'งานวิจัย '.repeat(800)},
      {turn_id:'t1:assistant',role:'assistant',content:'ตัวอย่างคำตอบ '.repeat(1000)},
      {turn_id:'t2:user',role:'user',content:'แก้กลุ่มตัวอย่างเป็น 150 คน'},
      {turn_id:'t2:assistant',role:'assistant',content:'คำตอบยาว '.repeat(800)},
      {turn_id:'t3:user',role:'user',content:'สรุปเป็นตาราง'},
    ];
    for(const fact of [{source_turn_id:'t999:user',role:'user',quote:'invented'},{source_turn_id:'t1:user',role:'user',quote:'ข้อความที่โมเดลเรียบเรียงใหม่'}]) {
      const client=new ScriptClient({memory:{facts:[fact]}});
      const result=await compactHistory(history,client,countTokens);
      expect(countTokens(JSON.stringify(result))).toBeLessThanOrEqual(2048);
      expect(countTokens(JSON.stringify(result.memory))).toBeLessThanOrEqual(512);
      expect(result.memory.some(f=>f.quote.includes('150 คน'))).toBe(true);
      for(const f of result.memory){const source=history.find(m=>m.turn_id===f.source_turn_id);expect(source?.role).toBe(f.role);expect(source?.content.includes(f.quote)).toBe(true);}
      expect(JSON.stringify(result)).not.toContain('invented');
    }
  });
  it('keeps a late correction in bounded verbatim fallback memory',()=>{
    const message:History={turn_id:'t1:user',role:'user',content:'ศึกษาความพึงพอใจ '+ 'รายละเอียด '.repeat(3000)+' แก้จำนวนล่าสุดเป็น 150 คน'};
    const memory=sourceQuoteMemory([message],countTokens);
    expect(countTokens(JSON.stringify(memory))).toBeLessThanOrEqual(512);
    expect(memory.some(f=>f.quote.includes('150 คน'))).toBe(true);
    expect(memory.every(f=>message.content.includes(f.quote))).toBe(true);
  });
  it('recovers from malformed memory output but preserves network failures',async()=>{
    const history:History[]=[{turn_id:'t1:user',role:'user',content:'ข้อมูล '.repeat(3000)}];
    const invalid=new ScriptClient({});invalid.structured=async()=>{throw new AppError(502,'model_output','invalid');};
    const result=await compactHistory(history,invalid,countTokens);expect(result.memory.length).toBeGreaterThan(0);
    const unavailable=new ScriptClient({});unavailable.structured=async()=>{throw new Error('network failure');};
    await expect(compactHistory(history,unavailable,countTokens)).rejects.toThrow('network failure');
  });
  it('continues a table follow-up through retrieval and answering after memory validation fails',async()=>{
    const chunk=parity.chunks[0],statuses:string[]=[];
    const history:History[]=[
      {turn_id:'t1:user',role:'user',content:'ศึกษาความพึงพอใจของนักศึกษาที่ใช้แชตบอต'},
      {turn_id:'t1:assistant',role:'assistant',content:'ข้อความประกอบ '.repeat(600)},
      {turn_id:'t2:user',role:'user',content:'แก้จำนวนเป็น 150 คน'},
      {turn_id:'t2:assistant',role:'assistant',content:'คำอธิบายเพิ่มเติม '.repeat(600)},
    ];
    const client=new ScriptClient({memory:{facts:[{source_turn_id:'t1:user',role:'user',quote:'invented summary'}]},
      resolution:{standalone_query:'วิธีตรวจคุณภาพแบบสอบถามความพึงพอใจต่อแชตบอต',needs_clarification:false,history_only:false,reason:'follow-up'},
      answer:{...base,answer:`| รายการ | รายละเอียด |\n|---|---|\n| กลุ่มตัวอย่าง | 150 คน |\nหลักฐาน [${chunk.chunk_id}]`,citations:[chunk.chunk_id],insufficient_evidence:false}});
    const result=await runB0({question:'สรุปเป็นตาราง พร้อมอธิบายวิธีตรวจคุณภาพแบบสอบถาม',history,turnIndex:3,client,count:countTokens,retrieve:async()=>[chunk],status:s=>statuses.push(s),mode:'fixture'});
    expect(statuses).toContain('กำลังสร้างคำตอบ');expect(client.embeddings).toBe(1);
    expect(result.answer.answer).toContain('| กลุ่มตัวอย่าง | 150 คน |');expect(result.citationErrors).toEqual([]);
    expect(result.historyTokens).toBeLessThanOrEqual(2048);expect(result.contextTokens).toBeLessThanOrEqual(4096);
    expect(client.calls.find(c=>c.kind==='answer')?.prompt).toContain('แชตบอต');
  });
  it('retrieves for academic follow-ups even when resolver says history-only',async()=>{
    const chunk=parity.chunks[0],history:History[]=[{turn_id:'t1:user',role:'user',content:'ประชากร 120 คน'}];
    const client=new ScriptClient({resolution:{standalone_query:'สูตรขนาดกลุ่มตัวอย่างสำหรับ 120 คน',needs_clarification:false,history_only:true,reason:'test'},answer:{...base,answer:`คำตอบ [${chunk.chunk_id}]`,citations:[chunk.chunk_id],insufficient_evidence:false}});
    const result=await runB0({question:'แล้วสูตรนั้นใช้ยังไง เปลี่ยนเป็น 150 คน',history,turnIndex:2,client,count:countTokens,retrieve:async()=>[chunk],status:()=>{},mode:'fixture'});
    expect(client.embeddings).toBe(1);expect(result.resolution.history_only).toBe(false);expect(client.calls.find(c=>c.kind==='answer')?.prompt).toContain('เปลี่ยนเป็น 150 คน');expect(result.citationErrors).toEqual([]);
  });
  it('recalls user-supplied parameters with visible turn citations and no retrieval',async()=>{
    const client=new ScriptClient({resolution:{standalone_query:'ทวนค่าที่ผมบอกไว้',needs_clarification:false,history_only:true,reason:'recall'},answer:{...base,answer:'คุณแก้เป็น 150 คน [t2:user]',history_citations:['t2:user'],insufficient_evidence:false}});
    const history:History[]=[{turn_id:'t1:user',role:'user',content:'120 คน'},{turn_id:'t2:user',role:'user',content:'แก้เป็น 150 คน'}];
    const result=await runB0({question:'ทวนค่าที่ผมบอกไว้',history,turnIndex:3,client,count:countTokens,retrieve:async()=>{throw new Error('should not retrieve');},status:()=>{},mode:'fixture'});
    expect(client.embeddings).toBe(0);expect(result.citationErrors).toEqual([]);
  });
  it('asks clarification for unresolved referents without embedding',async()=>{const client=new ScriptClient({resolution:{standalone_query:'อันไหน?',needs_clarification:true,history_only:false,reason:'ambiguous'},answer:{...base,answer:'หมายถึงสูตรใดครับ?',needs_clarification:true}});const r=await runB0({question:'อันไหน?',history:[{turn_id:'t1:user',role:'user',content:'ขอเปรียบเทียบสูตร'}],turnIndex:2,client,count:countTokens,retrieve:async()=>[],status:()=>{},mode:'fixture'});expect(r.answer.needs_clarification).toBe(true);expect(client.embeddings).toBe(0);});
  it('guards explicit recall and schema bounds',()=>{expect(explicitUserRecall('สูตร KR-20 ใช้อย่างไร')).toBe(false);expect(explicitUserRecall('ทวนที่ผมบอกไว้')).toBe(true);expect(answerSchema.safeParse({...base,answer:'a'.repeat(4001)}).success).toBe(false);expect(memorySchema.safeParse({facts:[]}).success).toBe(true);});
  it('rejects a real-style incomplete image explanation and a satisfaction questionnaire treated as a quiz',async()=>{
    const diagram={title:'ข้อเสนอ',nodes:[{id:'a',label:'ผู้ใช้แชตบอต'},{id:'b',label:'ความพึงพอใจ'}],edges:[{from:'a',to:'b',label:'ประเมิน'}]};
    const imageClient=new ScriptClient({answer:{...base,answer:'```mermaid\ngraph TD\nA-->B\n```\nไม่มีเกณฑ์ที่ชัดเจนว่า ',diagram}});
    await expect(runB0({question:'สร้างภาพกรอบแนวคิดการวิจัยความพึงพอใจต่อแชตบอตพร้อมคำอธิบาย',history:[],turnIndex:1,client:imageClient,count:countTokens,retrieve:async()=>[],status(){},mode:'fixture'})).rejects.toMatchObject({code:'model_output'});
    const quizClient=new ScriptClient({answer:{...base,answer:'ตรวจความเชื่อมั่น ความเที่ยงตรง ความยากง่าย และอำนาจจำแนกของแบบสอบถาม'}});
    await expect(runB0({question:'อธิบายวิธีตรวจคุณภาพแบบสอบถามความพึงพอใจ',history:[],turnIndex:1,client:quizClient,count:countTokens,retrieve:async()=>[],status(){},mode:'fixture'})).rejects.toMatchObject({code:'model_output'});
    const thresholdClient=new ScriptClient({answer:{...base,answer:"ใช้ Cronbach's Alpha ซึ่งควรอยู่ที่ 0.7 ขึ้นไป"}});
    await expect(runB0({question:'วิธีตรวจคุณภาพแบบสอบถาม',history:[],turnIndex:1,client:thresholdClient,count:countTokens,retrieve:async()=>[],status(){},mode:'fixture'})).rejects.toMatchObject({code:'model_output'});
  });
});
describe('Citation safety',()=>{
  it('normalizes the bracketed citation arrays seen in real failed responses without accepting foreign IDs',()=>{
    const chunks=parity.chunks.slice(0,3);
    const a=resolveSourceLabels({...base,answer:'สถิติมีสองความหมาย [S2]',citations:['[S2]'],history_citations:[]},chunks);
    expect(a.citations).toEqual([chunks[1].chunk_id]);
    expect(citationValidation(a,chunks,[],[],'t1:user').errors).toEqual([]);
    expect(()=>resolveSourceLabels({...base,citations:['[S99]']},chunks)).toThrow(ModelOutputError);
    const foreign=resolveSourceLabels({...base,citations:['[foreign.c000]'],history_citations:['[t99:user]']},chunks);
    expect(citationValidation(foreign,chunks,[],[],'t1:user').errors).toHaveLength(2);
  });
  it('retains a bad answer but links only sources in the supplied bundle',()=>{const c=parity.chunks[0];const a={...base,answer:`จริง [${c.chunk_id}] [foreign.c000] [t99:user]`,citations:[c.chunk_id,'foreign.c000'],history_citations:['t99:user']};const r=citationValidation(a,[c],[],[],'t1:user');expect(r.answer.answer).toBe(a.answer);expect(r.errors).toHaveLength(2);expect(r.sources.map(s=>s.chunkId)).toEqual([c.chunk_id]);});
  it('flags missing evidence without an insufficiency acknowledgement',()=>{expect(citationValidation({...base,insufficient_evidence:false},[],[],[],'t1:user').errors).toHaveLength(1);expect(citationValidation(base,[],[],[],'t1:user').errors).toEqual([]);});
});
