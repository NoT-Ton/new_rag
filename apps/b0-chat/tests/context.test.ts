import {describe,it,expect} from 'vitest';
import {readFileSync} from 'node:fs';
import {z} from 'zod';
import {selectContext,routingCatalogue,dependencyContext} from '../lib/context';
import {findSections,sectionIndex} from '../lib/sections';
import {runB0,type ModelClient} from '../lib/rag';
import {countTokens} from '../lib/tokenizer';
import {ModelOutputError} from '../lib/errors';
import type {History,Chunk,Usage} from '../lib/types';

const corpus=JSON.parse(readFileSync('assets/section-fixtures.json','utf8')) as {chunks:Chunk[]};
const byId=new Map(corpus.chunks.map(c=>[c.chunk_id,c]));
const getChunks=async(ids:string[])=>ids.map(id=>byId.get(id)!);
const headingQuestions=['ความหมายของสถิติ','คุณลักษณะเฉพาะของการวิจัย','จุดมุ่งหมายทั่วไปของการวิจัย','การวิจัยกับวิธีการระบบ (System Approach)'];
class Client implements ModelClient {
  usage:Usage[]=[];calls:{kind:string;data:any}[]=[];query='';
  constructor(private route:unknown={context_mode:'followup',selected_turn_ids:['t1:user'],standalone_query:'ทบทวนการศึกษา',reason:'fixture'}){}
  async embed(q:string){this.query=q;return [1,...Array(4095).fill(0)];}
  async structured<T>(kind:string,prompt:string,schema:z.ZodType<T>,_limit:number,validate?:(v:T)=>void) {
    const data=JSON.parse(prompt);this.calls.push({kind,data});
    let value:unknown=this.route;
    if(kind==='answer') {
      const labels=[...data.textbook_evidence.matchAll(/^\[(S\d+)\]/gm)].map((m:RegExpMatchArray)=>m[1]);
      value={answer:`คำตอบทดสอบ ${data.question} ${labels.slice(0,2).map((s:string)=>`[${s}]`).join(' ')}`,citations:labels.slice(0,2),history_citations:[],insufficient_evidence:!labels.length,missing_information:[],needs_clarification:false};
    }
    const result=schema.parse(value);validate?.(result);return result;
  }
}
const oldHistory:History[]=Array.from({length:5},(_,i)=>[
  {turn_id:`t${i+1}:user`,role:'user' as const,content:['ประชากรกับกลุ่มตัวอย่างต่างกันอย่างไร','ศึกษาความพึงพอใจต่อแชตบอต','จากเรื่องเมื่อกี้ ตั้งสมมติฐาน','สรุปเป็นตาราง','จากหัวข้อเดิม ทำภาพกรอบแนวคิด'][i]},
  {turn_id:`t${i+1}:assistant`,role:'assistant' as const,content:'งานแชตบอต '+ 'คำตอบเก่า '.repeat(400)},
]).flat();

describe('Context dependency before compaction',()=>{
  it('treats an explicitly named English definition as a new subject after old topics',async()=>{
    const client=new Client();const result=await selectContext('dataflow คืออะไร',oldHistory,client,countTokens);
    expect(result.resolution.context_mode).toBe('standalone');expect(result.selected).toEqual([]);expect(client.calls).toEqual([]);
  });
  it('keeps a fully specified new study independent of a related prior methods question',async()=>{
    const client=new Client();
    const question='ถ้าจะศึกษาความพึงพอใจของนักศึกษาที่ใช้แชตบอต ควรกำหนดประชากรและกลุ่มตัวอย่างอย่างไร';
    const result=await selectContext(question,oldHistory,client,countTokens);
    expect(result.resolution.context_mode).toBe('standalone');expect(result.selected).toEqual([]);expect(client.calls).toEqual([]);
  });
  it.each(headingQuestions)('answers %s independently in a new and long room with its section body',async question=>{
    for(const history of [[],oldHistory]) {
      const client=new Client();
      const result=await runB0({question,history,turnIndex:history.length?6:1,client,count:countTokens,
        retrieve:async()=>[],getChunks,status(){},mode:'fixture'});
      expect(result.resolution.context_mode).toBe('standalone');expect(result.resolution.selected_turn_ids).toEqual([]);
      expect(client.calls.map(c=>c.kind)).toEqual(['answer']);expect(client.query).toBe(question);
      const prompt=client.calls[0].data;
      expect(prompt.history).toEqual([]);expect(prompt.memory).toEqual([]);expect(JSON.stringify(prompt)).not.toContain('คำตอบเก่า');
      expect(result.contextIds.length).toBeGreaterThan(1);expect(result.contextTokens).toBeLessThanOrEqual(4096);
      expect(result.citationErrors).toEqual([]);
      const bodies=result.contextIds.map(id=>byId.get(id)!);
      expect(bodies.some(c=>c.text.length>100)).toBe(true);
      if(question.includes('System'))expect(bodies.some(c=>c.pdf_page===9)).toBe(true);
      if(question==='จุดมุ่งหมายทั่วไปของการวิจัย')expect(bodies.some(c=>c.pdf_page===8)).toBe(true);
    }
  });
  it('selects older named context and corrections without adjacent unrelated topics',async()=>{
    const history:History[]=[{turn_id:'t1:user',role:'user',content:'ศึกษาความพึงพอใจต่อแชตบอต กลุ่มตัวอย่าง 120 คน'},
      {turn_id:'t2:user',role:'user',content:'แก้จำนวนเป็น 150 คน'},
      {turn_id:'t3:user',role:'user',content:'ความหมายของสถิติ'}];
    const client=new Client({context_mode:'followup',selected_turn_ids:['t1:user','t2:user'],standalone_query:'กลุ่มตัวอย่างของงานแชตบอต 150 คน',reason:'named return'});
    const result=await selectContext('กลับไปเรื่องแชตบอต ใช้กลุ่มตัวอย่างเท่าไร',history,client,countTokens);
    expect(result.selected.map(m=>m.turn_id)).toEqual(['t1:user','t2:user']);
    expect(result.resolution.standalone_query).toContain('150');
  });
  it('preserves newly requested subjects even if the resolver copies an older search',async()=>{
    const client=new Client({context_mode:'followup',selected_turn_ids:['t2:user'],standalone_query:'ประชากรและกลุ่มตัวอย่างสำหรับงานแชตบอต',reason:'copied search'});
    const result=await selectContext('จากเรื่องเมื่อกี้ ช่วยตั้งปัญหาการวิจัยและสมมติฐาน',oldHistory,client,countTokens);
    expect(result.resolution.standalone_query).toContain('ปัญหาการวิจัยและสมมติฐาน');
    expect(result.resolution.standalone_query).toContain('แชตบอต');
  });
  it('rejects foreign routing IDs and asks clarification without embedding or generation',async()=>{
    const client=new Client({context_mode:'followup',selected_turn_ids:['t999:user'],standalone_query:'invented',reason:'invalid'});
    const result=await runB0({question:'แล้วสูตรนั้นล่ะ',history:oldHistory,turnIndex:6,client,count:countTokens,retrieve:async()=>{throw Error('must not retrieve');},status(){},mode:'fixture'});
    expect(result.resolution.context_mode).toBe('clarify');expect(client.query).toBe('');expect(client.calls).toHaveLength(1);
  });
  it('a failed router does not turn an ambiguous follow-up into a standalone answer',async()=>{
    const client=new Client();client.structured=async()=>{throw new ModelOutputError('invalid');};
    expect((await selectContext('แล้วสูตรนั้นใช้ยังไง',oldHistory,client,countTokens)).resolution.context_mode).toBe('clarify');
    expect((await selectContext('ความหมายของสถิติ',oldHistory,client,countTokens)).resolution.context_mode).toBe('standalone');
  });
  it('acknowledges explicit sample corrections without searching for population formulas',async()=>{
    const client=new Client();const result=await selectContext('แก้จำนวนกลุ่มตัวอย่างเป็น 150 คน ช่วยทวนข้อมูลที่แก้ไข',oldHistory,client,countTokens);
    expect(result.resolution.context_mode).toBe('recall');expect(result.resolution.history_only).toBe(true);
    expect(result.resolution.selected_turn_ids).toContain('t1:user');expect(client.query).toBe('');
  });
  it('a table transformation uses the latest answer, not an older identical table request',async()=>{
    const history:History[]=[...oldHistory,{turn_id:'t6:user',role:'user',content:'ความหมายของสถิติ'},
      {turn_id:'t6:assistant',role:'assistant',content:'สถิติมีสองความหมาย',resolution:{standalone_query:'ความหมายของสถิติ',needs_clarification:false,history_only:false,reason:'topic',context_mode:'standalone',selected_turn_ids:[]}}];
    const client=new Client();const result=await selectContext('สรุปเป็นตาราง',history,client,countTokens);
    expect(result.resolution.selected_turn_ids).toEqual(['t6:user','t6:assistant']);
    expect(result.resolution.standalone_query).toContain('ความหมายของสถิติ');expect(client.calls).toEqual([]);
  });
  it('follows persisted dependencies back to the user study and keeps its latest correction',async()=>{
    const h:History[]=[{turn_id:'t1:user',role:'user',content:'ศึกษาความพึงพอใจต่อแชตบอต 120 คน'},
      {turn_id:'t2:user',role:'user',content:'จากเรื่องเมื่อกี้ ตั้งสมมติฐาน'},
      {turn_id:'t2:assistant',role:'assistant',content:'ข้อเสนอ',resolution:{standalone_query:'สมมติฐาน',needs_clarification:false,history_only:false,reason:'context',context_mode:'followup',selected_turn_ids:['t1:user']}},
      {turn_id:'t3:user',role:'user',content:'แก้จำนวนเป็น 150 คน'},
      {turn_id:'t3:assistant',role:'assistant',content:'150',resolution:{standalone_query:'แก้จำนวน',needs_clarification:false,history_only:false,reason:'context',context_mode:'followup',selected_turn_ids:['t2:user']}},
      {turn_id:'t4:user',role:'user',content:'ความหมายของสถิติ'}];
    expect(dependencyContext(h,['t2:user']).map(m=>m.turn_id)).toContain('t1:user');
    const client=new Client({context_mode:'recall',selected_turn_ids:['t1:user'],standalone_query:'ทวนจำนวน',reason:'recall'});
    const result=await selectContext('ทวนจำนวนที่ผมบอกไว้',h,client,countTokens);
    expect(result.selected.map(m=>m.turn_id)).toContain('t3:user');expect(result.selected.map(m=>m.turn_id)).not.toContain('t4:user');
  });
  it('keeps routing catalogue bounded and chronological before long-message compaction',()=>{
    const catalogue=routingCatalogue(oldHistory,countTokens,'เรื่องเดิม');
    expect(countTokens(JSON.stringify(catalogue))).toBeLessThanOrEqual(2048);
    expect(catalogue.filter(m=>m.role==='user').map(m=>m.turn_id)).toEqual(['t1:user','t2:user','t3:user','t4:user','t5:user']);
  });
  it('does not mistake a mixed question or explicit return for an exact standalone heading',()=>{
    expect(findSections('ความหมายของสถิติและการเลือกกลุ่มตัวอย่าง')).toEqual([]);
    expect(findSections('กลับไปเรื่องความหมายของสถิติ')).toEqual([]);
    expect(findSections('System Approach').some(s=>s.filename.startsWith('1 '))).toBe(true);
    expect(findSections('จุดมุ่งหมายของการวิจัย').map(s=>s.id)).toEqual(findSections('จุดมุ่งหมายทั่วไปของการวิจัย').map(s=>s.id));
  });
  it('packs all four main research steps across pages 9 and 10 after a long conversation',async()=>{
    const result=await runB0({question:'ขั้นตอนการวิจัย',history:oldHistory,turnIndex:6,client:new Client(),count:countTokens,retrieve:async()=>[],getChunks,status(){},mode:'fixture'});
    expect(result.resolution.context_mode).toBe('standalone');expect(result.resolution.selected_turn_ids).toEqual([]);
    const evidence=result.contextIds.map(id=>byId.get(id)!.text).join('\n');
    for(const step of ['ขั้นการเตรียมการวิจัย','ขั้นการเข้าถึงแหล่งข้อมูล','ขั้นการดำเนินการด้านสารสนเทศ','ขั้นการส่งถ่ายความรู้'])expect(evidence).toContain(step);
    expect(result.contextIds).toContain('599449b3672ff4c5.p0009.11.c000');expect(result.contextIds).toContain('599449b3672ff4c5.p0010.3.c000');
  });
  it('acknowledges section truncation while retaining the token budget',async()=>{
    const result=await runB0({question:'คุณลักษณะเฉพาะของการวิจัย',history:[],turnIndex:1,client:new Client(),count:s=>s.length,retrieve:async()=>[],getChunks,status(){},mode:'fixture'});
    expect(result.contextTokens).toBeLessThanOrEqual(4096);expect(result.sectionCoverage?.complete).toBe(false);
    expect(result.answer.insufficient_evidence).toBe(true);expect(result.answer.answer).toContain('เพียงบางส่วน');
  });
  it('all generated section IDs resolve to frozen corpus chunks in source order',()=>{
    const order=new Map(sectionIndex().corpusChunkIds.map((id,i)=>[id,i]));
    for(const section of sectionIndex().sections) {
      expect(section.chunkIds.every(id=>order.has(id))).toBe(true);
      expect(section.chunkIds).toEqual([...section.chunkIds].sort((a,b)=>order.get(a)!-order.get(b)!));
      expect(section.chunkIds.every(id=>id.startsWith(section.documentId))).toBe(true);
    }
  });
});
