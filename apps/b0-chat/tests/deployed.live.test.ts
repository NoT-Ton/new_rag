import {afterAll,describe,it,expect} from 'vitest';
import {mkdir,writeFile} from 'node:fs/promises';
import {randomUUID} from 'node:crypto';
import {hasMarkdownTable} from '../lib/answer-format';
import {validDiagram,diagramSvg} from '../lib/diagram';
import type {AnswerResult,Message} from '../lib/types';

const enabled=process.env.B0_DEPLOYED_LIVE_TESTS==='1';
const questions=[
  'ประชากรกับกลุ่มตัวอย่างต่างกันอย่างไร ยกตัวอย่างและอ้างอิงชื่อหนังสือกับหน้า PDF',
  'ถ้าจะศึกษาความพึงพอใจของนักศึกษาที่ใช้แชตบอต ควรกำหนดประชากรและกลุ่มตัวอย่างอย่างไร',
  'จากเรื่องเมื่อกี้ ช่วยตั้งปัญหาการวิจัยและสมมติฐานให้หน่อย',
  'สรุปเป็นตาราง พร้อมอธิบายวิธีตรวจคุณภาพแบบสอบถาม',
];
if(process.env.B0_LIVE_DIAGRAM==='1')questions.push('จากหัวข้อเดิม ช่วยทำเป็นภาพกรอบแนวคิดการวิจัยพร้อมคำอธิบาย โดยระบุว่าส่วนใดเป็นข้อเสนอและส่วนใดที่ยังต้องกำหนด');

describe.skipIf(!enabled)('Real deployed four-turn regression (paid OpenRouter and Supabase)',()=>{
  const report:{baseUrl?:string;conversationId?:string;status:string;turns:Record<string,unknown>[]}={status:'running',turns:[]};
  afterAll(async()=>{await mkdir('verification',{recursive:true});await writeFile('verification/deployed-four-turns.json',JSON.stringify({checkedAt:new Date().toISOString(),...report},null,2)+'\n');});
  it('answers all four questions in one persisted room and renders a real table on turn four',async()=>{
    const base=new URL(process.env.B0_DEPLOYED_TEST_URL||'https://b0-chat-orcin.vercel.app');
    if(!['https://b0-chat-orcin.vercel.app','http://127.0.0.1:3101'].includes(base.origin))throw new Error('Use the stable Production URL or the dedicated local test server');
    report.baseUrl=base.origin;
    let cookie='';
    const api=async(path:string,value?:unknown)=>{
      const response=await fetch(new URL(path,base),{method:value===undefined?'GET':'POST',headers:{'Content-Type':'application/json',Origin:base.origin,...(cookie?{Cookie:cookie}:{})},body:value===undefined?undefined:JSON.stringify(value),signal:AbortSignal.timeout(240000)});
      if(!response.ok)throw new Error(`HTTP ${response.status} at ${path}`);
      return response;
    };
    try {
      const session=await api('/api/session',{studentCode:'LIVE-FOUR-TURNS-'+randomUUID()});
      cookie=session.headers.getSetCookie().map(header=>header.split(';')[0]).join('; ');
      expect(cookie.length).toBeGreaterThan(0);expect((await session.json()).mode).toBe('live');
      const conversation=await (await api('/api/conversations',{})).json();report.conversationId=conversation.id;
      for(const [index,message] of questions.entries()) {
        const turn=index+1,started=Date.now(),requestId=randomUUID();
        const entry:Record<string,unknown>={turn,question:message,requestId,status:'running'};report.turns.push(entry);
        const response=await api('/api/chat',{conversationId:conversation.id,message,requestId});
        if(!response.body)throw new Error(`Turn ${turn}: no response stream`);
        const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',result:AnswerResult|undefined;
        const event=(line:string)=>{
          if(!line.trim())return;
          const value=JSON.parse(line);
          if(value.type==='status')console.log(JSON.stringify({turn,stage:value.message}));
          if(value.type==='error'){entry.status='failed';entry.code=value.code;throw new Error(`Turn ${turn}: ${value.code}`);}
          if(value.type==='result')result=value.result;
        };
        while(true){const {done,value}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});let newline;while((newline=buffer.indexOf('\n'))>=0){event(buffer.slice(0,newline));buffer=buffer.slice(newline+1);}}
        buffer+=decoder.decode();if(buffer.trim())event(buffer);
        if(!result)throw new Error(`Turn ${turn}: missing result event`);
        const answer=result as AnswerResult;
        Object.assign(entry,{elapsedMs:Date.now()-started,answer:answer.answer,resolution:answer.resolution,historyTokens:answer.historyTokens,contextTokens:answer.contextTokens,citationErrors:answer.citationErrors,sources:answer.sources.map(({chunkId,filename,pdfPage})=>({chunkId,filename,pdfPage})),usage:answer.usage,hasTable:hasMarkdownTable(answer.answer.answer)});
        expect(answer.mode).toBe('live');expect(answer.historyTokens).toBeLessThanOrEqual(2048);expect(answer.contextTokens).toBeLessThanOrEqual(4096);
        expect(answer.sources.length).toBeGreaterThan(0);expect(answer.citationErrors).toEqual([]);
        expect(answer.usage.some(u=>u.kind==='answer'&&u.provider?.toLowerCase()==='nebius')).toBe(true);
        expect(answer.answer.answer.trim()).not.toMatch(/[:：]$/);
        if(turn>=2)expect(answer.answer.answer).toMatch(/แชตบอต|แชทบอท|chatbot/i);
        if(turn===3){expect(answer.answer.answer).toContain('ปัญหาการวิจัย');expect(answer.answer.answer).toContain('สมมติฐาน');expect(answer.answer.answer.split('\n').filter(line=>line.trim()).length).toBeGreaterThan(3);}
        if(turn===4){expect(hasMarkdownTable(answer.answer.answer),'Turn 4 must contain the requested table, not just an introduction').toBe(true);expect(answer.resolution.standalone_query).toContain('แบบสอบถาม');expect(answer.answer.answer).toMatch(/ความ(?:เที่ยง)?ตรง/);expect(answer.answer.answer).toMatch(/ความเชื่อมั่น|ความเที่ยง/);}
        if(turn===5){expect(validDiagram(answer.answer.diagram)).toBe(true);expect(answer.answer.answer).not.toContain('```');expect(answer.answer.answer.trim()).not.toMatch(/(?:ว่า|ได้แก่|ดังนี้)$/);await writeFile('verification/live-answer-diagram.svg',diagramSvg(answer.answer.diagram!));}
        const stored=await (await api(`/api/conversations/${conversation.id}/messages`)).json() as Message[];
        expect(stored.filter(m=>m.role==='assistant').length).toBe(turn);
        expect(stored.every(m=>m.status==='complete')).toBe(true);
        expect(stored.find(m=>m.request_id===requestId&&m.role==='assistant')?.content).toBe(answer.answer.answer);
        expect(stored.find(m=>m.request_id===requestId&&m.role==='assistant')?.metadata.answer).toEqual(answer.answer);
        entry.status='passed';console.log(JSON.stringify({turn,status:'passed',elapsedMs:entry.elapsedMs,hasTable:entry.hasTable,sourceCount:answer.sources.length}));
      }
      report.status='passed';
    }catch(error){report.status='failed';throw error;}
  },1000000);
});
