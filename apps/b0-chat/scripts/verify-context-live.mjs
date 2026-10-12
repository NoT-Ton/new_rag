// Opt-in paid model + persisted preview regression. Does not call production web.
import {randomUUID,createHash} from 'node:crypto';
import {mkdir,writeFile,copyFile,readFile} from 'node:fs/promises';
import env from '@next/env';
import assert from 'node:assert/strict';
if(process.env.B0_CONTEXT_LIVE!=='1')throw Error('Set B0_CONTEXT_LIVE=1 to run paid preview checks.');
const base='http://127.0.0.1:3101';
let cookie='';
const report={status:'running',base,checkedAt:new Date().toISOString(),turns:[]};
await mkdir('verification',{recursive:true});
const seedReport=process.env.B0_CONTEXT_SEED_FIVE==='1'?JSON.parse(await readFile('verification/context-live.json','utf8')):null;
try{await copyFile('verification/context-live.json',`verification/context-live-${Date.now()}.json`);}catch(e){if(e.code!=='ENOENT')throw e;}
const save=()=>writeFile('verification/context-live.json',JSON.stringify(report,null,2)+'\n');
async function api(path,value) {
  for(let attempt=0;attempt<5;attempt++) {
    const r=await fetch(base+path,{method:value===undefined?'GET':'POST',headers:{'Content-Type':'application/json',Origin:base,...(cookie?{Cookie:cookie}:{})},body:value===undefined?undefined:JSON.stringify(value),signal:AbortSignal.timeout(245000)});
    if(r.status===429&&attempt<4) {
      report.rateLimitWaits=(report.rateLimitWaits||0)+1;await save();
      console.log(JSON.stringify({status:'waiting_for_rate_limit',seconds:15}));
      await new Promise(resolve=>setTimeout(resolve,15000));continue;
    }
    assert(r.ok,`${path}: HTTP ${r.status}`);return r;
  }
}
async function ask(room,message,expected,label) {
  const requestId=randomUUID(),started=Date.now();
  const entry={label,question:message,requestId,conversationId:room,status:'running'};report.turns.push(entry);await save();
  let events;
  for(let attempt=1;attempt<=3;attempt++) {
    const r=await api('/api/chat',{conversationId:room,message,requestId});
    events=(await r.text()).trim().split('\n').filter(Boolean).map(JSON.parse);
    const failure=events.find(e=>e.type==='error');
    if(!failure)break;
    entry.failedAttempts??=[];entry.failedAttempts.push({attempt,error:failure});
    Object.assign(entry,{status:'failed',elapsedMs:Date.now()-started});await save();
    if(process.env.B0_CONTEXT_INTERACTIVE_RETRY!=='1'||attempt===3)throw Error(`${label}: ${failure.error}`);
    console.log(JSON.stringify({label,status:'waiting_for_explicit_retry',error:failure.error}));
    // Keep the test-only cookie in memory. A developer can diagnose/fix the
    // failure, then send Enter to retry this same request ID and lease flow.
    await new Promise(resolve=>{process.stdin.resume();process.stdin.once('data',()=>{process.stdin.pause();resolve();});});
  }
  const result=events.find(e=>e.type==='result')?.result;assert(result,`${label}: missing result`);
  Object.assign(entry,{elapsedMs:Date.now()-started,result});await save();
  assert.equal(result.resolution.context_mode,expected,`${label}: context mode`);
  assert(result.contextTokens<=4096&&result.historyTokens<=2048,`${label}: budget`);
  assert.deepEqual(result.citationErrors,[]);
  if(expected==='standalone')assert.deepEqual(result.resolution.selected_turn_ids,[]);
  if(!['clarify','recall'].includes(expected))assert(result.sources.length>0,`${label}: must cite textbook evidence`);
  if(message==='ขั้นตอนการวิจัย')for(const step of ['การเตรียมการวิจัย','การเข้าถึงแหล่งข้อมูล','การดำเนินการด้านสารสนเทศ','การส่งถ่ายความรู้'])assert(result.answer.answer.includes(step),`${label}: missing ${step}`);
  if(message==='dataflow คืออะไร')assert.equal(result.answer.insufficient_evidence,true,`${label}: an example question is not a definition`);
  if(message.includes('System Approach'))assert.doesNotMatch(result.answer.answer,/เป็นพีชคณิต/);
  if(message==='จุดมุ่งหมายของการวิจัย')for(const purpose of [/ทำนาย|พยากรณ์/,/อธิบาย/,/บรรยาย/,/ควบคุม/,/พัฒนา/])assert.match(result.answer.answer,purpose);
  const rows=await (await api(`/api/conversations/${room}/messages`)).json();
  assert(rows.every(m=>m.status==='complete'),`${label}: persisted statuses`);
  assert.equal(rows.find(m=>m.request_id===requestId&&m.role==='assistant')?.content,result.answer.answer);
  entry.status='passed';await save();console.log(JSON.stringify({label,mode:expected,elapsedMs:entry.elapsedMs,sources:result.sources.length}));
  return result;
}
const questions=[
 ['ประชากรกับกลุ่มตัวอย่างต่างกันอย่างไร ยกตัวอย่างและอ้างอิงชื่อหนังสือกับหน้า PDF','standalone'],
 ['ถ้าจะศึกษาความพึงพอใจของนักศึกษาที่ใช้แชตบอต ควรกำหนดประชากรและกลุ่มตัวอย่างอย่างไร','standalone'],
 ['จากเรื่องเมื่อกี้ ช่วยตั้งปัญหาการวิจัยและสมมติฐานให้หน่อย','followup'],
 ['สรุปเป็นตาราง พร้อมอธิบายวิธีตรวจคุณภาพแบบสอบถาม','followup'],
 ['จากหัวข้อเดิม ช่วยทำเป็นภาพกรอบแนวคิดการวิจัยพร้อมคำอธิบาย โดยระบุว่าส่วนใดเป็นข้อเสนอและส่วนใดที่ยังต้องกำหนด','followup'],
 ['ความหมายของสถิติ','standalone'],
 ['สรุปเป็นตาราง','followup'],
 ['คุณลักษณะเฉพาะของการวิจัย','standalone'],
 ['จุดมุ่งหมายทั่วไปของการวิจัย','standalone'],
 ['การวิจัยกับวิธีการระบบ (System Approach)','standalone'],
 ['กลับไปเรื่องความพึงพอใจต่อแชตบอต กำหนดกลุ่มตัวอย่าง 120 คน ช่วยทวนข้อมูลที่ระบุ','recall'],
 ['แก้จำนวนกลุ่มตัวอย่างเป็น 150 คน ช่วยทวนข้อมูลที่แก้ไข','recall'],
 ['ทวนจำนวนกลุ่มตัวอย่างที่ผมบอกไว้ล่าสุด','recall'],
 ['จากเรื่องเดิม ช่วยอธิบายเพิ่ม','clarify'],
 ['กลับไปที่หัวข้อความหมายของสถิติ ช่วยอธิบายความหมายสองประการ','followup'],
 ['ขั้นตอนการวิจัย','standalone'],
 ['dataflow คืออะไร','standalone'],
 ['จุดมุ่งหมายของการวิจัย','standalone'],
 ['สรุปเป็นตาราง','followup'],
 ['กลับไปที่ขั้นตอนการวิจัย สรุปเฉพาะ 4 ขั้นตอนหลัก','followup'],
];
try {
  const session=await api('/api/session',{studentCode:'CONTEXT-LIVE-'+randomUUID()});
  cookie=session.headers.getSetCookie().map(h=>h.split(';')[0]).join('; ');assert(cookie);
  const room=(await (await api('/api/conversations',{})).json()).id;
  report.conversationId=room;
  for(const [i,[question,expected]] of questions.entries()) {
    if(seedReport&&i<5) {
      // Explicitly simulate the five prior turns, using their previously verified
      // live answers. Insert only into this NEW synthetic test room. This is not
      // counted as a new model call or a newly passed live generation.
      env.loadEnvConfig(process.cwd(),false,{info(){},error(){}});
      const old=seedReport.turns.find(t=>t.label===`long-${i+1}`);
      assert(['passed','seeded'].includes(old?.status)&&old.question===question&&old.result);
      const token=cookie.match(/(?:^|; )b0_browser=([a-f0-9]{64})(?:;|$)/)?.[1];assert(token);
      const requestId=randomUUID();
      const dispatch=async(op,payload)=>{
        const response=await fetch(process.env.SUPABASE_URL+'/rest/v1/rpc/b0_dispatch',{method:'POST',headers:{apikey:process.env.SUPABASE_SERVICE_ROLE_KEY,Authorization:'Bearer '+process.env.SUPABASE_SERVICE_ROLE_KEY,'Content-Type':'application/json'},body:JSON.stringify({op,payload,browser_token_hash:createHash('sha256').update(token).digest('hex')})});
        assert(response.ok,'Test-room history seeding failed');return response.json();
      };
      const begin=await dispatch('begin',{conversationId:room,requestId,message:question,rateLimit:60});
      const result={...old.result,usage:[]};
      await dispatch('finish',{conversationId:room,requestId,lease:begin.lease,result,usage:[],diagnostics:[{stage:'verification',attempt:1,rule:'seeded_prior_live_turn',finishReason:null,inputTokens:0,outputTokens:0,contextIds:result.contextIds}]});
      report.turns.push({label:`long-${i+1}`,question,requestId,conversationId:room,status:'seeded',seededFrom:old.requestId,result});await save();
      continue;
    }
    const result=await ask(room,question,expected,`long-${i+1}`);
    if(i===5) {assert.match(result.answer.answer,/2|สอง/);assert.doesNotMatch(result.answer.answer,/แชตบอต|แชทบอท/);}
    if(i===2){assert.match(result.resolution.standalone_query,/สมมติฐาน/);assert.match(result.answer.answer,/ปัญหาการวิจัย/);}
    if(i===3){assert.match(result.answer.answer,/\|\s*:?-{3}/);assert.match(result.resolution.standalone_query,/ความพึงพอใจ/);}
    if(i===4)assert(result.answer.diagram?.nodes?.length>=2);
    if(i===6){assert.match(result.answer.answer,/\|\s*:?-{3}/);assert.match(result.answer.answer,/สถิติ/);assert.doesNotMatch(result.answer.answer,/แบบสอบถาม|แชตบอต/);assert.deepEqual(result.resolution.selected_turn_ids,['t6:user','t6:assistant']);}
    if(i>=10&&i<=12){assert.equal(result.contextIds.length,0);assert.doesNotMatch(result.answer.answer,/108|Krejcie/);}
    if(i===12)assert.match(result.answer.answer,/150/);
    if(i===18)for(const purpose of [/ทำนาย|พยากรณ์/,/อธิบาย/,/บรรยาย/,/ควบคุม/,/พัฒนา/])assert.match(result.answer.answer,purpose);
    if(i===19)for(const step of ['การเตรียมการวิจัย','การเข้าถึงแหล่งข้อมูล','การดำเนินการด้านสารสนเทศ','การส่งถ่ายความรู้'])assert(result.answer.answer.includes(step));
  }
  for(const [i,question] of [questions[5][0],questions[7][0],questions[8][0],questions[9][0],questions[15][0],questions[16][0],questions[17][0]].entries()) {
    const fresh=(await (await api('/api/conversations',{})).json()).id;
    await ask(fresh,question,'standalone',`fresh-${i+1}`);
  }
  report.status='passed';await save();
}catch(error){report.status='failed';report.error=error.message;await save();throw error;}
