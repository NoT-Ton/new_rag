import { afterEach,describe,it,expect,vi } from "vitest";
import { OpenRouterClient,conversationMessages } from "../lib/models";
import { resolutionSchema } from "../lib/rag";
import { B0, providerRouting } from "../lib/config";
import { answerSchema,runB0 } from '../lib/rag';
import { ModelOutputError } from '../lib/errors';
import { hasMarkdownTable } from '../lib/answer-format';
import {diagramGenerationSchema} from '../lib/diagram';
afterEach(()=>vi.unstubAllEnvs());
describe('Actual OpenRouter AI SDK provider with an offline HTTP transport',()=>{
  it('preserves who supplied study facts and puts the latest task after the evidence',()=>{
    const messages=conversationMessages('answer',JSON.stringify({history:[{turn_id:'t1:user',role:'user',content:'ศึกษาความพึงพอใจต่อแชตบอต'},{turn_id:'t1:assistant',role:'assistant',content:'ตัวอย่าง: นักศึกษาระดับ ปวส.'}],memory:[],textbook_evidence:'หลักฐาน',question:'สรุปเป็นตาราง',current_user_turn_id:'t2:user'}));
    expect(messages[0].role).toBe('user');expect(messages[1].role).toBe('assistant');expect(messages[1].content).toContain('ตัวอย่าง');expect(messages.at(-1)?.content).toContain('สรุปเป็นตาราง');expect(messages.at(-1)?.content).not.toContain('ปวส.');
  });
  it('sends the fixed model, strict schema, temperature and provider order',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');vi.stubEnv('OPENROUTER_ANSWER_PROVIDERS','FixtureProvider');
    let payload:Record<string,unknown>|undefined;
    const transport:typeof fetch=async(_url,init)=>{payload=JSON.parse(String(init?.body));return Response.json({id:'fixture-id',model:B0.answerModel,provider:'FixtureProvider',choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify({standalone_query:'สูตรกลุ่มตัวอย่าง',needs_clarification:false,history_only:false,reason:'test'})}}],usage:{prompt_tokens:30,completion_tokens:20,total_tokens:50,cost:0.001}});};
    const client=new OpenRouterClient(new AbortController().signal,transport);
    const r=await client.structured('resolution','fixture',resolutionSchema,768);
    expect(r.standalone_query).toBe('สูตรกลุ่มตัวอย่าง');expect(payload?.model).toBe(B0.answerModel);expect(payload?.temperature).toBe(0);expect(payload?.max_tokens).toBe(768);expect(payload?.provider).toEqual({order:['FixtureProvider'],allow_fallbacks:false,require_parameters:true});expect(payload?.response_format).toMatchObject({type:'json_schema'});expect(client.usage[0].inputTokens).toBe(30);expect(client.usage[0].costUsd).toBe(0.001);
  });
  it('embeds with the original Qwen query instruction and 4096 dimensions',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');let payload:Record<string,unknown>|undefined;
    const transport:typeof fetch=async(_url,init)=>{payload=JSON.parse(String(init?.body));return Response.json({data:[{index:0,embedding:[1,...Array(4095).fill(0)]}],usage:{prompt_tokens:10,cost:0.00001}});};
    const client=new OpenRouterClient(new AbortController().signal,transport);expect(await client.embed('ภาษาไทย')).toHaveLength(4096);expect(payload?.model).toBe(B0.embeddingModel);expect(payload?.dimensions).toBe(4096);expect(payload?.input).toEqual([`Instruct: ${B0.queryInstruction}\nQuery: ภาษาไทย`]);expect(client.usage[0].costUsd).toBe(0.00001);
  });
  it('surfaces HTTP/billing failures without hidden retries and stops aborted work',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');
    const transport=vi.fn<typeof fetch>(async()=>Response.json({error:'fixture'},{status:402}));const client=new OpenRouterClient(new AbortController().signal,transport);await expect(client.embed('x')).rejects.toThrow('บริการค้นหลักฐาน');expect(transport).toHaveBeenCalledTimes(1);
    const stopped=new OpenRouterClient(AbortSignal.abort(),transport);await expect(stopped.embed('x')).rejects.toThrow();expect(transport).toHaveBeenCalledTimes(1);
  });
  it('records an upstream HTTP status without its private response body or hidden retries',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');
    const transport=vi.fn<typeof fetch>(async()=>Response.json({error:{message:'private upstream detail',code:503}},{status:503}));
    const client=new OpenRouterClient(new AbortController().signal,transport);
    await expect(client.structured('answer','private question',answerSchema,4096)).rejects.toThrow();
    expect(transport).toHaveBeenCalledTimes(1);expect(client.diagnostics[0]).toMatchObject({rule:'upstream_error',upstreamStatus:503});
    expect(JSON.stringify(client.diagnostics)).not.toMatch(/private|fixture-key/);
  });
  it('reports exhausted malformed model output separately from service outages',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');
    const transport=vi.fn<typeof fetch>(async()=>Response.json({id:'invalid',model:B0.answerModel,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:'not JSON'}}],usage:{prompt_tokens:30,completion_tokens:2,total_tokens:32}}));
    const client=new OpenRouterClient(new AbortController().signal,transport);
    await expect(client.structured('resolution','fixture',resolutionSchema,768)).rejects.toMatchObject({status:502,code:'model_output'});
    expect(transport).toHaveBeenCalledTimes(2);expect(client.usage).toHaveLength(2);
    expect(client.diagnostics.at(-1)).toMatchObject({rule:'structured_output',repeated:true});
  });
  it('repairs an introductory-only table answer through the real SDK transport before accepting it',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');
    const payloads:Record<string,unknown>[]=[];
    const transport:typeof fetch=async(_url,init)=>{
      payloads.push(JSON.parse(String(init?.body)));
      const answer=payloads.length===1?'ด้านล่างนี้คือการสรุปวิธีตรวจคุณภาพแบบสอบถาม:':'| วิธีตรวจ | รายละเอียด |\n|---|---|\n| ความตรง | ให้ผู้เชี่ยวชาญตรวจ |\n\nอธิบายวิธีตรวจจากหลักฐานที่ให้มา';
      return Response.json({id:'fixture',model:B0.answerModel,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify({answer,citations:[],history_citations:[],insufficient_evidence:false,missing_information:[],needs_clarification:false})}}],usage:{prompt_tokens:30,completion_tokens:20,total_tokens:50}});
    };
    const client=new OpenRouterClient(new AbortController().signal,transport);
    const result=await client.structured('answer','ขอตาราง',answerSchema,4096,value=>{if(!hasMarkdownTable(value.answer))throw new ModelOutputError('Include the complete Markdown table.');});
    expect(hasMarkdownTable(result.answer)).toBe(true);expect(payloads).toHaveLength(2);
    expect(JSON.stringify(payloads[1])).toContain('Include the complete Markdown table.');
  });
  it('keeps multiline answer bounds out of the Nebius grammar and still validates tables locally',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');const calls:Record<string,any>[]=[];
    const transport:typeof fetch=async(url,init)=>{
      if(String(url).endsWith('/embeddings'))return Response.json({data:[{index:0,embedding:[1,...Array(4095).fill(0)]}]});
      calls.push(JSON.parse(String(init?.body)));
      const answer=calls.length===1?'ตารางดังนี้:':'| วิธี | ข้อจำกัด |\n|---|---|\n| ตรวจผู้เชี่ยวชาญ | หลักฐานยังไม่พอ |\n\nกรุณาระบุชนิดเครื่องมือ';
      return Response.json({id:'fixture',model:B0.answerModel,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify({answer,citations:[],history_citations:[],insufficient_evidence:true,missing_information:[],needs_clarification:false})}}],usage:{prompt_tokens:30,completion_tokens:20,total_tokens:50}});
    };
    const result=await runB0({question:'สรุปวิธีตรวจคุณภาพแบบสอบถามเป็นตาราง',history:[],turnIndex:1,client:new OpenRouterClient(new AbortController().signal,transport),count:s=>s.length,retrieve:async()=>[],status(){},mode:'fixture'});
    expect(hasMarkdownTable(result.answer.answer)).toBe(true);expect(calls).toHaveLength(2);
    expect(calls[0].response_format).toEqual({type:'json_object'});
    expect(calls[0].messages[0].content).not.toContain('"maxLength":4000');
    expect(calls[0].messages[0].role).toBe('system');expect(calls[1].messages.at(-2).role).toBe('assistant');expect(calls[1].messages.at(-1).role).toBe('user');
  });
  it('keeps Nebius answers and DeepInfra vision separate, with the Python common fallback',()=>{
    vi.stubEnv('OPENROUTER_ANSWER_PROVIDERS','Nebius');vi.stubEnv('OPENROUTER_VISION_PROVIDERS','DeepInfra');
    vi.stubEnv('OPENROUTER_EMBEDDING_PROVIDERS','');vi.stubEnv('OPENROUTER_PROVIDERS','');
    expect(providerRouting('answer')).toEqual({order:['Nebius'],allow_fallbacks:false,require_parameters:true});
    expect(providerRouting('vision')).toEqual({order:['DeepInfra'],allow_fallbacks:false,require_parameters:true});
    expect(providerRouting('embedding')).toEqual({require_parameters:true});
    vi.stubEnv('OPENROUTER_PROVIDERS','CommonOne, CommonTwo');
    expect(providerRouting('embedding').order).toEqual(['CommonOne','CommonTwo']);
    expect(providerRouting('answer').order).toEqual(['Nebius']);
    vi.stubEnv('OPENROUTER_EMBEDDING_PROVIDERS','EmbedOnly');
    expect(providerRouting('embedding').order).toEqual(['EmbedOnly']);
  });
  it('sends the routing catalogue as data and never silently drops older topic anchors',()=>{
    const prompt=JSON.stringify({question:'กลับไปเรื่องแชตบอต',catalogue:[{turn_id:'t2:user',role:'user',content:'แชตบอต 150 คน'}]});
    expect(conversationMessages('resolution',prompt)).toEqual([{role:'user',content:prompt}]);
  });
  it('stores safe per-attempt validation diagnostics and stops identical failed repairs',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');
    const transport=vi.fn<typeof fetch>(async()=>Response.json({id:'fixture',model:B0.answerModel,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify({answer:'private test prose [S99]',citations:['S99'],history_citations:[],insufficient_evidence:false,missing_information:[],needs_clarification:false})}}],usage:{prompt_tokens:40,completion_tokens:30,total_tokens:70}}));
    const client=new OpenRouterClient(new AbortController().signal,transport);client.setEvidenceIds(['book.p0002.c000']);
    await expect(client.structured('answer','private question',answerSchema,4096,()=>{throw new ModelOutputError('Use S1 only.','Invalid citation','citation_reference');})).rejects.toMatchObject({rule:'citation_reference'});
    expect(transport).toHaveBeenCalledTimes(2);expect(client.diagnostics).toHaveLength(2);
    expect(client.diagnostics[1]).toMatchObject({stage:'answer',attempt:2,rule:'citation_reference',finishReason:'stop',inputTokens:40,outputTokens:30,contextIds:['book.p0002.c000'],repeated:true});
    expect(JSON.stringify(client.diagnostics)).not.toMatch(/private|fixture-key|S99/);
  });
  it('repairs a missing diagram field using the actual schema issue',async()=>{
    vi.stubEnv('OPENROUTER_API_KEY','fixture-key');const payloads:Record<string,any>[]=[];
    const answer={answer:'คำอธิบายส่วนตัว',citations:[],history_citations:[],insufficient_evidence:true,missing_information:[],needs_clarification:false};
    const transport:typeof fetch=async(_url,init)=>{
      payloads.push(JSON.parse(String(init?.body)));
      const object=payloads.length===1?answer:{...answer,diagram:{title:'ข้อเสนอ',nodes:[{id:'a',label:'ก'},{id:'b',label:'ข'}],edges:[]}};
      return Response.json({id:'fixture',model:B0.answerModel,choices:[{index:0,finish_reason:'stop',message:{role:'assistant',content:JSON.stringify(object)}}],usage:{prompt_tokens:20,completion_tokens:30,total_tokens:50}});
    };
    const client=new OpenRouterClient(new AbortController().signal,transport);
    await client.structured('answer','ทำเป็นภาพ',answerSchema.extend({diagram:diagramGenerationSchema}),4096);
    expect(payloads).toHaveLength(2);expect(payloads[1].messages.at(-1).content).toContain('"path":"diagram","code":"invalid_type","expected":"object"');
    expect(client.diagnostics.map(d=>d.rule)).toEqual(['structured_schema','accepted']);
    expect(client.diagnostics[0].validationIssues).toEqual([{path:'diagram',code:'invalid_type'}]);
    expect(JSON.stringify(client.diagnostics)).not.toContain('คำอธิบายส่วนตัว');
  });
});
