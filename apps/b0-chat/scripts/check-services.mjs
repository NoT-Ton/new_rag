// Read-only credential/schema checks. Never print keys, headers, or response bodies.
import env from '@next/env';
import { createClient } from '@supabase/supabase-js';
import { mkdir, writeFile } from 'node:fs/promises';
const loaded = env.loadEnvConfig(process.cwd(), false, { info() {}, error() {} });
const report = {
  checkedAt: new Date().toISOString(),
  envFiles: loaded.loadedEnvFiles.map(f => f.path),
  settings: Object.fromEntries(['B0_STORE','B0_MODEL_MODE','OPENROUTER_ANSWER_PROVIDERS','OPENROUTER_EMBEDDING_PROVIDERS','OPENROUTER_VISION_PROVIDERS'].map(k => [k,process.env[k] || null])),
  checks: [],
};
async function check(name, fn) {
  try { report.checks.push({name,...await fn()}); }
  catch (e) { report.checks.push({name,ok:false,error:e.name,networkCode:e.cause?.code || null}); }
}
await check('openrouter-key',async()=>{
  if (!process.env.OPENROUTER_API_KEY) return {ok:false,reason:'missing_key'};
  const r=await fetch('https://openrouter.ai/api/v1/auth/key',{headers:{Authorization:`Bearer ${process.env.OPENROUTER_API_KEY}`},signal:AbortSignal.timeout(15000)});
  return {ok:r.ok,status:r.status};
});
await check('answer-model-endpoints',async()=>{
  const r=await fetch('https://openrouter.ai/api/v1/models/qwen/qwen3-30b-a3b-instruct-2507/endpoints',{signal:AbortSignal.timeout(15000)});
  if(!r.ok) return {ok:false,status:r.status};
  const body=await r.json();
  const endpoints=(body.data?.endpoints || []).map(e=>({provider:e.provider_name || e.name,parameters:e.supported_parameters || []}));
  return {ok:true,status:r.status,endpoints};
});
const url=process.env.SUPABASE_URL,key=process.env.SUPABASE_SERVICE_ROLE_KEY;
if(url && key) {
  const db=createClient(url,key,{auth:{persistSession:false,autoRefreshToken:false},global:{fetch:(u,init)=>fetch(u,{...init,signal:AbortSignal.timeout(15000)})}});
  report.supabaseHost=new URL(url).host;
  if(key.split('.').length===3) {
    try { const role=JSON.parse(Buffer.from(key.split('.')[1],'base64url').toString()).role;report.supabaseKeyClaimRole=['service_role','anon','authenticated'].includes(role)?role:'other'; } catch {}
  }
  const tables=['b0_corpora','b0_chunks','b0_browsers','b0_participants','b0_conversations','b0_requests','b0_messages','b0_usage','b0_rate_events'];
  await Promise.all(tables.map(table=>check(`supabase-table:${table}`,async()=>{
    const r=await db.from(table).select('*',{head:true,count:'exact'});
    return {ok:!r.error,status:r.status,count:r.count,code:r.error?.code || null};
  })));
  await check('supabase-rpc:b0_dispatch:session_get',async()=>{
    // session_get for an unknown cookie returns NULL without creating any row.
    const r=await db.rpc('b0_dispatch',{op:'session_get',payload:{},browser_token_hash:'0'.repeat(64)});
    return {ok:!r.error,status:r.status,code:r.error?.code || null};
  });
  await check('supabase-rpc:b0_match_chunks',async()=>{
    const v=Array(4096).fill(0);v[0]=1;
    const r=await db.rpc('b0_match_chunks',{corpus_key:process.env.B0_CORPUS_HASH,query_embedding:JSON.stringify(v),match_count:50});
    return {ok:!r.error,status:r.status,code:r.error?.code || null,candidates:r.data?.length || 0};
  });
  await check('supabase-corpus-ready',async()=>{
    const r=await db.from('b0_corpora').select('corpus_hash,model,dimensions,book_count,page_count,chunk_count').eq('corpus_hash',process.env.B0_CORPUS_HASH).maybeSingle();
    const chunks=report.checks.find(c=>c.name==='supabase-table:b0_chunks')?.count;
    const ready=!r.error && r.data?.dimensions===4096 && r.data?.book_count===10 && r.data?.chunk_count===3157 && chunks>=3157;
    return {ok:!!ready,status:r.status,reason:r.error?'read_failed':r.data?'corpus_metadata_check':'corpus_not_imported',metadata:r.data || null};
  });
} else report.checks.push({name:'supabase',ok:false,reason:'missing_server_settings'});
await mkdir('verification',{recursive:true});
await writeFile('verification/services.json',JSON.stringify(report,null,2)+'\n');
console.log(JSON.stringify(report,null,2));
process.exitCode=report.checks.every(c=>c.ok)?0:1;
