import {it} from 'vitest';
import env from '@next/env';
import {writeFile,mkdir,readFile} from 'node:fs/promises';
import type {History} from '../lib/types';
import {OpenRouterClient} from '../lib/models';
import {runB0} from '../lib/rag';
import {countTokens} from '../lib/tokenizer';
import {getChunks,matchChunks} from '../lib/store';
import {corpusHash} from '../lib/config';
// Opt-in diagnosis of a synthetic test question. Raw responses stay only in the
// ignored local verification artifact, never production diagnostics/logs.
it.skipIf(process.env.B0_CONTEXT_PROBE!=='1')('diagnoses the direct statistics question with live evidence',async()=>{
  env.loadEnvConfig(process.cwd(),false,{info(){},error(){}});process.env.B0_STORE='supabase';
  const outputs:unknown[]=[];
  const transport:typeof fetch=async(url,init)=>{
    const response=await fetch(url,init);
    if(!String(url).endsWith('/embeddings')) {
      const data=await response.clone().json();outputs.push({text:data.choices?.[0]?.message?.content,finishReason:data.choices?.[0]?.finish_reason});
    }
    return response;
  };
  const client=new OpenRouterClient(AbortSignal.timeout(180000),transport);
  let result:unknown,error:unknown;
  const replay=process.env.B0_CONTEXT_PROBE_REPLAY==='1'?JSON.parse(await readFile('verification/context-live.json','utf8')):null;
  const history:History[]=replay?replay.turns.filter((t:any)=>t.result).flatMap((t:any,i:number)=>[
    {turn_id:`t${i+1}:user`,role:'user',content:t.question},
    {turn_id:`t${i+1}:assistant`,role:'assistant',content:t.result.answer.answer,resolution:t.result.resolution},
  ]):[];
  const question=replay?.turns.at(-1).question||'ความหมายของสถิติ';
  try{result=await runB0({question,history,turnIndex:history.length/2+1,client,count:countTokens,retrieve:v=>matchChunks(corpusHash(),v),getChunks:ids=>getChunks(corpusHash(),ids),status(){},mode:'live'});}
  catch(e){error={name:(e as Error).name,rule:(e as any).rule,hint:(e as any).repairHint};}
  await mkdir('verification',{recursive:true});await writeFile('verification/context-probe.json',JSON.stringify({result,error,outputs,diagnostics:client.diagnostics},null,2));
  if(error)throw Error('Live probe failed: '+(error as {rule?:string}).rule);
},200000);
