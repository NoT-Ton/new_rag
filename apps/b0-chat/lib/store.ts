import { createClient } from "@supabase/supabase-js";
import { Pool } from "pg";
import type { Chunk } from "./types";
let pool: Pool | undefined;
export function localPool() {
  if (!pool) {
    const url = new URL(process.env.B0_LOCAL_DATABASE_URL || "");
    if (!['127.0.0.1','localhost'].includes(url.hostname) || !['/b0_chat_dev','/b0_chat_test'].includes(url.pathname)) throw new Error("Local store must use a separate B0 database");
    pool = new Pool({ connectionString:url.toString(),max:5,connectionTimeoutMillis:5000,statement_timeout:15000 });
  }
  return pool;
}
function supabase() {
  const url=process.env.SUPABASE_URL, key=process.env.SUPABASE_SERVICE_ROLE_KEY;
  if(!url || !key) throw new Error("Missing Supabase server settings");
  return createClient(url,key,{auth:{persistSession:false,autoRefreshToken:false},global:{fetch:(url,init)=>fetch(url,{...init,signal:AbortSignal.timeout(15000)})}});
}
export async function getChunks(hash:string, ids:string[]):Promise<Chunk[]> {
  if(!ids.length)return [];
  const unique=[...new Set(ids)];
  const chunks:Chunk[]=[];
  for(let start=0;start<unique.length;start+=200) {
    const batch=unique.slice(start,start+200);
    if(process.env.B0_STORE==='local') {
      const {rows}=await localPool().query('SELECT metadata FROM public.b0_chunks WHERE corpus_hash=$1 AND chunk_id=ANY($2::text[])',[hash,batch]);
      chunks.push(...rows.map(r=>r.metadata));
    } else {
      const {data,error}=await supabase().rpc('b0_get_chunks',{corpus_key:hash,chunk_keys:batch});
      if(error)throw new Error(error.message);
      chunks.push(...data.map((r:{metadata:Chunk})=>r.metadata));
    }
  }
  const byId=new Map(chunks.map(c=>[c.chunk_id,c]));
  if(unique.some(id=>!byId.has(id)))throw new Error('Section index references missing corpus chunks');
  return unique.map(id=>byId.get(id)!);
}
export async function dispatch<T>(op: string, payload: Record<string,unknown>, tokenHash: string): Promise<T> {
  if(process.env.B0_STORE==='local') {
    const {rows}=await localPool().query('SELECT public.b0_dispatch($1,$2::jsonb,$3) AS result',[op,JSON.stringify(payload),tokenHash]);
    return rows[0].result as T;
  }
  const {data,error}=await supabase().rpc('b0_dispatch',{op,payload,browser_token_hash:tokenHash});
  if(error) throw new Error(error.message);
  return data as T;
}
export async function matchChunks(hash: string, vector: number[]): Promise<Chunk[]> {
  const query_embedding=JSON.stringify(vector);
  let rows: {metadata:Chunk;similarity:number}[];
  if(process.env.B0_STORE==='local') {
    rows=(await localPool().query('SELECT * FROM public.b0_match_chunks($1,$2::vector,50)',[hash,query_embedding])).rows;
  } else {
    const {data,error}=await supabase().rpc('b0_match_chunks',{corpus_key:hash,query_embedding,match_count:50});
    if(error) throw new Error(error.message);
    rows=data;
  }
  return rows.map(r=>({...r.metadata,similarity:Number(r.similarity)}));
}
