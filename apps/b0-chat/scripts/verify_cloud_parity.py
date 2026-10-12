"""Read-only parity of Supabase runtime RPC against original research exact search."""
from pathlib import Path
from datetime import datetime, timezone
import sys, os, json
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import psycopg
from dotenv import load_dotenv
APP=Path(__file__).resolve().parents[1];ROOT=APP.parent
sys.path.insert(0,str(ROOT))
from raglab.core import TokenCounter,Chunk,context_text
from raglab.retrieval import pack_ranked
from types import SimpleNamespace
from import_corpus import app_setting,verified_cloud_uri

def main():
    project=app_setting('SUPABASE_URL').rstrip('/')
    if urlparse(project).hostname!='paixjvgiozcmtetfmncb.supabase.co':
        raise ValueError('Expected the authorized Supabase project')
    key=app_setting('SUPABASE_SERVICE_ROLE_KEY')
    if not key: raise ValueError('Missing Supabase server key')
    def api(path, payload=None, head=False):
        headers={'apikey':key,'Authorization':f'Bearer {key}','Content-Type':'application/json','Prefer':'count=exact'}
        req=Request(project+'/rest/v1/'+path,data=json.dumps(payload).encode() if payload is not None else None,
                    headers=headers,method='HEAD' if head else 'POST' if payload is not None else 'GET')
        with urlopen(req,timeout=30) as response:
            return (None if head else json.load(response)),response.headers
    corpus=json.loads((ROOT/'data/corpus.json').read_text(encoding='utf-8'));corpus_key=corpus['corpus_hash']
    rows,_=api('b0_corpora?corpus_hash=eq.'+corpus_key)
    assert len(rows)==1 and rows[0]['dimensions']==4096 and rows[0]['book_count']==10 and rows[0]['chunk_count']==3157
    _,headers=api('b0_chunks?select=chunk_id&corpus_hash=eq.'+corpus_key,head=True)
    actual_count=int(headers['Content-Range'].split('/')[-1]);assert actual_count==3157
    load_dotenv(ROOT/'.env');source=os.environ['DATABASE_URL']
    counter=TokenCounter('qwen/qwen3-30b-a3b-instruct-2507',ROOT/'data/tokenizers')
    index=SimpleNamespace(by_id={c['chunk_id']:Chunk(**c) for c in corpus['chunks']})
    results=[]
    versions={}
    with psycopg.connect(source,connect_timeout=5) as db:
        db.execute('SET TRANSACTION READ ONLY')
        versions['local']=db.execute("SELECT version(), extversion FROM pg_extension WHERE extname='vector'").fetchone()
        for pos in (0,1000,3000):
            vector=db.execute('SELECT embedding::text FROM raglab.chunks WHERE corpus_hash=%s AND chunk_id=%s',
                              (corpus_key,corpus['chunks'][pos]['chunk_id'])).fetchone()[0]
            original=db.execute('SELECT chunk_id,similarity FROM raglab.match_chunks(%s,%s::vector,50)',(corpus_key,vector)).fetchall()
            cloud,_=api('rpc/b0_match_chunks',{'corpus_key':corpus_key,'query_embedding':vector,'match_count':50})
            ids_match=[cid for cid,_ in original]==[row['metadata']['chunk_id'] for row in cloud]
            max_delta=max(abs(a[1]-b['similarity']) for a,b in zip(original,cloud))
            packed=pack_ranked(index,[cid for cid,_ in original],counter,4096)
            results.append({'sourceChunk':corpus['chunks'][pos]['chunk_id'],'candidates':len(cloud),
                            'idsMatch':ids_match,'maxScoreDifference':max_delta,'scoresMatch1e12':max_delta<1e-12,
                            'contextTokens':counter.count(context_text(packed))})
    with psycopg.connect(verified_cloud_uri(app_setting('B0_IMPORT_DATABASE_URL'),project),connect_timeout=10) as db:
        db.execute('SET TRANSACTION READ ONLY')
        versions['cloud']=db.execute("SELECT version(), extversion FROM pg_extension WHERE extname='vector'").fetchone()
    # Cross-build float32 cosine arithmetic is not guaranteed to agree bit-for-bit.
    # Keep strict local parity visible and require exact IDs/order plus a separate cloud tolerance.
    tolerance=1e-6
    for r in results: r['scoresWithinCloudTolerance']=r['maxScoreDifference']<=tolerance
    passed=all(r['idsMatch'] and r['candidates']==50 and r['scoresWithinCloudTolerance'] and r['contextTokens']<=4096 for r in results)
    strict=all(r['scoresMatch1e12'] for r in results)
    output={'status':'passed' if passed else 'failed','checkedAt':datetime.now(timezone.utc).isoformat(),'project':urlparse(project).hostname,
            'corpusHash':corpus_key,'corpora':len(rows),'chunks':actual_count,'dimensions':4096,
            'books':10,'queries':len(results),'scoreTolerance':tolerance,'strictLocalScoreParity':strict,'versions':versions,'results':results}
    (APP/'verification').mkdir(exist_ok=True)
    (APP/'verification/cloud-parity.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False))
    if not passed: raise AssertionError('Cloud IDs/order, score tolerance or context budget differs; see the report')
if __name__=='__main__':main()
