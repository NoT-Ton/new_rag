"""Read-only comparison of research B0 and imported app exact cosine search."""
from pathlib import Path
import sys, os, json
import psycopg
from dotenv import load_dotenv
APP=Path(__file__).resolve().parents[1];ROOT=APP.parent
sys.path.insert(0,str(ROOT))
from raglab.core import TokenCounter,Chunk,context_text
from raglab.retrieval import pack_ranked
from types import SimpleNamespace

def main():
    load_dotenv(ROOT/'.env');source=os.environ['DATABASE_URL']
    load_dotenv(APP/'.env.local',override=True);target=os.environ['B0_LOCAL_DATABASE_URL']
    corpus=json.loads((ROOT/'data/corpus.json').read_text(encoding='utf-8'));key=corpus['corpus_hash']
    counter=TokenCounter('qwen/qwen3-30b-a3b-instruct-2507',ROOT/'data/tokenizers')
    index=SimpleNamespace(by_id={c['chunk_id']:Chunk(**c) for c in corpus['chunks']})
    report=[]
    with psycopg.connect(source,connect_timeout=5) as src,psycopg.connect(target,connect_timeout=5) as dst:
        src.execute('SET TRANSACTION READ ONLY');dst.execute('SET TRANSACTION READ ONLY')
        for pos in [0,1000,3000]:
            vector=src.execute('SELECT embedding::text FROM raglab.chunks WHERE corpus_hash=%s AND chunk_id=%s',(key,corpus['chunks'][pos]['chunk_id'])).fetchone()[0]
            original=src.execute('SELECT chunk_id,similarity FROM raglab.match_chunks(%s,%s::vector,50)',(key,vector)).fetchall()
            migrated=dst.execute('SELECT metadata,similarity FROM public.b0_match_chunks(%s,%s::vector,50)',(key,vector)).fetchall()
            assert [i for i,_ in original]==[c['chunk_id'] for c,_ in migrated]
            assert all(abs(a[1]-b[1])<1e-12 for a,b in zip(original,migrated))
            packed=pack_ranked(index,[cid for cid,_ in original],counter,4096)
            report.append({'sourceChunk':corpus['chunks'][pos]['chunk_id'],'candidateIds':[cid for cid,_ in original],
              'selectedIds':[c.chunk_id for c in packed],'contextTokens':counter.count(context_text(packed))})
    output={'status':'passed','queries':3,'corpusHash':key,'chunks':len(corpus['chunks']),'tolerance':1e-12,'results':report}
    (APP/'test-results').mkdir(exist_ok=True)
    (APP/'test-results/db-parity.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS: 3 real 4096-D queries, all 50 IDs/scores match original B0; context <=4096 tokens. No API calls.')
if __name__=='__main__':main()
