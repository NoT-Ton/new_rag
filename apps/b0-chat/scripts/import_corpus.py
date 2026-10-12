"""Validated, transactional import from local research PG. No OCR or embedding calls."""
from pathlib import Path
import os, sys, json, argparse, math
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse
import psycopg
from psycopg.types.json import Jsonb
from dotenv import load_dotenv, dotenv_values
APP=Path(__file__).resolve().parents[1]; ROOT=APP.parent
sys.path.insert(0,str(ROOT))
from raglab.core import digest

def app_setting(name):
    # Same file precedence as Next.js; an explicit process variable wins.
    if os.environ.get(name): return os.environ[name]
    for filename in ('.env.local', '.env'):
        value=dotenv_values(APP/filename).get(name)
        if value: return value
    return ''

def verified_cloud_uri(target, project_url):
    parsed=urlparse(target); project_host=urlparse(project_url).hostname or ''
    if not project_host.endswith('.supabase.co'): raise ValueError('Set the Supabase Project URL before importing')
    project_ref=project_host.removesuffix('.supabase.co')
    direct=parsed.hostname==f'db.{project_ref}.supabase.co' and parsed.username=='postgres'
    session=(parsed.hostname or '').endswith('.pooler.supabase.com') and parsed.username==f'postgres.{project_ref}'
    if parsed.scheme not in ('postgresql','postgres') or parsed.path!='/postgres' or parsed.port!=5432 or not (direct or session):
        raise ValueError('Expected direct/session-pooler URI for the same SUPABASE_URL project, port 5432, database postgres')
    if not parsed.password or '[YOUR-PASSWORD]' in parsed.password:
        raise ValueError('Replace the URI password placeholder with the URL-encoded database password')
    options=dict(parse_qsl(parsed.query))
    if options.get('sslmode','require') not in ('require','verify-ca','verify-full'):
        raise ValueError('Cloud import requires TLS')
    options.setdefault('sslmode','require')
    return urlunparse(parsed._replace(query=urlencode(options)))

def read_source():
    load_dotenv(ROOT/'.env')
    corpus=json.loads((ROOT/'data/corpus.json').read_text(encoding='utf-8'))
    index=json.loads((ROOT/'data/index.json').read_text(encoding='utf-8'))
    if digest({k:v for k,v in corpus.items() if k!='corpus_hash'})!=corpus['corpus_hash'] or corpus['corpus_hash']!=index['corpus_hash']:
        raise ValueError('Frozen corpus/index hash mismatch')
    if index['model']!='qwen/qwen3-embedding-8b' or index['dimensions']!=4096: raise ValueError('Embedding model or dimensions changed')
    ids=[c['chunk_id'] for c in corpus['chunks']]
    if len(set(ids))!=len(ids) or ids!=index['chunk_ids']: raise ValueError('Chunk IDs/order mismatch')
    with psycopg.connect(os.environ['DATABASE_URL'],connect_timeout=5) as db:
        db.execute('SET TRANSACTION READ ONLY')
        rows=db.execute('SELECT chunk_id,metadata,embedding::text FROM raglab.chunks WHERE corpus_hash=%s',(corpus['corpus_hash'],)).fetchall()
    mapping={cid:(meta,json.loads(vector)) for cid,meta,vector in rows}
    if set(mapping)!=set(ids): raise ValueError('Source PostgreSQL chunk set mismatch')
    for chunk in corpus['chunks']:
        meta,vector=mapping[chunk['chunk_id']]
        if meta!=chunk or len(vector)!=4096 or not all(math.isfinite(x) for x in vector) or not any(vector): raise ValueError('Invalid source metadata/vector')
    return corpus,mapping

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--target',choices=['local','supabase'],default='local')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    corpus,mapping=read_source()
    stats={'corpusHash':corpus['corpus_hash'],'chunks':len(mapping),'dimensions':4096,'pages':len(corpus['pages']),'books':len(set(c['filename'] for c in corpus['chunks']))}
    print(json.dumps(stats))
    if args.dry_run or not args.apply:
        print('DRY RUN: no target writes.'); return
    if args.target=='local':
        target=app_setting('B0_LOCAL_DATABASE_URL'); parsed=urlparse(target)
        if parsed.hostname not in ('127.0.0.1','localhost') or parsed.path not in ('/b0_chat_dev','/b0_chat_test'): raise ValueError('Local import target must be separate B0 database')
    else:
        target=app_setting('B0_IMPORT_DATABASE_URL')
        if not target: raise ValueError('Set B0_IMPORT_DATABASE_URL privately for the verified Supabase target')
        target=verified_cloud_uri(target,app_setting('SUPABASE_URL'))
    with psycopg.connect(target,connect_timeout=10) as db:
        # Serialize import by corpus; rollback all writes if any existing row differs.
        db.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',(corpus['corpus_hash'],))
        db.execute('INSERT INTO public.b0_corpora(corpus_hash,source_hash,model,dimensions,chunk_count,page_count,book_count) VALUES(%s,%s,%s,4096,%s,%s,%s) ON CONFLICT DO NOTHING',
          (corpus['corpus_hash'],corpus['source_hash'],'qwen/qwen3-embedding-8b',stats['chunks'],stats['pages'],stats['books']))
        saved=db.execute('SELECT source_hash,model,dimensions,chunk_count,page_count,book_count FROM public.b0_corpora WHERE corpus_hash=%s',(corpus['corpus_hash'],)).fetchone()
        if saved!=(corpus['source_hash'],'qwen/qwen3-embedding-8b',4096,stats['chunks'],stats['pages'],stats['books']): raise ValueError('Existing corpus header differs')
        with db.cursor() as cur:
            cur.executemany('INSERT INTO public.b0_chunks(corpus_hash,chunk_id,metadata,embedding) VALUES(%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING',
              [(corpus['corpus_hash'],cid,Jsonb(meta),json.dumps(vector)) for cid,(meta,vector) in mapping.items()])
        actual=db.execute('SELECT chunk_id,metadata,embedding::text FROM public.b0_chunks WHERE corpus_hash=%s',(corpus['corpus_hash'],)).fetchall()
        if len(actual)!=len(mapping): raise ValueError('Target count mismatch')
        for cid,meta,vector in actual:
            if cid not in mapping or meta!=mapping[cid][0] or json.loads(vector)!=mapping[cid][1]: raise ValueError('Existing target chunk or embedding differs; transaction rolled back')
    print('Import verified and committed. Re-running preserves identical rows.')
if __name__=='__main__': main()
