"""Apply the reviewed additive web migration to the configured, verified project.
Stops if the existing dispatch function differs from either known version.
"""
from pathlib import Path
import json, re
import psycopg
from import_corpus import app_setting, verified_cloud_uri
APP=Path(__file__).resolve().parents[1]

def body(sql):
    function=sql[sql.index('CREATE OR REPLACE FUNCTION public.b0_dispatch('):]
    return re.search(r'AS \$\$(.*?)\$\$;',function,re.S).group(1).strip()

def main():
    old=(APP/'supabase/migrations/001_b0_chat.sql').read_text(encoding='utf-8')
    new=(APP/'supabase/migrations/002_context_sections.sql').read_text(encoding='utf-8')
    uri=verified_cloud_uri(app_setting('B0_IMPORT_DATABASE_URL'),app_setting('SUPABASE_URL'))
    with psycopg.connect(uri,connect_timeout=12) as db:
        db.execute("SET LOCAL lock_timeout='5s'")
        db.execute("SET LOCAL statement_timeout='30s'")
        current=db.execute("SELECT prosrc FROM pg_proc WHERE oid='public.b0_dispatch(text,jsonb,text)'::regprocedure").fetchone()[0].replace('\r\n','\n').strip()
        previous=body(new).replace(",'resolution',m.metadata->'resolution'",'')
        if current not in (body(old),previous,body(new)):
            raise ValueError('Existing dispatch differs from reviewed versions; migration not applied')
        corpus=app_setting('B0_CORPUS_HASH')
        before=db.execute('SELECT count(*) FROM public.b0_chunks WHERE corpus_hash=%s',(corpus,)).fetchone()[0]
        if before!=3157: raise ValueError('Unexpected web corpus; migration not applied')
        db.execute(new.replace('BEGIN;\n','').replace('COMMIT;\n',''))
        assert db.execute('SELECT count(*) FROM public.b0_chunks WHERE corpus_hash=%s',(corpus,)).fetchone()[0]==before
        db.execute("NOTIFY pgrst, 'reload schema'")
    print(json.dumps({'status':'applied','migration':'002_context_sections','corpusChunksUnchanged':before,'existingHistoryPreserved':True}))

if __name__=='__main__': main()
