"""Verify both migrations in an isolated Supabase schema; always roll back.

No production tables, browser sessions, corpus rows or grants are modified.
Uses the already-configured, project-verified session-pooler connection.
"""
import json, uuid
from pathlib import Path
import psycopg
from psycopg.types.json import Jsonb
from import_corpus import app_setting, verified_cloud_uri

APP=Path(__file__).resolve().parents[1]

def main():
    uri=verified_cloud_uri(app_setting('B0_IMPORT_DATABASE_URL'), app_setting('SUPABASE_URL'))
    schema='b0_verify_'+uuid.uuid4().hex
    with psycopg.connect(uri,connect_timeout=12) as db:
        try:
            db.execute('SET LOCAL statement_timeout=30000')
            assert db.execute("SELECT 1 FROM pg_extension WHERE extname='vector'").fetchone()
            db.execute(f'CREATE SCHEMA {schema}')
            for file in sorted((APP/'supabase/migrations').glob('*.sql')):
                sql=file.read_text(encoding='utf-8').replace('public',schema)
                # The existing vector extension may live in public. Only table
                # and function references are isolated; reuse its type read-only.
                sql=sql.replace(f'{schema},extensions',f'{schema},public,extensions')
                sql=sql.replace('BEGIN;\n','').replace('COMMIT;\n','')
                db.execute(sql)
            def call(op,payload,token='context-test-browser'):
                return db.execute(f'SELECT {schema}.b0_dispatch(%s,%s,%s)',(op,Jsonb(payload),token)).fetchone()[0]
            call('session_set',{'studentCode':'context-migration-test'})
            room=call('conversation_create',{})['id']
            request=str(uuid.uuid4())
            payload={'conversationId':room,'requestId':request,'message':'คำถาม','rateLimit':60}
            first=call('begin',payload)
            diagnostic={'stage':'answer','attempt':1,'rule':'citation_reference','finishReason':'stop','inputTokens':20,'outputTokens':10,'contextIds':[]}
            call('fail',{'conversationId':room,'requestId':request,'lease':first['lease'],'error':'test failure','usage':[{'kind':'answer'}],'diagnostics':[diagnostic]})
            retry=call('begin',payload)
            assert retry['history']==[] and retry['lease']!=first['lease']
            answer={'answer':{'answer':'คำตอบสำเร็จ','citations':[],'history_citations':[],'insufficient_evidence':True,'missing_information':[],'needs_clarification':False},'resolution':{'context_mode':'standalone','selected_turn_ids':[]},'mode':'fixture'}
            call('finish',{'conversationId':room,'requestId':request,'lease':retry['lease'],'result':answer,'usage':[{'kind':'answer'}],'diagnostics':[{**diagnostic,'rule':'accepted'}]})
            assert call('begin',payload)['replay'] is True
            rows=call('messages',{'conversationId':room})
            assert len(rows)==2 and all(m['status']=='complete' for m in rows)
            stored=db.execute(f'SELECT diagnostics FROM {schema}.b0_requests WHERE id=%s',(request,)).fetchone()[0]
            assert len(stored)==2 and stored[0]['attempts'][0]['rule']=='citation_reference' and stored[1]['attempts'][0]['rule']=='accepted'
            next_request=call('begin',{**payload,'requestId':str(uuid.uuid4()),'message':'ความหมายของสถิติ'})
            assert len(next_request['history'])==2
            # New RPC has no public grant, and retrieving a missing ID is harmless.
            assert not db.execute("SELECT has_function_privilege('anon',%s,'EXECUTE')",(f'{schema}.b0_get_chunks(text,text[])',)).fetchone()[0]
            assert db.execute(f'SELECT * FROM {schema}.b0_get_chunks(%s,%s)',('x',['missing'])).fetchall()==[]
            print(json.dumps({'status':'passed','checks':['migration_sql','retry_new_lease','failed_history_excluded','replay','two_messages_after_retry','diagnostics_all_attempts','history_legacy_compatible','rpc_anon_denied'],'rollback':True}))
        finally:
            db.rollback()

if __name__=='__main__': main()
