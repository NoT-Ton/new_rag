"""Create only b0_chat_dev/b0_chat_test, never modify the research database."""
from pathlib import Path
import argparse, os, json
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from dotenv import load_dotenv
APP=Path(__file__).resolve().parents[1]
ROOT=APP.parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    load_dotenv(ROOT/'.env')
    params=conninfo_to_dict(os.environ['DATABASE_URL'])
    if params.get('host') not in ('127.0.0.1','localhost') or params.get('dbname')!='raglab':
        raise ValueError('Expected the local raglab source instance')
    dbname='b0_chat_test' if args.test else 'b0_chat_dev'
    with psycopg.connect(make_conninfo(**params),autocommit=True,connect_timeout=5) as db:
        exists=db.execute('SELECT 1 FROM pg_database WHERE datname=%s',(dbname,)).fetchone()
        if not exists: db.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(dbname)))
    params['dbname']=dbname
    target=make_conninfo(**params)
    with psycopg.connect(target) as db:
        for migration in sorted((APP/'supabase/migrations').glob('*.sql')):
            db.execute(migration.read_text(encoding='utf-8').replace('BEGIN;\n','').replace('COMMIT;\n',''))
    if not args.test:
        config={'B0_STORE':'local','B0_LOCAL_DATABASE_URL':target,'B0_MODEL_MODE':'fixture',
          'B0_CORPUS_HASH':json.loads((ROOT/'data/index.json').read_text())['corpus_hash'],
          'B0_RATE_LIMIT_PER_MINUTE':'10','B0_REQUEST_TIMEOUT_SECONDS':'180'}
        # pg's JS driver requires a URI, not libpq keyword arguments.
        from urllib.parse import quote
        config['B0_LOCAL_DATABASE_URL']=f"postgresql://{quote(params['user'],safe='')}:{quote(params.get('password',''),safe='')}@{params['host']}:{params.get('port','5432')}/{dbname}"
        destination=APP/'.env.local'
        if not destination.exists(): destination.write_text('\n'.join(f'{k}={v}' for k,v in config.items())+'\n',encoding='utf-8')
    print(f'{dbname}: migration applied; existing .env.local preserved; no research data changed.')
if __name__=='__main__': main()
