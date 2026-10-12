"""Copy the existing frozen Qwen tokenizer; generate offline parity cases. No API calls."""
from pathlib import Path
import sys, json, shutil, hashlib
APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(ROOT))
from raglab.core import TokenCounter, Chunk, context_text, digest
from raglab.retrieval import pack_ranked
from types import SimpleNamespace

def main():
    from prepare_sections import build
    build()
    assets = APP / 'assets'
    assets.mkdir(exist_ok=True)
    counter = TokenCounter('qwen/qwen3-30b-a3b-instruct-2507', ROOT / 'data/tokenizers')
    paths = list((ROOT / 'data/tokenizers/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots').glob('*/tokenizer.json'))
    source = next(p for p in paths if hashlib.sha256(p.read_bytes()).hexdigest() == counter.fingerprint)
    shutil.copyfile(source, assets / 'qwen-tokenizer.json')
    corpus = json.loads((ROOT / 'data/corpus.json').read_text(encoding='utf-8'))
    assert digest({k:v for k,v in corpus.items() if k != 'corpus_hash'}) == corpus['corpus_hash']
    texts = ['ภาษาไทย: กลุ่มตัวอย่างและประชากร', 'KR-20 = k/(k-1) (1 - Σpq/σ²)', 'สวัสดี\n\nข้อความ 00123 😊', '', '[t2:user] จำนวน 120 คน']
    texts += [c['text'] for c in corpus['chunks'][::157]]
    chunks = [Chunk(**c) for c in corpus['chunks'][:65]]
    index = SimpleNamespace(by_id={c.chunk_id:c for c in chunks})
    cases = []
    for budget in [1,256,1024,4096]:
        packed = pack_ranked(index,[c.chunk_id for c in chunks],counter,budget)
        cases.append({'budget':budget,'ids':[c.chunk_id for c in packed], 'context':context_text(packed),'tokens':counter.count(context_text(packed))})
    (assets/'parity.json').write_text(json.dumps({'tokenizerSha256':counter.fingerprint,'texts':[{'text':t,'ids':counter.tokenizer.encode(t,add_special_tokens=False).ids} for t in texts], 'chunks':[c.__dict__ for c in chunks], 'packCases':cases},ensure_ascii=False),encoding='utf-8')
    (assets/'manifest.json').write_text(json.dumps({'corpusHash':corpus['corpus_hash'],'tokenizerSha256':counter.fingerprint,'tokenizerSource':str(source.relative_to(ROOT))},indent=2),encoding='utf-8')
    print('Prepared existing tokenizer and Python B0 parity fixtures (no paid API).')
if __name__ == '__main__': main()
