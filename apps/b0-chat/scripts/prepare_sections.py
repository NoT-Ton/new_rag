"""Build a web-only heading lookup from frozen units; never modify/re-embed corpus."""
from pathlib import Path
import json, sys
APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(ROOT))
from raglab.core import digest

def build():
    corpus = json.loads((ROOT/'data/corpus.json').read_text(encoding='utf-8'))
    assert digest({k:v for k,v in corpus.items() if k != 'corpus_hash'}) == corpus['corpus_hash']
    chunks = {}
    for c in corpus['chunks']:
        chunks.setdefault(c['unit_id'], []).append(c['chunk_id'])
    sections, current = [], None
    for unit in corpus['units']:
        if current and current['documentId'] != unit['document_id']:
            current = None
        if unit['kind'] == 'heading':
            current = {'id':unit['unit_id'], 'documentId':unit['document_id'],
                       'filename':unit['filename'], 'title':unit['text'], 'chunkIds':[]}
            sections.append(current)
        if current:
            current['chunkIds'].extend(chunks[unit['unit_id']])
    data = {'version':'web-context-sections-v1','corpusHash':corpus['corpus_hash'],'sections':sections,
            'corpusChunkIds':[c['chunk_id'] for c in corpus['chunks']]}
    (APP/'assets/sections.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    names=['ความหมายของสถิติ','คุณลักษณะเฉพาะของการวิจัย','จุดมุ่งหมายทั่วไปของการวิจัย','การวิจัยกับวิธีการระบบ (System Approach)','ขั้นตอนการวิจัย']
    selected={cid for section in sections if section['title'] in names for cid in section['chunkIds']}
    fixture={'corpusHash':corpus['corpus_hash'],'chunks':[c for c in corpus['chunks'] if c['chunk_id'] in selected]}
    (APP/'assets/section-fixtures.json').write_text(json.dumps(fixture,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Web section index: {len(sections)} headings; original corpus and vectors unchanged.')

if __name__ == '__main__': build()
