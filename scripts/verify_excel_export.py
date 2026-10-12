"""Read-only XLSX integrity checks; never modifies the user's review workbook."""
from pathlib import Path
import json
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/01a100ad-bcd6-7540-8734-1b1dfa58e045'
FILE = OUT / 'RAG_150_QA_450_answers_review.xlsx'
NS = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def verify():
    counts = {'GoldQA':150, 'MainAnswers':450, 'ConversationTrace':180, 'AblationResults':174}
    rows=[json.loads(line) for line in (ROOT/'outputs/study_v1/results.jsonl').read_text(encoding='utf-8').splitlines() if line]
    corpus=json.loads((ROOT/'data/corpus.json').read_text(encoding='utf-8'))
    chunks={c['chunk_id']:c['text'] for c in corpus['chunks']}
    def display_parts(text):
        lines=text.count('\n') + int(not text.endswith('\n'))
        return max(1,(lines+19)//20)
    counts['RetrievedEvidence']=sum(display_parts(chunks[cid]) for r in rows if r['method'] in ('B0','M1','M2') for cid in r['context_ids'])
    with zipfile.ZipFile(FILE) as z:
        workbook = ET.fromstring(z.read('xl/workbook.xml'))
        sheets = [s.attrib['name'] for s in workbook.findall('m:sheets/m:sheet',NS)]
        assert len(sheets)==7, sheets
        tables = {}
        for name in z.namelist():
            if name.startswith('xl/tables/') and name.endswith('.xml'):
                table=ET.fromstring(z.read(name))
                ref=table.attrib['ref']
                import re
                begin,end=[int(re.search(r'\d+$',x).group()) for x in ref.split(':')]
                tables[table.attrib['name']] = end-begin
        for name,count in counts.items():
            assert tables.get(name)==count, (name,tables.get(name),count)
        panes=[];formula_count=0;max_heights={}
        for name in z.namelist():
            if name.startswith('xl/worksheets/sheet') and name.endswith('.xml'):
                sheet=ET.fromstring(z.read(name))
                errors=sheet.findall('.//m:c[@t="e"]',NS)
                assert not errors, (name,[e.attrib for e in errors])
                max_height=max(float(r.get('ht','0')) for r in sheet.findall('m:sheetData/m:row',NS))
                assert max_height<=409.5, (name,max_height)
                max_heights[name]=max_height
                formula_count += len(sheet.findall('.//m:f',NS))
                pane=sheet.find('m:sheetViews/m:sheetView/m:pane',NS)
                if pane is not None:panes.append({'sheet':name,**pane.attrib})
        assert formula_count>=14, formula_count
        assert len(panes)==6, panes
        main_sheet=ET.fromstring(z.read('xl/worksheets/sheet3.xml'))
        source_answers=sorted((r for r in rows if r['method'] in ('B0','M1','M2')),key=lambda r:(r['question_id'],r['method']))
        for index,result in enumerate(source_answers,6):
            saved_row=main_sheet.find(f"m:sheetData/m:row[@r='{index}']",NS)
            for col,value in [('A',result['question_id']),('B',result['method']),('H',result['answer']['answer'])]:
                saved=saved_row.find(f"m:c[@r='{col}{index}']/m:v",NS)
                assert saved is not None and saved.text==value, (index,col,'source text differs')
    report={'file':str(FILE),'sheets':sheets,'table_rows':tables,'formula_count':formula_count,
        'no_cached_formula_errors':True,'freeze_panes':panes,'max_row_heights':max_heights,
        'all_450_answers_preserved_exactly':True,'native_excel_open_tested':False}
    (OUT/'xlsx_integrity.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':verify()
