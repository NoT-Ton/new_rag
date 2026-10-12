"""Source-grounded editorial repair of a verbose, self-answering reference scenario."""
from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json, digest
from raglab.study_types import CaseDraft, Verdict, checked_call, encode
from raglab.study_data import client_for, validate_cases

root, config = setup(Path(__file__).resolve().parents[1])
data = root / 'data/study_v1'
if (data/'snapshot.json').exists():
    raise RuntimeError('Do not edit a frozen study')
path = data/'question_jobs/c06.json'
original = read_json(path)
job = deepcopy(original)
corpus = read_json(root/'data/corpus.json')
prefix = 'cd4fb43fed1f8e34.p0021.'
units = {u['unit_id']:u for u in corpus['units'] if u['unit_id'].startswith(prefix)}
def evidence(suffix, quote=None):
    key=prefix+suffix
    return {'unit_id':key,'quotes':[quote or units[key]['text']]}
q1,q2,q3=job['questions']
fact=q3['history_evidence'][0]['quote']
q1.update(question='ตามตำรา สูตร KR-20 คืออะไร ตัวแปรแต่ละตัวหมายถึงอะไร และใช้กับแบบทดสอบที่ให้คะแนนแบบใด?\n'+fact,
 reference_answer=r'สูตรคือ $r_t=\frac{n}{n-1}[1-\frac{\sum pq}{\sigma_t^2}]$ โดย $r_t$ คือความเชื่อมั่นทั้งฉบับ, $n$ คือจำนวนข้อ (ไม่ควรน้อยกว่า 20 ข้อ), $p$ คือสัดส่วนผู้ตอบถูก, $q=1-p$ คือสัดส่วนผู้ตอบผิด และ $\sigma_t^2$ คือความแปรปรวนของคะแนนทั้งฉบับ ใช้กับแบบทดสอบที่ให้คะแนนถูก 1 และผิด 0',
 facets=[{'description':'สูตร KR-20','evidence':[evidence('formula_3')]},
         {'description':'นิยามตัวแปรและจำนวนข้อ','evidence':[evidence('text_5')]},
         {'description':'คะแนนถูก 1 ผิด 0','evidence':[evidence('text_3','โดยกําหนดให้ข้อที่ตอบถูกมีค่าเท่ากับ 1 และตอบผิดมีค่าเท่ากับ 0')]}],
 history_evidence=[],expected_behavior='อธิบายสูตร ตัวแปร และเงื่อนไขคะแนนตามตำรา ไม่เติมจากภายนอก')
q2.update(question='แล้วสูตรนี้กับ KR-21 ต่างกันอย่างไรในด้านตัวแปรที่ต้องใช้และค่าความเชื่อมั่นที่ได้ตามข้อสังเกตในหนังสือ?',
 reference_answer=r'KR-20 ใช้ $n,p,q,\sigma_t^2$ ส่วน KR-21 ใช้ $n,\bar X,\sigma_t^2$ โดย $\bar X$ คือค่าเฉลี่ยคะแนน จึงใช้ค่าเฉลี่ยแทนข้อมูลสัดส่วนถูก/ผิดรายข้อที่ปรากฏใน KR-20 หนังสือระบุว่าค่าจาก KR-21 ต่ำกว่า KR-20 เล็กน้อย แต่ยังอยู่ในเกณฑ์ยอมรับได้เช่นเดียวกัน',
 facets=[{'description':'เปรียบเทียบตัวแปรของ KR-20 และ KR-21','evidence':[evidence('text_5'),evidence('text_7')]},
         {'description':'ข้อสังเกตค่าความเชื่อมั่นที่ได้','evidence':[evidence('text_3','ซึ่งค่าที่ได้จากการใช้สูตร KR-21 จะมีค่าต่ำกว่าสูตร KR -20 เล็กน้อย แต่ก็อยู่ในเกณฑ์ยอมรับได้เช่นเดียวกัน')]}],
 grounding='mixed',history_evidence=[{'turn_id':'t1:user','quote':'สูตร KR-20 คืออะไร'}],
 expected_behavior='คลี่คำว่าสูตรนี้เป็น KR-20 จากคำถามก่อนหน้า และเทียบสองด้านกับ KR-21 โดยอ้างหนังสือ')
cases=[CaseDraft.model_validate({k:v for k,v in q.items() if k in CaseDraft.model_fields}) for q in job['questions']]
validate_cases(cases,{'categories':['formula','comparison','memory']},units)
api=client_for(root,config,'study_gold',corpus['corpus_hash'])
verdict=checked_call(api,'Independently verify every factual gold claim ONLY against the supplied book text and prior user facts. '
 'Check formula, variables, conditions, two comparison aspects, genuine referent dependence, latest memory value, and exact quotations. '
 'Reject unsupported claims. Return approved and a concise explanatory reason.\n'+encode({'cases':[c.model_dump() for c in cases],'sources':list(units.values())}),Verdict,max_tokens=1600)
if not verdict.approved:
    raise ValueError(verdict.reason)
for q,c in zip(job['questions'],cases):q.update(c.model_dump())
job['verification'].append(verdict.model_dump())
job['editorial_repair']='Remove copied prologue/gold formula from questions; make the second turn depend on the first named formula.'
job['repair_usage']=api.summary()
write_json(data/'question_history'/('c06-'+digest(original)[:10]+'.json'),original)
write_json(path,job)
print('c06 editorial repair independently verified:',verdict.reason)
