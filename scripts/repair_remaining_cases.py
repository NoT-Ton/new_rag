"""Repair unresolved gold cases directly from supplied book excerpts; AI verifies before saving."""
from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json
from raglab.study_types import CaseDraft, Verdict, checked_call, encode
from raglab.study_data import client_for, validate_cases, ground_conversation_memory, build_jobs, absence_search, parallel
from raglab.retrieval import load_index

root,config=setup(Path(__file__).resolve().parents[1]); data=root/'data/study_v1'
if (data/'snapshot.json').exists():raise RuntimeError('Do not edit frozen gold')
corpus=read_json(root/'data/corpus.json'); units={u['unit_id']:u for u in corpus['units']}
jobs,assignment=build_jobs(corpus,config.seed); byjob={j['job_id']:j for j in jobs}
index=load_index(root,config,glossary_path=data/'glossary.jsonl',allow_ai_verified=True)
def ev(uid,quote=None):return {'unit_id':uid,'quotes':[quote or units[uid]['text']]}
def facet(desc,*e):return {'description':desc,'evidence':list(e)}
def case(category,q,a,*fs):return CaseDraft(question=q,reference_answer=a,category=category,grounding='corpus',facets=list(fs),history_evidence=[],expected_behavior='ตอบตามหนังสือและอ้างหลักฐาน ไม่เพิ่มข้อมูลจากภายนอก')
def placeholder():return CaseDraft(question='memory',reference_answer='memory',category='memory',grounding='history',facets=[],history_evidence=[],expected_behavior='memory')
fixed={}
u='cd4fb43fed1f8e34.p0018.3'
fixed['c01']=[case('definition','ความเชื่อมั่นของเครื่องมือวิจัยหมายถึงอะไรตามตำรา?','ความเชื่อมั่นหมายถึงความมั่นคงหรือความสม่ำเสมอของผลการวัด',
 facet('ความหมายของความเชื่อมั่น',ev(u,'ความเชื่อมั่น (Reliability) หมายถึง ความมั่นคง หรือความสม่ำเสมอของผลการวัด'))),
 case('term','ค่าตัวเลขที่ใช้แสดงคุณสมบัตินี้เรียกเป็นภาษาอังกฤษว่าอะไร และตามตำรามีค่าสูงสุดเท่าไร?',
 'เรียกว่า Coefficient หรือสัมประสิทธิ์ โดยค่าความเชื่อมั่นไม่เกิน 1.00 หรือ 100%',
 facet('ชื่อศัพท์และขอบเขตของสัมประสิทธิ์',ev(u,'ค่าของความเชื่อมั่นแสดงเป็นตัวเลขที่มีค่าไม่เกิน 1.00 หรือ 100% ซึ่งเรียกว่า สัมประสิทธิ์ (Coefficient)'))),placeholder()]
p='cd4fb43fed1f8e34.p0021.'
fixed['c10']=[case('formula','สูตร KR-21 ตามตำราเขียนอย่างไร และใช้ตัวแปรใดบ้าง?',
 r'$r_t=\frac{n}{n-1}[1-\frac{\bar X(n-\bar X)}{n\sigma_t^2}]$ โดย $r_t$ คือความเชื่อมั่นทั้งฉบับ, $n$ คือจำนวนข้อ, $\bar X$ คือค่าเฉลี่ยคะแนน และ $\sigma_t^2$ คือความแปรปรวนของคะแนนทั้งฉบับ',
 facet('สูตร KR-21',ev(p+'formula_4')),facet('นิยามตัวแปร',ev(p+'text_7'))),
 case('comparison','สูตรนี้กับ KR-20 เหมือนหรือต่างกันอย่างไร ในด้านข้อมูลตัวแปรที่ต้องใช้และเงื่อนไขการให้คะแนนข้อสอบ?',
 'KR-21 ใช้จำนวนข้อ ค่าเฉลี่ยคะแนน และความแปรปรวนทั้งฉบับ ส่วน KR-20 ใช้จำนวนข้อ สัดส่วนผู้ตอบถูก p สัดส่วนผู้ตอบผิด q และความแปรปรวนทั้งฉบับ ทั้งสองสูตรใช้กับแบบทดสอบที่ให้คะแนนถูก 1 และผิด 0',
 facet('เปรียบเทียบตัวแปร',ev(p+'text_5'),ev(p+'text_7')),
 facet('เงื่อนไขคะแนนที่เหมือนกัน',ev(p+'text_3','โดยกําหนดให้ข้อที่ตอบถูกมีค่าเท่ากับ 1 และตอบผิดมีค่าเท่ากับ 0'))),placeholder()]
p='140739e95d1afa6e.p0028.'
fixed['c09']=[case('formula','ในการเปิดตาราง t ของตัวอย่างเปรียบเทียบรายได้ต่อเดือนในตำรา สูตรหา df และตัวเลขที่แทนในสูตรคืออะไร?',
 r'$df=n_1+n_2-2=10+8-2=16$',facet('สูตรและการแทนค่า df',ev(p+'para_1','df = n₁+n₂-2 = 10 +8-2 = 16'))),
 case('comparison','สำหรับการทดสอบแบบสองทาง เปรียบเทียบกรณีกลุ่มตัวอย่างใหญ่กับเล็กในด้านเกณฑ์ขนาดตัวอย่างและสถิติพร้อมเงื่อนไขปฏิเสธ H₀ ตามตำรา',
 r'กลุ่มใหญ่คือ $n\ge30$ ใช้ z และปฏิเสธ H₀ เมื่อ $z>z(\alpha/2)$ หรือ $z<-z(\alpha/2)$ ส่วนกลุ่มเล็กคือ $n<30$ ใช้ t และปฏิเสธ H₀ เมื่อ $t>t(\alpha/2,n_1+n_2-2)$ หรือ $t<-t(\alpha/2,n_1+n_2-2)$',
 facet('กรณีกลุ่มใหญ่',ev(p+'fig_1','4.1 กรณีกลุ่มตัวอย่างมีขนาดใหญ่ (เมื่อ n ≥ 30) • จะปฏิเสธ H₀ เมื่อ z คำนวณ > z(α/2) หรือ z คำนวณ < -z(α/2)')),
 facet('กรณีกลุ่มเล็ก',ev(p+'fig_1','4.2 กรณีกลุ่มตัวอย่างมีขนาดเล็ก (เมื่อ n < 30) • จะปฏิเสธ H₀ เมื่อ t คำนวณ > t(α/2, n₁+n₂-2) หรือ t คำนวณ < -t(α/2, n₁+n₂-2)'))),placeholder()]
u='cd4fb43fed1f8e34.p0022.2'
fixed['c13']=[case('table','ในตารางตัวอย่างที่ 5-4 แบบสอบถามเลือกตอบ 5 ข้อ ผู้เรียนลำดับ 2 มีคะแนนรวมและค่า X² เท่าไร?',
 'คะแนนรวม 4 และ X² เท่ากับ 16',facet('ค่าของผู้เรียนลำดับ 2',ev(u,'2 | 1 | 1 | 1 | 0 | 1 | 4 | 16'))),
 case('comparison','จากตารางนั้น เปรียบเทียบผู้เรียนลำดับ 1 กับลำดับ 10 ในด้านคะแนนรวมและค่า X²',
 'ผู้เรียนลำดับ 1 มีคะแนนรวม 5 และ X² เท่ากับ 25 ส่วนลำดับ 10 มีคะแนนรวม 1 และ X² เท่ากับ 1 จึงมีค่าทั้งสองช่องต่ำกว่าลำดับ 1',
 facet('ค่าของผู้เรียนลำดับ 1',ev(u,'1 | 1 | 1 | 1 | 1 | 1 | 5 | 25')),
 facet('ค่าของผู้เรียนลำดับ 10',ev(u,'10 | 1 | 0 | 0 | 0 | 0 | 1 | 1'))),placeholder()]
fixed['c14']=[case('table','ตารางตัวอย่างที่ 5-4 ของแบบสอบถามเลือกตอบ 5 ข้อ แถวผู้เรียนลำดับ 4 มีคะแนนรวมและ X² เท่าไร?',
 'คะแนนรวม 3 และ X² เท่ากับ 9',facet('ค่าของผู้เรียนลำดับ 4',ev(u,'4 | 1 | 0 | 1 | 0 | 1 | 3 | 9'))),
 case('comparison','จากตารางเดิม เปรียบเทียบผู้เรียนลำดับ 2 กับลำดับ 7 ทั้งคะแนนรวมและ X²',
 'ลำดับ 2 มีคะแนนรวม 4 และ X² เท่ากับ 16 ส่วนลำดับ 7 มีคะแนนรวม 2 และ X² เท่ากับ 4 ลำดับ 2 จึงสูงกว่าลำดับ 7 ทั้งสองช่อง',
 facet('ผู้เรียนลำดับ 2',ev(u,'2 | 1 | 1 | 1 | 0 | 1 | 4 | 16')),
 facet('ผู้เรียนลำดับ 7',ev(u,'7 | 1 | 0 | 0 | 0 | 1 | 2 | 4'))),placeholder()]
u='cd4fb43fed1f8e34.p0014.5'
fixed['c12']=[case('table','ในตารางคะแนนความคิดเห็นของผู้เชี่ยวชาญ 5 คนสำหรับหาค่า IOC แบบทดสอบข้อ 1.2 ได้คะแนนรวมและค่า IOC เท่าไร?',
 'คะแนนรวม 3 และ IOC เท่ากับ .60',facet('แถวข้อ 1.2',ev(u,'1 | 1.2 | 0 | +1 | +1 | 0 | +1 | 3 | .60 | ใช้ได้'))),
 case('comparison','จากตารางนี้ เปรียบเทียบข้อ 1.1 กับข้อ 2.1 ในด้านค่า IOC และข้อสรุปว่าใช้ได้หรือไม่',
 'ข้อ 1.1 มี IOC .80 และสรุปว่าใช้ได้ ส่วนข้อ 2.1 มี IOC -.40 และสรุปว่าใช้ไม่ได้',
 facet('ข้อ 1.1',ev(u,'1 | 1.1 | +1 | +1 | +1 | 0 | +1 | 4 | .80 | ใช้ได้')),
 facet('ข้อ 2.1',ev(u,'2 | 2.1 | 0 | -1 | -1 | -1 | +1 | -2 | -.40 | ใช้ไม่ได้'))),placeholder()]
u='1664d88f6c3001ca.p0023.3'
fixed['c11']=[case('table','ตาราง X และ X² ในตัวอย่างที่ 10-12 ระบุ X² ของแถว X = 7 เท่าไร?',
 'X² เท่ากับ 49',facet('แถว X เท่ากับ 7',ev(u,'7 | 49'))),
 case('comparison','จากตารางนั้น เปรียบเทียบแถวที่สองกับแถวข้อมูลที่หกทั้งค่า X และ X² โดยไม่นับแถวหัวตาราง',
 'แถวที่สองมี X = 2 และ X² = 4 ส่วนแถวข้อมูลที่หกมี X = 9 และ X² = 81 จึงสูงกว่าทั้งค่า X และ X²',
 facet('แถวข้อมูลที่สอง',ev(u,'2 | 4')),facet('แถวข้อมูลที่หก',ev(u,'9 | 81'))),placeholder()]
fixed['c15']=[case('table','ตาราง X และ X² ของตัวอย่างที่ 10-12 มีค่าที่แถวสุดท้ายในแต่ละคอลัมน์เท่าไร?',
 'คอลัมน์ X เป็น 33 และคอลัมน์ X² เป็น 211',facet('แถวสุดท้ายของตาราง',ev(u,'33 | 211'))),
 deepcopy(fixed['c10'][1]),placeholder()]
fixed['c15'][1].question='ขอเปลี่ยนหัวข้อ: KR-21 กับ KR-20 เหมือนหรือต่างกันอย่างไรในด้านตัวแปรที่ต้องใช้และเงื่อนไขการให้คะแนนข้อสอบ?'

def work(job):
 cid=job['job_id']; path=data/'question_jobs'/(cid+'.json')
 if path.exists():return
 if cid in fixed:cases=deepcopy(fixed[cid])
 else:
  draft=read_json(data/'question_drafts'/(cid+'.json'))
  cases=[CaseDraft.model_validate(q) for q in draft['cases']]
 ground_conversation_memory(cases,job)
 ids={e.unit_id for c in cases for f in c.facets for e in f.evidence}
 source={i:units[i] for i in ids}
 assert all(assignment[i]==job['split'] for i in ids),'Split leak'
 validate_cases(cases,job,source)
 client=client_for(root,config,'study_gold',corpus['corpus_hash'])
 verdict=checked_call(client,'Independently verify all gold answers, exact source quotes, category, comparison axes, '
  'dialogue coherence and latest user values using ONLY the supplied book passages. No outside facts. '
  'Synthetic private user facts are allowed only as explicitly stated user inputs. '
  'An unprovided private score cannot be replaced by a textbook example. Return a concise reason and approved verdict.\n'+
  encode({'cases':[c.model_dump() for c in cases],'sources':list(source.values())}),Verdict,max_tokens=1800)
 if not verdict.approved:raise ValueError(cid+': '+verdict.reason)
 absence=[absence_search(c,index,client,config) for c in cases if c.category=='unanswerable']
 rows=[{**c.model_dump(),'question_id':f'{cid}-t{n}','conversation_id':cid,'turn_index':n,'split':job['split'],
  'pattern':job['pattern'],'verification_status':'ai_verified','human_reviewed':False} for n,c in enumerate(cases,1)]
 write_json(path,{'questions':rows,'memory_gold_guard':1,'comparison_review_version':2,'source_groups':sorted(ids),
  'authoring_revision':'source-grounded-editorial-repair','verification':[verdict.model_dump()],
  'absence_checks':absence,'usage':client.summary()})
 print('Editorial repair verified',cid,flush=True)

targets=sys.argv[1:] or ['c01','c09','c10','c13','c16','c17','c19','c20']
parallel([byjob[c] for c in targets],work,4)
