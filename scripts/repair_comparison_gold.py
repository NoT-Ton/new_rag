"""Repair comparison questions from literal book excerpts before refreezing gold."""
from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json, digest
from raglab.study_data import client_for, validate_cases, parallel, ground_conversation_memory, build_jobs
from raglab.study_types import CaseDraft, Verdict, checked_call, encode

root,config=setup(Path(__file__).resolve().parents[1]);data=root/'data/study_v1'
if (data/'snapshot.json').exists():raise RuntimeError('Archive the uncompleted draft pilot first; never mutate locked gold')
corpus=read_json(root/'data/corpus.json');units={u['unit_id']:u for u in corpus['units']}
jobs,assignment=build_jobs(corpus,config.seed);byjob={j['job_id']:j for j in jobs}
def ev(uid,quote=None):return {'unit_id':uid,'quotes':[quote or units[uid]['text']]}
def f(desc,*e):return {'description':desc,'evidence':list(e)}
def c(q,a,*facets):return dict(question=q,reference_answer=a,category='comparison',grounding='corpus',facets=list(facets),history_evidence=[],expected_behavior='เปรียบเทียบสองรายการครบทุกด้านที่ถาม โดยอ้างเฉพาะตำรา')
fix={}
p='140739e95d1afa6e.p0015.'
fix['s031']=c('เปรียบเทียบการทดสอบสมมติฐานแบบหางเดียวกับสองหาง ทั้งชื่อภาษาอังกฤษและลักษณะทิศทางของ H₁ ที่ใช้เลือกการทดสอบ',
 'หางเดียวเรียกว่า One-Tailed Test ใช้เมื่อ H₁ มีทิศทาง ส่วนสองหางเรียกว่า Two-Tailed Test ใช้เมื่อ H₁ ไม่มีทิศทาง',
 f('ชื่อภาษาอังกฤษ',ev(p+'b04'),ev(p+'b05')),f('เงื่อนไขทิศทาง H₁',ev(p+'b06')))
p='5a14947d49a5b128.p0025.'
fix['s032']=c('เปรียบเทียบสูตรค่าเฉลี่ยกับสูตรส่วนเบี่ยงเบนมาตรฐานในตัวอย่างโครงร่างวิจัย ทั้งรูปสูตรและตัวหารที่ปรากฏในสูตร',
 r'ค่าเฉลี่ยใช้ $\bar X=\sum X/N$ โดยตัวหารคือ N ส่วนส่วนเบี่ยงเบนมาตรฐานใช้ $SD=\sqrt{\sum(X-\bar X)^2/(n-1)}$ โดยตัวหารภายในรากคือ n-1',
 f('สูตรค่าเฉลี่ยและตัวหาร',ev(p+'13')),f('สูตรส่วนเบี่ยงเบนมาตรฐานและตัวหาร',ev(p+'15')))
u='1664d88f6c3001ca.p0004.table-1'
nom=next(x for x in units[u]['text'].splitlines() if x.startswith('นามบัญญัติ (Nominal) |'))
ord=next(x for x in units[u]['text'].splitlines() if x.startswith('เรียงลำดับ (Ordinal) |'))
fix['s036']=c('เปรียบเทียบข้อมูลนามบัญญัติกับข้อมูลเรียงลำดับในด้านคุณสมบัติของตัวเลขและตัวอย่างที่ตำรายกไว้',
 'นามบัญญัติจำแนกเป็นกลุ่มหรือประเภท ตัวเลขไม่มีความหมายเชิงปริมาณ เช่น เพศหรือศาสนา ส่วนเรียงลำดับจัดเป็นกลุ่มและเรียงอันดับได้ แต่ไม่ได้สรุปว่าปริมาณต่างกันเท่าไร เช่น ขนาดใหญ่/กลาง/เล็ก หรือระดับรายได้สูง/ปานกลาง/ต่ำ',
 f('นามบัญญัติ: คุณสมบัติและตัวอย่าง',ev(u,nom)),f('เรียงลำดับ: คุณสมบัติและตัวอย่าง',ev(u,ord)))
p='cd4fb43fed1f8e34.p0028.'
fix['s037']=c('เปรียบเทียบความยากง่ายกับอำนาจจำแนกของข้อสอบ ทั้งสิ่งที่พิจารณาและเกณฑ์คุณภาพที่ตำราระบุ',
 'ความยากง่ายพิจารณาสัดส่วนผู้ตอบถูกและผิด โดยช่วง .20–.80 ถือว่าเหมาะสม ส่วนอำนาจจำแนกพิจารณาความสามารถแยกกลุ่ม เช่น กลุ่มเก่งกับกลุ่มอ่อน ค่า D เป็นบวกสูงแสดงว่าแยกได้ดี และ D > .40 จัดว่าดีมาก',
 f('ความยากง่าย: ความหมายและเกณฑ์',ev(p+'2'),ev(p+'3')),f('อำนาจจำแนก: ความหมายและเกณฑ์',ev(p+'5'),ev(p+'6')))
fix['s039']=c('เปรียบเทียบตัวอย่างการทดสอบ z แบบทางเดียวและสองทางที่ระดับ .05 ในตำรา ทั้งสมมติฐาน H₁ และค่าวิกฤติที่ใช้ปฏิเสธ H₀',
 r'ตัวอย่างทางเดียวกำหนด $H_1:\mu_1>\mu_2$ และปฏิเสธ H₀ เมื่อ z มากกว่าหรือเท่ากับ 1.645 ส่วนสองทางกำหนด $H_1:\mu_1\ne\mu_2$ และปฏิเสธ H₀ เมื่อ z มากกว่าหรือเท่ากับ 1.96 หรือน้อยกว่าหรือเท่ากับ -1.96',
 f('ทางเดียว: H₁ และค่าวิกฤติ',ev('140739e95d1afa6e.p0017.5')),
 f('สองทาง: H₁ และค่าวิกฤติ',ev('140739e95d1afa6e.p0018.1')))
p='cd4fb43fed1f8e34.p0019.'
fix['s040']=c('เปรียบเทียบการทดสอบซ้ำกับการใช้ข้อสอบเหมือนกัน ในด้านวิธีจัดการทดสอบและข้อจำกัดที่ตำราระบุ',
 'การทดสอบซ้ำใช้ฉบับเดียวกันสองครั้งต่างเวลาแล้วหาสหสัมพันธ์ ปัญหาคือการเคยตอบคำถามอาจกระทบค่าสหสัมพันธ์ ส่วนการใช้ข้อสอบเหมือนกันใช้สองฉบับที่มีคุณลักษณะเหมือนกันแล้วหาสหสัมพันธ์ ปัญหาคือจัดหาสองฉบับที่เหมือนกันทุกประการตามเงื่อนไขได้ยาก',
 f('ทดสอบซ้ำ: วิธีและข้อจำกัด',ev(p+'2')),f('ข้อสอบเหมือนกัน: วิธีและข้อจำกัด',ev(p+'9')))
fix['s041']=c('เปรียบเทียบการทดสอบซ้ำกับการทดสอบแบบแบ่งครึ่ง ทั้งจำนวนครั้งที่ทดสอบและชุดคะแนนที่นำไปหาสหสัมพันธ์',
 'การทดสอบซ้ำทำสองครั้งต่างเวลาด้วยฉบับเดียวกัน และหาสหสัมพันธ์ระหว่างคะแนนสองครั้ง ส่วนแบบแบ่งครึ่งทดสอบครั้งเดียวด้วยฉบับเดียว แล้วหาสหสัมพันธ์ระหว่างคะแนนข้อคู่กับข้อคี่',
 f('ทดสอบซ้ำ: จำนวนครั้งและคะแนน',ev(p+'2')),f('แบ่งครึ่ง: จำนวนครั้งและคะแนน',ev(p+'10')))
p='1664d88f6c3001ca.p0028.'
fix['s043']=c('เปรียบเทียบ Pretest กับ Posttest ในตัวอย่างที่ 10-15 ทั้งค่าเฉลี่ย ส่วนเบี่ยงเบนมาตรฐาน และค่า CS ที่ตำราคำนวณไว้',
 'Pretest มีค่าเฉลี่ย 78.5, SD 1.286 และ CS .0163 ส่วน Posttest มีค่าเฉลี่ย 82, SD .978 และ CS .0119',
 f('ค่าเฉลี่ยและ SD',ev(p+'4')),f('CS ก่อนบทเรียน',ev(p+'6')),f('CS หลังบทเรียน',ev(p+'7')))
p='5a14947d49a5b128.p0025.'
fix['c07']=c('ในการวิจัยตัวอย่างเดียวกันนี้ กลุ่มทดลองกับกลุ่มควบคุมต่างกันอย่างไรทั้งวิธีเรียนและการตอบแบบสอบถามความพึงพอใจ?',
 'กลุ่มทดลองศึกษาบทเรียนคอมพิวเตอร์ด้วยตนเอง ส่วนกลุ่มควบคุมเรียนตามปกติในชั้นเรียนโดยผู้สอน และเฉพาะกลุ่มทดลองเท่านั้นที่ตอบแบบสอบถามความพึงพอใจ',
 f('วิธีเรียนของทั้งสองกลุ่ม',ev(p+'3')),f('การตอบแบบสอบถาม',ev(p+'5')))

def work(job):
 cid=job['job_id'];path=data/'question_jobs'/(cid+'.json');old=read_json(path)
 if old.get('editorial_comparison_revision')==3:return
 updated=deepcopy(old);which=1 if job['conversation_id'] else 0
 updated['questions'][which].update(fix[cid])
 cases=[CaseDraft.model_validate({k:v for k,v in q.items() if k in CaseDraft.model_fields}) for q in updated['questions']]
 if job['conversation_id']:ground_conversation_memory(cases,job)
 ids={e.unit_id for q in cases for f in q.facets for e in f.evidence};source={i:units[i] for i in ids}
 assert all(assignment[i]==job['split'] for i in ids)
 validate_cases(cases,job,source)
 api=client_for(root,config,'study_gold',corpus['corpus_hash'])
 verdict=checked_call(api,'Independently verify these comparison gold cases ONLY from supplied book text. '
  'Check BOTH named items and ALL requested comparison aspects. Check exact formulas, values and quotes. '
  'Do not import external knowledge. Accept faithful paraphrases of the supplied textbook even if its phrasing is unusual. '
  'Also verify any companion question and user-memory answer. Return a concise explanatory reason and approved boolean.\n'+
  encode({'cases':[q.model_dump() for q in cases],'sources':list(source.values())}),Verdict,max_tokens=1800)
 if not verdict.approved:raise ValueError(cid+': '+verdict.reason)
 for q,c in zip(updated['questions'],cases):q.update(c.model_dump())
 updated['verification'].append(verdict.model_dump());updated['editorial_comparison_revision']=3
 updated['editorial_usage']=api.summary();updated['source_groups']=sorted(ids)
 write_json(data/'question_history'/(cid+'-'+digest(old)[:10]+'.json'),old);write_json(path,updated)
 print('Comparison repaired and verified',cid,flush=True)

parallel([byjob[k] for k in fix],work,4)
