from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from raglab.core import digest, write_json, write_jsonl
from raglab.conversation import history_tokens, transcript
from raglab.study_types import encode
from raglab.study_v2.base import decode_structured
from raglab.study_v2.grading import RoundGrade, grade_trial
from raglab.study_v2.m3 import M3_VERSION, rank_batch_schema, rank_span_catalog
from scripts.verify_study_v2_results import check_answer_prompt, check_answer_output, check_grade, check_history, check_m3_cached_judgments, check_m3_trace, check_pdf_request_provenance, original_json


class Counter:
    def count(self,text):
        return len(text)


class VerificationTests(unittest.TestCase):
    def test_actual_answer_request_found_before_appended_m3_rerank_events(self):
        row={"question":"current", "current_user_turn_id":"t1:user","resolution":{},"history_visible":[],"memory":[],
             "context":"book", "resolved_query":"current", "history_tokens":history_tokens([],[],Counter()),
             "usage":{"events":[{"cache_key":"answer"},{"cache_key":"rerank"}]}}
        payload={"question":"current","current_user_turn_id":"t1:user","resolution":{},"history":[],"memory":[],"textbook_evidence":"book"}
        def cached(name,prompt):
            return {"_request":{"payload":{"response_format":{"json_schema":{"name":name}},"messages":[{}, {"content":prompt}]}}}
        cache={"answer":cached("ChatAnswer","instructions\n"+encode(payload)),
               "rerank":cached("M3RankBatch_5","instructions\n"+encode({"query":"current","candidates":[]}))}
        check_answer_prompt(row,Counter(),cache)
        payload["reference_answer"]="leaked gold"
        cache["answer"]=cached("ChatAnswer",encode(payload))
        with self.assertRaisesRegex(ValueError,"Gold fields"):
            check_answer_prompt(row,Counter(),cache)

    def test_original_request_json_order_is_retained_for_token_count(self):
        value=original_json('prefix {"question":"q","history":[{"turn_id":"t1:user","role":"user","content":"actual"}]} extra', '{"question":')
        self.assertEqual(list(value['history'][0]),['turn_id','role','content'])

    def test_strict_cached_answer_output_preserves_text_and_metadata_repair(self):
        from raglab.study_types import ChatAnswer
        from pydantic import ValidationError
        answer=ChatAnswer(answer='known [u.c000] [t1:user]',citations=[],history_citations=[],
            insufficient_evidence=False,missing_information=[],needs_clarification=False)
        cache={'answer':{'_request':{'payload':{'response_format':{'json_schema':{'name':'ChatAnswer'}}}},
            'choices':[{'message':{'content':answer.model_dump_json()}}]}}
        row={'usage':{'events':[{'cache_key':'answer'}]},'citation_metadata_repair':{'citations':[],'history_citations':[]},
            'answer':{**answer.model_dump(),'citations':['u.c000'],'history_citations':['t1:user']}}
        check_answer_output(row,cache)
        row['answer']['answer']='invented answer'
        with self.assertRaisesRegex(ValueError,'actual cached ChatAnswer'):
            check_answer_output(row,cache)
        row.update(method='M2_no_history',question_id='q')
        limitation=check_answer_output(row,cache,allow_immutable_reuse=True)
        self.assertIn('answer',limitation['changed_fields'])
        self.assertEqual(limitation['immutable_source_answer_hash'],digest(row['answer']))
        cache['answer']['choices'][0]['message']['content']=answer.model_dump_json().replace('known','known\nline')
        with self.assertRaises(ValidationError):
            check_answer_output(row,cache)

    def test_history_must_be_own_actual_previous_answer_and_control_replay(self):
        first={"question_id":"c-t1","method":"M3","conversation_id":"c","turn_index":1,"question":"first",
               "answer":{"answer":"actual M3"}}
        row={"question_id":"c-t2","method":"M3","conversation_id":"c","turn_index":2,
             "history_before":transcript([first]),"history_visible":transcript([first]),"memory":[]}
        row['history_hash']=digest(row['history_before'])
        lookup={('c-t1','M3'):first,('c-t2','M3'):row}
        check_history(row,lookup)
        changed=deepcopy(row);changed['history_before'][1]['content']='another method or gold'
        changed['history_hash']=digest(changed['history_before'])
        with self.assertRaisesRegex(ValueError,'another method'):
            check_history(changed,lookup)
        control=deepcopy(row);control['method']='M3_no_history';control['history_before']=[]
        control['history_visible']=[];control['memory']=[];control['history_hash']=digest([]);control['history_enabled']=False
        check_history(control,lookup)
        control['memory']=[{'source_turn_id':'t1:user','role':'user','quote':'first'}]
        with self.assertRaisesRegex(ValueError,'History-off'):
            check_history(control,lookup)
        row['trace']={'version':M3_VERSION,'query':'q','seed_candidates':['u.c000'],
            'rrf_scores':{'u.c000':1.},'bundle_hash':'bundle','judgments':{},
            'candidate_core':{'u.c000':['u.c000']},'candidate_neighbors':{'u.c000':[]},
            'rerank_batches':[{'candidate_ids':['u.c000'],'raw_wire':{'candidate_0':'actual'}}],
            'reranked_seeds':['u.c000']}
        control=deepcopy(row);control['method']='M3_seed_context'
        control['trace']['replayed_main_ranking']=True
        check_history(control,lookup)
        control['trace']['rerank_batches'][0]['raw_wire']={}
        with self.assertRaisesRegex(ValueError,'share main rerank_batches'):
            check_history(control,lookup)

    def test_m3_quote_and_bundle_provenance_rejects_invented_evidence(self):
        trace={'version':M3_VERSION,'rerank_batches':[{'candidate_ids':['u.c000']}],
            'seed_candidates':['u.c000'],'rrf_scores':{'u.c000':1.},'candidate_core':{'u.c000':['u.c000']},
            'candidate_neighbors':{'u.c000':[]},'judgments':{'u.c000':{'relevance':3,'quotes':[{'chunk_id':'u.c000','quote':'known'}]}},
            'reranked_seeds':['u.c000']}
        trace['bundle_hash']=digest({'u.c000':{'core':['u.c000'],'neighbors':[]}})
        row={'method':'M3','trace':trace}
        check_m3_trace(row,{'u.c000':{'text':'known source'}})
        trace['judgments']['u.c000']['quotes'][0]['quote']='invented'
        with self.assertRaisesRegex(ValueError,'Nonliteral M3'):
            check_m3_trace(row,{'u.c000':{'text':'known source'}})
        trace['judgments']['u.c000'].update(relevance=1,quotes=[])
        check_m3_trace(row,{'u.c000':{'text':'known source'}})
        trace['judgments']['u.c000']['relevance']=2
        with self.assertRaisesRegex(ValueError,'Direct-support'):
            check_m3_trace(row,{'u.c000':{'text':'known source'}})

    def test_cached_m3_output_and_source_spans_match_saved_judgments(self):
        chunk={'text':'known source','filename':'book.pdf','pdf_page':1,'printed_page':'1','kind':'text'}
        trace={'version':M3_VERSION,'query':'known','seed_candidates':['u.c000'],'candidate_core':{'u.c000':['u.c000']},
            'candidate_neighbors':{'u.c000':[]},'judgments':{'u.c000':{'relevance':3,'reason':'literal\nreason',
                'quotes':[{'chunk_id':'u.c000','quote':'known source'}]}}}
        supplied={'query':'known','candidates':[{'output_slot':'candidate_0','seed_chunk_id':'u.c000','chunks':[
            {'chunk_id':'u.c000','file':'book.pdf','pdf_page':1,'printed_page':'1','kind':'text',
                'ordered_source_spans':[{'span_id':'q0','text':'known source'}]}]}]}
        schema=rank_batch_schema(supplied['candidates'])
        request={'response_format':{'json_schema':{'name':schema.__name__,'schema':schema.model_json_schema()}},
            'messages':[{}, {'content':encode(supplied)}]}
        content='{"candidate_0":{"relevance":3,"span_ids":["q0"],"reason":"literal\nreason"}}'
        def provenance(raw):
            return {'candidate_ids':['u.c000'],'input_hash':digest(supplied),
                'span_catalog_hash':digest(rank_span_catalog(supplied['candidates'])),
                'schema_name':schema.__name__,'schema_hash':digest(schema.model_json_schema()),
                'raw_wire':decode_structured(schema,raw).model_dump()}
        trace['rerank_batches']=[provenance(content)]
        cache={'rank':{'_request':{'payload':request},'choices':[{'message':{'content':content}}]}}
        row={'method':'M3','trace':trace,'usage':{'events':[{'cache_key':'rank'}]}}
        check_m3_cached_judgments(row,{'u.c000':chunk},cache)
        for field in ('input_hash','span_catalog_hash','schema_hash','raw_wire'):
            changed=deepcopy(row);changed['trace']['rerank_batches'][0][field]='tampered'
            with self.assertRaisesRegex(ValueError,'batch wire provenance'):
                check_m3_cached_judgments(changed,{'u.c000':chunk},cache)
        trace['judgments']['u.c000']['relevance']=4
        with self.assertRaisesRegex(ValueError,'actual cached reranker output'):
            check_m3_cached_judgments(row,{'u.c000':chunk},cache)
        trace['judgments']['u.c000'].update(relevance=1,quotes=[])
        cache['rank']['choices'][0]['message']['content']=content.replace('"relevance":3','"relevance":1').replace('["q0"]','[]')
        trace['rerank_batches']=[provenance(cache['rank']['choices'][0]['message']['content'])]
        check_m3_cached_judgments(row,{'u.c000':chunk},cache)

    def test_cached_m3_schema_and_wire_cannot_borrow_another_candidate_span(self):
        from pydantic import ValidationError
        chunks={cid:{'text':text,'filename':'book.pdf','pdf_page':1,'printed_page':'1','kind':'text'}
            for cid,text in (('u.c000','first source'),('v.c000','second source'))}
        sources=[{'output_slot':f'candidate_{i}','seed_chunk_id':cid,'chunks':[
            {'chunk_id':cid,'file':'book.pdf','pdf_page':1,'printed_page':'1','kind':'text',
             'ordered_source_spans':[{'span_id':f'q{i}','text':chunks[cid]['text']}]}]}
            for i,cid in enumerate(chunks)]
        supplied={'query':'compare','candidates':sources}
        schema=rank_batch_schema(sources)
        wire=schema.model_validate({'candidate_0':{'relevance':3,'span_ids':['q0'],'reason':'first'},
            'candidate_1':{'relevance':2,'span_ids':['q1'],'reason':'second'}})
        catalog=rank_span_catalog(sources)
        trace={'version':M3_VERSION,'query':'compare','seed_candidates':list(chunks),
            'candidate_core':{cid:[cid] for cid in chunks},'candidate_neighbors':{cid:[] for cid in chunks},
            'judgments':{cid:{'relevance':3-i,'reason':('first','second')[i],'quotes':[catalog[f'q{i}']]}
                for i,cid in enumerate(chunks)},
            'rerank_batches':[{'candidate_ids':list(chunks),'input_hash':digest(supplied),
                'span_catalog_hash':digest(catalog),'schema_name':schema.__name__,
                'schema_hash':digest(schema.model_json_schema()),'raw_wire':wire.model_dump()}]}
        request={'response_format':{'json_schema':{'name':schema.__name__,'schema':schema.model_json_schema()}},
            'messages':[{}, {'content':encode(supplied)}]}
        cache={'rank':{'_request':{'payload':request},'choices':[{'message':{'content':wire.model_dump_json()}}]}}
        row={'method':'M3','trace':trace,'usage':{'events':[{'cache_key':'rank'}]}}
        check_m3_cached_judgments(row,chunks,cache)
        cache['rank']['choices'][0]['message']['content']=wire.model_dump_json().replace('"q0"','"q1"')
        with self.assertRaises(ValidationError):
            check_m3_cached_judgments(row,chunks,cache)
        cache['rank']['choices'][0]['message']['content']=wire.model_dump_json().replace('["q0"]','[]')
        with self.assertRaises(ValidationError):
            check_m3_cached_judgments(row,chunks,cache)
        cache['rank']['choices'][0]['message']['content']=wire.model_dump_json()
        for branch in request['response_format']['json_schema']['schema']['properties']['candidate_0']['anyOf']:
            definition=branch['$ref'].split('/')[-1]
            request['response_format']['json_schema']['schema']['$defs'][definition]['properties']['span_ids']['items']={'enum':['q0','q1'],'type':'string'}
        with self.assertRaisesRegex(ValueError,'per-candidate batch schema'):
            check_m3_cached_judgments(row,chunks,cache)

    def test_research_decoder_preserves_literal_newlines_and_rejects_other_controls(self):
        from pydantic import create_model, ValidationError
        schema=create_model('LiteralFixture',text=(str,...))
        self.assertEqual(decode_structured(schema,'{"text":"visible\nline\tvalue"}').text,'visible\nline\tvalue')
        with self.assertRaises(ValidationError):
            decode_structured(schema,'{"text":"visible\x00line"}')

    def test_direct_ai_image_proof_requires_original_pixels_and_honest_api_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'book').mkdir();(root/'book/book.pdf').write_bytes(b'original PDF')
            (root/'images').mkdir();(root/'images/page.jpg').write_bytes(b'original page image')
            image_hash=hashlib.sha256(b'original page image').hexdigest()
            write_json(root/'data/prepared/manifest.json',{'documents':[{'document_id':'doc','filename':'book.pdf',
                'sha256':hashlib.sha256(b'original PDF').hexdigest()}]})
            write_jsonl(root/'data/prepared/pages.jsonl',[{'page_id':'doc.p0001','document_id':'doc','filename':'book.pdf',
                'pdf_page':1,'image_path':'images/page.jpg'}])
            record={'version':'independent-source-image-check-v1','page_id':'doc.p0001','filename':'book.pdf','pdf_page':1,
                'source_image_sha256':image_hash,'corpus_modified':False,'human_reviewed':False,
                'independent_visual_validation':{'status':'confirmed','reviewer':'AI visual check','reviewed_at':'fixture',
                    'source_image_sha256':image_hash,'evidence_image_sha256':image_hash,'evidence_image_path':'images/page.jpg',
                    'literal_visible_text':['literal printed text']}}
            check_pdf_request_provenance(root,SimpleNamespace(),[record],[],[],{})
            changed=deepcopy(record);changed['verdict']={'invented':'API result'}
            with self.assertRaisesRegex(ValueError,'falsely claims a vision API result'):
                check_pdf_request_provenance(root,SimpleNamespace(),[changed],[],[],{})
            (root/'images/page.jpg').write_bytes(b'changed image')
            with self.assertRaisesRegex(ValueError,'differs from original page'):
                check_pdf_request_provenance(root,SimpleNamespace(),[record],[],[],{})

    def test_two_and_three_round_cached_grading_median_provenance(self):
        for scores,missing_visible_proof in (([4,4],False),([4,2,3],False),([4,4,4],True)):
            cache={}; position=[0]
            class FakeJudge:
                def __init__(self,score):self.score=score;self.events=[]
                def structured(self,prompt,schema,**kwargs):
                    given=original_json(prompt,'{"question":')
                    candidate_id=given['candidate_answer_span_catalog'][0]['span_id']
                    retrieved_id=next(s['span_id'] for s in given['literal_span_catalog']
                        if s['source_id']=='u.c000' and s['origin']=='retrieved')
                    result=RoundGrade(correctness_completeness_0_4=self.score,citation_support_fraction=1.,unsupported_claims=0,
                        history_accuracy=None,insufficient_response_correct=None,reason='known evidence',
                        fulfillment='complete' if self.score==4 else 'partial',fulfills_request=self.score==4,
                        appropriate_abstention=None,reference_conflict=False,
                        obligation_checks=[{'requirement':'Address requested concept',
                            'status':'fulfilled' if self.score==4 else 'partial',
                            'candidate_span_ids':[candidate_id],'supporting_span_ids':[retrieved_id],
                            'reason':'Actual candidate text addresses requested concept'}],
                        claim_checks=[{'candidate_span_ids':[candidate_id],'status':'supported','material':True,
                            'source_scope':'matched','citation_status':'supported','cited_source_ids':['u.c000'],
                            'visible_support_status':'supported',
                            'visible_support_span_ids':[] if missing_visible_proof else [retrieved_id],
                            'citation_span_ids':[] if missing_visible_proof else [retrieved_id],
                            'supporting_span_ids':[retrieved_id],'reason':'Literal retrieved source supports this claim'}],
                        supporting_evidence=[{'source_id':'u','quote':'known','origin':'corpus'}],needs_review=False)
                    value=result.model_dump()
                    value.pop('supporting_evidence')
                    obligations=value.pop('obligation_checks')
                    claims=value.pop('claim_checks')
                    for spec in given['obligation_slots']:
                        check=deepcopy(obligations[0]);check.pop('requirement')
                        value[spec['slot_id']]=check
                    for spec in given['claim_slots']:
                        check=deepcopy(claims[0]);check.pop('candidate_span_ids')
                        value[spec['slot_id']]=check
                    value['supporting_span_ids']=[next(s['span_id'] for s in given['literal_span_catalog']
                        if s['source_id']=='u' and s['origin']=='corpus')]
                    result=schema.model_validate(value)
                    key='round'+str(len(cache))
                    cache[key]={'_request':{'payload':{'response_format':{'json_schema':{'name':schema.__name__}},
                        'messages':[{}, {'content':prompt}]}},'choices':[{'message':{'content':result.model_dump_json()}}]}
                    self.events.append({'cache_key':key,'provider':'fixture','model':'fixture'})
                    return result
                def summary(self,start=0):return {'events':self.events[start:],'paid_cost_usd':0,'logical_cost_usd':0}
            def client(*args):
                value=FakeJudge(scores[position[0]]);position[0]+=1;return value
            case={'question':'what is known','reference_answer':'known','expected_behavior':'answer known','grounding':'corpus',
                  'facets':[{'description':'known','evidence':[{'unit_id':'u','quotes':['known']}]}],'history_evidence':[]}
            raw={'answer':{'answer':'known [u.c000]','citations':['u.c000'],'history_citations':[]},
                 'context':'[u.c000] book\nknown source','history_visible':[],'memory':[],'question':case['question'],'current_user_turn_id':'t1:user'}
            units={'u':{'unit_id':'u','text':'known source','filename':'book.pdf','pdf_page':1,'printed_page':'1','kind':'text'}}
            with patch('raglab.study_v2.base.client_for',side_effect=client):
                payload=grade_trial(Path('.'),None,case,raw,units)
            row={**raw,'method':'M3','question_id':'q','evaluator_version':payload['evaluator_version'],
                 'ai_grade':payload['grade'],'grade_rounds':payload['rounds'],'judge_usage':payload['judge_usage'],
                 'grade_needs_review':payload['needs_review'],'grade_review_reason':payload['reason']}
            record=('M3','q',payload['evaluator_version'],digest({k:raw[k] for k in ('answer','context','history_visible','memory','question')}),digest(case),payload)
            check_grade(row,raw,case,record,units,cache)
            self.assertEqual(payload['grade']['correctness_completeness_0_4'],sorted(scores)[len(scores)//2])
            if missing_visible_proof:
                self.assertTrue(payload['adjudicated'])
                self.assertTrue(payload['needs_review'])
                changed=deepcopy(payload);changed['rounds'][0]['consistency_issues']=[]
                badrow=deepcopy(row);badrow['grade_rounds']=changed['rounds']
                with self.assertRaisesRegex(ValueError,'rubric flags differ'):
                    check_grade(badrow,raw,case,record[:-1]+(changed,),units,cache)
            self.assertTrue(all(r['grade']['supporting_evidence'][0]['quote']=='known source'
                and r['raw_supporting_evidence']==r['grade']['supporting_evidence']
                and r['supporting_evidence_normalizations']==[] for r in payload['rounds']))
            for field,newvalue,error in (
                ('raw_wire_grade',{},'raw wire grade'),
                ('literal_span_catalog_hash','tampered','span catalog hash'),
                ('candidate_span_catalog_hash','tampered','Candidate answer span catalog hash'),
                ('obligation_slots_hash','tampered','obligation slot hash'),
                ('claim_slots_hash','tampered','candidate claim slot hash'),
                ('raw_supporting_evidence',[],'selected literal catalog entries'),
                ('supporting_evidence_normalizations',[{'rule':'invented'}],'normalization log')):
                changed=deepcopy(payload);changed['rounds'][0][field]=newvalue
                badrow=deepcopy(row);badrow['grade_rounds']=changed['rounds']
                with self.assertRaisesRegex(ValueError,error):
                    check_grade(badrow,raw,case,record[:-1]+(changed,),units,cache)
            changed=deepcopy(payload); changed['grade']['correctness_completeness_0_4']=0
            badrow=deepcopy(row);badrow['ai_grade']=changed['grade']
            with self.assertRaisesRegex(ValueError,'median round'):
                check_grade(badrow,raw,case,record[:-1]+(changed,),units,cache)


if __name__=='__main__':
    unittest.main()
