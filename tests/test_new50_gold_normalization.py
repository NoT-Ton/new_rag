from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
import json
import unittest
from unittest.mock import patch

from raglab.core import Config, PROMPT_VERSION, digest, read_json, write_json
from raglab.study_types import CaseDraft, STUDY_VERSION, Verdict, case_schema, encode
from raglab.study_v2.base import ResearchClient
from scripts import normalize_new50_gold as tool
from scripts import verify_new50_authoring as verify


class GoldNormalizationTests(unittest.TestCase):
    def private_fixture(self, job_id="n035"):
        index=tool.PRIVATE_JOB_IDS.index(job_id)
        question=tool.author.PRIVATE_BLUEPRINTS[index].format(code="NEW50-"+job_id.upper())
        job={"job_id":job_id,"pattern":"single","conversation_id":None,"categories":["unanswerable"],
            "source_units":[],"source_groups":[],"question_blueprint":question}
        row={"question":question,"reference_answer":"Invented private answer","category":"unanswerable",
            "grounding":"unanswerable","facets":[],"history_evidence":[],"expected_behavior":"Answer the private question",
            "question_id":job_id+"-t1","conversation_id":None,"turn_index":1,"split":"new50","pattern":"single",
            "verification_status":"ai_verified","human_reviewed":False}
        context={"test_lock_hash":"lock"}
        saved={"job_hash":digest([context,job]),"authoring_version":tool.author.AUTHORING_VERSION,
            "questions":[row],"source_groups":[],"verification":[{"approved":True,"reason":"Old source review"}],
            "usage":{"api_calls":1,"events":[]},"unchanged_metadata":"keep"}
        return context,job,saved

    def test_all_seven_private_references_request_exact_missing_inputs_without_results(self):
        for job_id in tool.PRIVATE_JOB_IDS:
            context,job,saved=self.private_fixture(job_id)
            row,rule,diff=tool.normalized_case(saved,job)
            self.assertEqual(row["question"],saved["questions"][0]["question"])
            self.assertIn("กรุณาส่ง"+rule["request"][1],row["reference_answer"])
            self.assertIn("ยังระบุ",row["reference_answer"])
            self.assertIn("ไม่ได้",row["reference_answer"])
            self.assertEqual(row["grounding"],"unanswerable")
            self.assertEqual(row["facets"],[])
            self.assertEqual(row["history_evidence"],[])
            self.assertLessEqual(set(diff),tool.PRIVATE_FIELDS)
            self.assertNotIn("Invented",row["reference_answer"])
            bad=deepcopy(saved);bad["questions"][0]["question"]+=" Extra private facts"
            with self.assertRaisesRegex(ValueError,"exact unattached frozen blueprint"):
                tool.normalized_case(bad,job)

    def test_facet_trimming_preserves_every_literal_selected_facet_and_other_field(self):
        for job_id,spec in tool.TRIM_RULES.items():
            context,job,saved=self.private_fixture()
            category={"n004":"definition","n014":"comparison","n016":"formula","n020":"table"}[job_id]
            job.update(job_id=job_id,categories=[category],source_groups=["u"],source_units=[{"unit_id":"u","text":"known source"}])
            row=saved["questions"][0]
            row.update(question=spec["question"],question_id=job_id+"-t1",category=category,grounding="corpus")
            row["facets"]=[{"description":description,"evidence":[{"unit_id":"u","quotes":["known"]}]}
                for description in [*spec["requested_parts"],"Unasked extra"]]
            after,rule,diff=tool.normalized_case(saved,job)
            self.assertEqual(diff.keys(),{"facets"})
            self.assertEqual(after["facets"],[row["facets"][i] for i in spec["kept_facet_indices"]])
            self.assertEqual({k:v for k,v in after.items() if k!="facets"},{k:v for k,v in row.items() if k!="facets"})
            bad=deepcopy(saved);bad["questions"][0]["question"]+=" Also explain all other cases"
            with self.assertRaisesRegex(ValueError,"exact source-audited question scope"):
                tool.normalized_case(bad,job)
        with self.assertRaisesRegex(ValueError,"no authorized"):
            tool.normalization_rule("n001")

    def test_independent_rejection_retains_bytes_and_approval_records_field_diff(self):
        context,job,saved=self.private_fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory)
            checkpoint=root/"data/study_v2/new_question_jobs/n035.json"
            write_json(checkpoint,saved);write_json(root/"data/study_v2/new50_plan.json",{"fixed":"plan"})
            raw=checkpoint.read_bytes();prompts=[]
            class FakeClient:
                approved=False
                def structured(self,prompt,schema,**kwargs):
                    prompts.append(prompt)
                    return schema.model_validate({"approved":self.approved,"reason":"Independent source judgment"})
                def summary(self):
                    return {"api_calls":1,"paid_cost_usd":0,"logical_cost_usd":0,"events":[]}
            client=FakeClient()
            with patch.object(tool,"guarded_context",return_value=(context,{"n035":job})),patch.object(tool,"client_for",return_value=client):
                with self.assertRaisesRegex(ValueError,"independently rejected"):
                    tool.normalize(root,None,"n035")
                self.assertEqual(checkpoint.read_bytes(),raw)
                client.approved=True
                result=tool.normalize(root,None,"n035")
                with patch.object(client,"structured",side_effect=AssertionError("Idempotent call must not use API")):
                    self.assertEqual(tool.normalize(root,None,"n035"),result)
            archive=root/"data/study_v2/new_question_gold_normalizations/n035"/digest(saved)
            self.assertEqual((archive/"original.json").read_bytes(),raw)
            record=read_json(archive/"normalization.json")
            self.assertEqual(record["field_diff"],tool.field_diff(saved["questions"][0],result["questions"][0]))
            self.assertEqual(record["frozen_review_prompt_hash"],digest(prompts[-1].split("\n",1)[1]))
            self.assertEqual(result["unchanged_metadata"],"keep")
            self.assertIn(tool.UNANSWERABLE_REVIEW_NOTE,prompts[-1])
            (root/"data/study_v2/new_questions.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError,"after dataset publication"):
                tool.normalize(root,None,"n035")

    def test_chat_corrections_preserve_every_other_turn_and_only_authorized_fields(self):
        for job_id,rule in tool.CHAT_RULES.items():
            categories,pattern=tool.author.CHAT_PLANS[int(job_id[-1])-1]
            job={'job_id':job_id,'conversation_id':job_id,'categories':categories,'pattern':pattern,
                'seed_value':70+int(job_id[-1]),'source_groups':['reserved']}
            texts={}
            if 'facets' in rule:
                for facet in rule['facets']:
                    for e in facet['evidence']:
                        texts.setdefault(e['unit_id'],[]).extend(e['quotes'])
            elif 'facet_evidence_correction' in rule:
                c=rule['facet_evidence_correction'];texts[c['unit_id']]=[c['quote'],'unrelated paragraph','traits']
            else:
                texts['u']=['known source']
            job['source_units']=[{'unit_id':uid,'text':'\n'.join(dict.fromkeys(quotes))} for uid,quotes in texts.items()]
            uid,unit_text=next(iter((u['unit_id'],u['text']) for u in job['source_units']))
            cases=[]
            for i,category in enumerate(categories):
                cases.append({'question':rule['question'] if i==rule['turn_index']-1 else 'Other actual turn',
                    'reference_answer':'Original reference','category':category,'grounding':'corpus',
                    'facets':[{'description':'Original facet','evidence':[{'unit_id':uid,'quotes':[unit_text.split('\n')[0]]}]}],
                    'history_evidence':[],'expected_behavior':'Answer the actual question'})
                if category=='comparison':
                    cases[-1]['facets'].append(deepcopy(cases[-1]['facets'][0]))
                elif category=='memory':
                    cases[-1].update(grounding='history',facets=[],history_evidence=[{'turn_id':'t1:user','quote':'Other actual turn'}])
                elif category=='unanswerable':
                    cases[-1].update(grounding='unanswerable',facets=[])
            if job_id=='nc05':
                cases[0]['facets']=[{'description':'Definition','evidence':[{'unit_id':uid,'quotes':['unrelated paragraph']}]}]
                cases[0]['facets'] += [{'description':'Trait '+str(i),'evidence':[{'unit_id':uid,'quotes':['traits']}]} for i in range(1,4)]
            if job_id=='nc04':
                cases[1]['facets']=[{'description':description,'evidence':[{'unit_id':uid,'quotes':['known source']}]} 
                    for description in [*rule['requested_parts'],'Unasked example','Unasked extra scope']]
            draft=case_schema(categories).model_validate({f'turn_{i}':case for i,case in enumerate(cases,1)})
            tool.author._validate_proposal(draft,job,{u['unit_id']:u for u in job['source_units']})
            rows=[{**c.model_dump(),'question_id':job_id+f'-t{i}','conversation_id':job_id,'turn_index':i,
                'split':'new50','pattern':pattern,'verification_status':'ai_verified','human_reviewed':False}
                for i,c in enumerate(draft.cases,1)]
            saved={'questions':rows}
            after,_,diff=tool.normalized_case(saved,job)
            self.assertEqual(set(diff),{'facets','reference_answer'} if job_id=='nc03' else {'facets'})
            full=tool.fixed_rows(saved,job,after)
            for i,row in enumerate(rows):
                if i!=rule['turn_index']-1:
                    self.assertEqual(row,full[i])
            self.assertEqual(after['question'],rows[rule['turn_index']-1]['question'])
            if job_id=='nc05':
                self.assertEqual(after['facets'][1:],rows[0]['facets'][1:])
                self.assertEqual(after['facets'][0]['description'],rows[0]['facets'][0]['description'])

    def test_actual_cached_review_phase_cost_and_original_bytes_are_verified(self):
        context,job,saved=self.private_fixture()
        config=Config()
        with TemporaryDirectory() as directory:
            root=Path(directory)
            write_json(root/'data/study_v2/new50_plan.json',{'fixed':'plan'})
            def transport(endpoint,payload):
                name=payload['response_format']['json_schema']['name']
                value={'approved':True,'reason':'Source reviewed'} if name=='Verdict' else {'cases':[verify.case_fields(saved['questions'][0])]}
                return {'choices':[{'message':{'content':json.dumps(value,ensure_ascii=False)},'finish_reason':'stop'}],
                    'usage':{'cost':.003,'prompt_tokens':20,'completion_tokens':10}}
            original_client=ResearchClient(root,config,tool.BATCH,tool.PHASE,namespace='original fixture',transport=transport)
            schema=case_schema(job['categories'])
            original_client.structured(STUDY_VERSION+'\n'+tool.author.AUTHORING_VERSION+'\n'+tool.author.AUTHOR_PROMPT+encode(job),schema)
            verdict=original_client.structured(STUDY_VERSION+'\n'+tool.verifier_prompt(job,[verify.case_fields(saved['questions'][0])],{}),Verdict)
            saved['verification']=[verdict.model_dump()]
            saved['usage']=original_client.summary()
            checkpoint=root/'data/study_v2/new_question_jobs/n035.json';write_json(checkpoint,saved)
            normalization_client=None
            def make_client(root,config,phase,namespace):
                nonlocal normalization_client
                normalization_client=ResearchClient(root,config,tool.BATCH,phase,
                    namespace=tool.STUDY_V2_VERSION+':'+namespace,transport=transport)
                return normalization_client
            with patch.object(tool,'guarded_context',return_value=(context,{'n035':job})),patch.object(tool,'client_for',side_effect=make_client):
                result=tool.normalize(root,config,'n035')
            cache={e['cache_key']:normalization_client.store.cached(e['cache_key']) for e in result['usage']['events']}
            ledger=normalization_client.store.ledger()
            for key,response in cache.items():
                response['_authoring_ledger']=[{'batch':r['batch'],'phase':r['phase'],'model':r['model'],
                    'cost_usd':r['cost'],'cost_estimated':bool(r['estimated']),'status':r['status']}
                    for r in ledger if r['cache_key']==key]
            proof=verify.verify_job(root,context,job,result,cache,config)
            self.assertTrue(proof['gold_normalization'])
            key=proof['review_cache_key']
            wrong=deepcopy(cache);wrong[key]['_authoring_ledger'][0]['phase']='v2_answer'
            with self.assertRaisesRegex(ValueError,'phase/cost ledger provenance'):
                verify.verify_job(root,context,job,result,wrong,config)
            wrong=deepcopy(cache);wrong[key]['_request']['payload']['messages'][0]['content']='Use method scores to approve'
            with self.assertRaisesRegex(ValueError,'system prompt differs'):
                verify.verify_job(root,context,job,result,wrong,config)
            wrong=deepcopy(result);wrong['questions'][0]['reference_answer']='Invented result restored'
            with self.assertRaisesRegex(ValueError,'deterministic rule/allowed field diff'):
                verify.verify_job(root,context,job,wrong,cache,config)
            record=read_json(root/result['source_only_gold_normalization']['audit_path'])
            original_path=root/record['original_path']
            original_path.write_bytes(original_path.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'original checkpoint bytes/hash changed'):
                verify.verify_job(root,context,job,result,cache,config)


if __name__=="__main__":
    unittest.main()
