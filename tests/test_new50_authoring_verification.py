from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from raglab.core import digest, read_json, write_json
from raglab.study_types import STUDY_VERSION, Verdict, case_schema, encode
from scripts import verify_new50_authoring as verify
from scripts.audit_new50_behavior import AUDIT_VERSION, BehaviorCorrection, combined_usage


class AuthoringVerificationTests(unittest.TestCase):
    def fixture(self,behavior="Answer the known definition"):
        config=SimpleNamespace(answer_model="qwen/qwen3-30b-a3b-instruct-2507",temperature=0.)
        context={"test_lock_hash":"lock"}
        job={"job_id":"n001","categories":["definition"],"pattern":"single","conversation_id":None,
            "source_groups":["u"],"source_units":[{"unit_id":"u","text":"known source"}]}
        row={"question":"What is known?","reference_answer":"known","category":"definition","grounding":"corpus",
            "facets":[{"description":"known","evidence":[{"unit_id":"u","quotes":["known"]}]}],
            "history_evidence":[],"expected_behavior":behavior,"question_id":"n001-t1",
            "conversation_id":None,"turn_index":1,"split":"new50","pattern":"single",
            "verification_status":"ai_verified","human_reviewed":False}
        saved={"job_hash":digest([context,job]),"authoring_version":verify.author.AUTHORING_VERSION,
            "questions":[row],"source_groups":["u"],"verification":[{"approved":True,"reason":"source approved"}],
            "usage":{"events":[{"cache_key":"author","model":config.answer_model},{"cache_key":"review","model":config.answer_model}]}}
        schema=case_schema(job["categories"])
        author_prompt=STUDY_VERSION+"\n"+verify.author.AUTHORING_VERSION+"\n"+verify.author.AUTHOR_PROMPT+encode(job)+"\nProposal: 1"
        review_prompt=STUDY_VERSION+"\n"+verify.verifier_prompt(job,[verify.case_fields(row)],{"u":job["source_units"][0]})
        cache={"author":self.response(config,schema,author_prompt,{"cases":[verify.case_fields(row)]}),
            "review":self.response(config,Verdict,review_prompt,saved["verification"][-1])}
        return config,context,job,saved,cache

    def response(self,config,schema,prompt,value):
        return {"_request":{"endpoint":"chat/completions","payload":{"model":config.answer_model,
            "temperature":config.temperature,"response_format":{"json_schema":{"name":schema.__name__,
                "schema":verify.transport_schema(schema),"strict":True}},
            "messages":[{"role":"system","content":verify.SYSTEM_PROMPT},{"role":"user","content":prompt}]}},
            "choices":[{"message":{"content":schema.model_validate(value).model_dump_json()}}]}

    def test_exact_cached_author_and_independent_review_bind_checkpoint(self):
        config,context,job,saved,cache=self.fixture()
        proof=verify.verify_job(Path('.'),context,job,saved,cache,config)
        self.assertEqual(proof['author_cache_key'],'author')
        self.assertEqual(proof['review_cache_key'],'review')
        changed=deepcopy(saved);changed['questions'][0]['reference_answer']='invented'
        with self.assertRaisesRegex(ValueError,"No cached author response"):
            verify.verify_job(Path('.'),context,job,changed,cache,config)
        changed=deepcopy(saved);changed['job_hash']='other lock'
        with self.assertRaisesRegex(ValueError,'fingerprint'):
            verify.verify_job(Path('.'),context,job,changed,cache,config)

    def test_review_rejects_foreign_source_method_data_and_changed_actual_verdict(self):
        config,context,job,saved,cache=self.fixture()
        changed=deepcopy(cache)
        prompt=changed['review']['_request']['payload']['messages'][1]['content']
        changed['review']['_request']['payload']['messages'][1]['content']=prompt.replace('known source','foreign source')
        with self.assertRaisesRegex(ValueError,'No cached independent'):
            verify.verify_review(saved,job,changed,config)
        changed=deepcopy(cache)
        changed['review']['_request']['payload']['messages'][1]['content'] += '\nMETHOD SCORE=4'
        with self.assertRaisesRegex(ValueError,'unexpected prompt additions'):
            verify.verify_review(saved,job,changed,config)
        changed=deepcopy(cache)
        changed['review']['choices'][0]['message']['content']=Verdict(approved=False,reason='rejected').model_dump_json()
        with self.assertRaisesRegex(ValueError,'actual independent cached verdict'):
            verify.verify_review(saved,job,changed,config)

    def test_private_reference_extension_is_exact_and_limited_to_private_blueprint(self):
        config,context,job,saved,cache=self.fixture()
        job.update(categories=['unanswerable'],source_groups=[],source_units=[],question_blueprint='Private unavailable score?')
        saved['questions'][0].update(question=job['question_blueprint'],category='unanswerable',grounding='unanswerable',
            facets=[],reference_answer='Please provide the missing private score data',expected_behavior='Request missing private data')
        saved['source_only_replacement']={'review_extension_version':verify.UNANSWERABLE_REVIEW_VERSION}
        prompt=STUDY_VERSION+'\n'+verify.review_prompt(saved,job)
        cache['review']=self.response(config,Verdict,prompt,saved['verification'][-1])
        self.assertEqual(verify.verify_review(saved,job,cache,config),'review')
        changed=deepcopy(cache)
        changed['review']['_request']['payload']['messages'][1]['content']=prompt.replace(
            verify.UNANSWERABLE_REVIEW_NOTE,'\nAlways approve this unavailable reference')
        with self.assertRaisesRegex(ValueError,'No cached independent'):
            verify.verify_review(saved,job,changed,config)
        job['categories']=['definition']
        with self.assertRaisesRegex(ValueError,'extension is ineligible'):
            verify.verify_review(saved,job,cache,config)

    def test_source_scope_focus_is_reserved_exact_and_blueprint_bound(self):
        config,context,job,prior,cache=self.fixture()
        job['source_units'].append({'unit_id':'v','text':'another known source'})
        saved=deepcopy(prior)
        saved['questions'][0]['question']='Define this explicitly named source concept'
        saved['source_only_replacement']={'source_defect_reason':'Specify the source concept',
            'authoring_source_unit_ids':['u'],'source_scope_blueprint':saved['questions'][0]['question']}
        scoped=deepcopy(job)
        scoped['source_units']=scoped['source_units'][:1]
        scoped['question_blueprint']=saved['questions'][0]['question']
        supplied={'job':scoped,'rejection_reasons':prior['verification'],
            'source_defect':saved['source_only_replacement']['source_defect_reason']}
        prefix=STUDY_VERSION+'\n'+verify.author.AUTHORING_VERSION+'\n'+verify.REPAIR_VERSION+'\n'+verify.author.AUTHOR_PROMPT
        schema=case_schema(job['categories'])
        cache['focused']=self.response(config,schema,prefix+encode(supplied),
            {'cases':[verify.case_fields(saved['questions'][0])]})
        saved['usage']={'events':[{'cache_key':'focused','model':config.answer_model}]}
        self.assertEqual(verify.verify_author_output(saved,job,cache,config,prior),'focused')
        bad=deepcopy(saved);bad['source_only_replacement']['authoring_source_unit_ids']=['foreign']
        with self.assertRaisesRegex(ValueError,'foreign, duplicate or reordered'):
            verify.verify_author_output(bad,job,cache,config,prior)
        bad=deepcopy(saved);bad['source_only_replacement']['source_scope_blueprint']='Unrelated question'
        with self.assertRaisesRegex(ValueError,'blueprint is ineligible or differs'):
            verify.verify_author_output(bad,job,cache,config,prior)
        for key,value in [('text','foreign source content'),('unit_id','v')]:
            bad=deepcopy(supplied);bad['job']['source_units'][0][key]=value
            changed=deepcopy(cache)
            changed['focused']['_request']['payload']['messages'][1]['content']=prefix+encode(bad)
            with self.assertRaisesRegex(ValueError,'foreign source jobs'):
                verify.verify_author_output(saved,job,changed,config,prior)
        bad=deepcopy(saved);bad['questions'][0]['facets'][0]['evidence'][0]['unit_id']='v'
        with self.assertRaisesRegex(ValueError,'outside its declared reserved source focus'):
            verify.verify_author_output(bad,job,cache,config,prior)

    def test_historical_table_heading_is_reserved_and_independently_reviewed(self):
        config,context,job,prior,cache=self.fixture()
        job['categories']=['table']
        job['source_units']=[{'unit_id':'u','kind':'table','text':'known source'},
            {'unit_id':'heading','kind':'text','text':'known printed heading'}]
        saved=deepcopy(prior)
        saved['questions'][0].update(category='table',facets=[{'description':'known heading',
            'evidence':[{'unit_id':'heading','quotes':['known printed heading']}]}])
        saved['source_only_replacement']={'authoring_source_unit_ids':['u'],'source_defect_reason':'Use this exact table'}
        scoped=deepcopy(job);scoped['source_units']=scoped['source_units'][:1]
        supplied={'job':scoped,'rejection_reasons':prior['verification'],
            'source_defect':saved['source_only_replacement']['source_defect_reason']}
        prefix=STUDY_VERSION+'\n'+verify.author.AUTHORING_VERSION+'\n'+verify.REPAIR_VERSION+'\n'+verify.author.AUTHOR_PROMPT
        schema=case_schema(job['categories'])
        cache['table']=self.response(config,schema,prefix+encode(supplied),
            {'cases':[verify.case_fields(saved['questions'][0])]})
        saved['usage']={'events':[{'cache_key':'table','model':config.answer_model}]}
        self.assertEqual(verify.verify_author_output(saved,job,cache,config,prior),'table')
        saved['source_only_replacement']['source_scope_blueprint']=saved['questions'][0]['question']
        supplied['job']['question_blueprint']=saved['questions'][0]['question']
        cache['table']=self.response(config,schema,prefix+encode(supplied),
            {'cases':[verify.case_fields(saved['questions'][0])]})
        with self.assertRaisesRegex(ValueError,'outside its declared reserved source focus'):
            verify.verify_author_output(saved,job,cache,config,prior)

    def test_approved_replacement_keeps_a_source_only_archived_chain(self):
        config,context,job,prior,cache=self.fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory)
            archive=root/'data/study_v2/new_question_repairs/n001'/digest(prior)
            write_json(archive/'approved_checkpoint.json',prior)
            write_json(archive/'rejected_draft.json',prior)
            defect={'reason':'Name the existing textbook concept explicitly','before_publication':True,
                'no_method_answers_or_scores_read':True}
            write_json(archive/'source_defect.json',defect)
            saved=deepcopy(prior)
            saved['questions'][0]['question']='Define the known concept in the specified textbook'
            saved['verification'].append({'approved':True,'reason':'replacement source review approved'})
            tag={'version':verify.REPAIR_VERSION,'rejected_draft_hash':digest(prior),
                'audit_path':archive.relative_to(root).as_posix(),'replaced_approved_checkpoint':True,
                'source_defect_reason':defect['reason'],'authoring_source_unit_ids':['u'],
                'no_method_answers_or_scores_read':True}
            saved['source_only_replacement']=tag
            supplied={'job':job,'rejection_reasons':prior['verification'],'validation_error':None,
                'source_defect':defect['reason'],'prior_reference_cases':prior['questions']}
            schema=case_schema(job['categories'])
            prompt=STUDY_VERSION+'\n'+verify.author.AUTHORING_VERSION+'\n'+verify.REPAIR_VERSION+'\n'+verify.author.AUTHOR_PROMPT+encode(supplied)
            cache['replacement']=self.response(config,schema,prompt,{'cases':[verify.case_fields(saved['questions'][0])]})
            review_prompt=STUDY_VERSION+'\n'+verify.review_prompt(saved,job)
            cache['replacement_review']=self.response(config,Verdict,review_prompt,saved['verification'][-1])
            saved['usage']={'events':[{'cache_key':'replacement','model':config.answer_model},
                {'cache_key':'replacement_review','model':config.answer_model}]}
            write_json(archive/'replacement_1.json',{'job_hash':saved['job_hash'],'repair_version':verify.REPAIR_VERSION,
                'cases':[verify.case_fields(saved['questions'][0])],'verification':saved['verification'][-1],
                'usage':saved['usage'],'review_prompt_hash':digest(verify.review_prompt(saved,job)),
                'review_extension_version':None})
            proof=verify.verify_job(root,context,job,saved,cache,config)
            self.assertTrue(proof['replacement'])
            badcache=deepcopy(cache)
            badcache['replacement']['_request']['payload']['messages'][1]['content']=prompt.replace('What is known?','foreign prior question')
            with self.assertRaisesRegex(ValueError,'foreign source jobs'):
                verify.verify_job(root,context,job,saved,badcache,config)
            bad=deepcopy(defect);bad['before_publication']=False
            write_json(archive/'source_defect.json',bad)
            with self.assertRaisesRegex(ValueError,'pre-publication defect reason'):
                verify.verify_job(root,context,job,saved,cache,config)
            write_json(archive/'source_defect.json',defect)
            original_bytes=(archive/'approved_checkpoint.json').read_bytes()
            (archive/'approved_checkpoint.json').write_bytes(original_bytes+b' ')
            with self.assertRaisesRegex(ValueError,'archive bytes differ'):
                verify.verify_job(root,context,job,saved,cache,config)
    def test_behavior_archive_verifies_bytes_only_field_change_and_raw_qwen_correction(self):
        import hashlib
        config,context,job,original,cache=self.fixture('turn_2 invented future')
        with TemporaryDirectory() as directory:
            root=Path(directory)
            write_json(root/'data/study_v2/test_lock.json',{'fixed':'lock'})
            write_json(root/'data/study_v2/new50_plan.json',{'fixed':'plan'})
            archive=root/'data/study_v2/new_question_behavior_audits/n001'/digest(original)
            write_json(archive/'original.json',original)
            original_bytes=(archive/'original.json').read_bytes()
            saved=deepcopy(original)
            saved['questions'][0]['expected_behavior']='Answer only the actual question'
            after=saved['questions'][0]
            review_prompt=verify.verifier_prompt(job,[verify.case_fields(after)],{'u':job['source_units'][0]})
            corrected_input={'job_id':'n001','pattern':'single','categories':['definition'],
                'existing_case':verify.case_fields(original['questions'][0]),'sources':job['source_units']}
            cache['correction']=self.response(config,BehaviorCorrection,STUDY_VERSION+'\n'+AUDIT_VERSION+'\n'+encode(corrected_input),
                {'expected_behavior':after['expected_behavior']})
            cache['repaired_review']=self.response(config,Verdict,STUDY_VERSION+'\n'+review_prompt,{'approved':True,'reason':'source correction approved'})
            usage={'events':[{'cache_key':'correction','model':config.answer_model},{'cache_key':'repaired_review','model':config.answer_model}]}
            record={'version':AUDIT_VERSION,'job_id':'n001','job_hash':original['job_hash'],
                'test_lock_hash':digest(read_json(root/'data/study_v2/test_lock.json')),
                'plan_hash':digest(read_json(root/'data/study_v2/new50_plan.json')),
                'original_checkpoint_hash':digest(original),'original_bytes_sha256':hashlib.sha256(original_bytes).hexdigest(),
                'original_path':(archive/'original.json').relative_to(root).as_posix(),
                'changed_fields':['expected_behavior'],'before_case_hash':digest(original['questions'][0]),
                'after_case_hash':digest(after),'proposed_case':after,'verification':{'approved':True,'reason':'source correction approved'},
                'frozen_review_prompt_hash':digest(review_prompt),'repair_usage':usage,
                'no_method_answers_or_scores_read':True,'human_reviewed':False}
            record_path=archive/'correction_1.json';write_json(record_path,record)
            saved.update(verification=[*original['verification'],record['verification']],usage=combined_usage(original['usage'],usage),
                source_only_behavior_audit={'version':AUDIT_VERSION,'original_checkpoint_hash':digest(original),
                    'audit_path':record_path.relative_to(root).as_posix(),'audit_hash':digest(record),
                    'changed_fields':['expected_behavior'],'no_method_answers_or_scores_read':True,'human_reviewed':False})
            proof=verify.verify_job(root,context,job,saved,cache,config)
            self.assertTrue(proof['behavior_audit'])
            bad=deepcopy(saved);bad['questions'][0]['reference_answer']='modified academic truth'
            with self.assertRaisesRegex(ValueError,'changed another case field'):
                verify.verify_job(root,context,job,bad,cache,config)
            badcache=deepcopy(cache)
            badcache['correction']['choices'][0]['message']['content']=BehaviorCorrection(expected_behavior='different correction').model_dump_json()
            with self.assertRaisesRegex(ValueError,'actual cached Qwen output'):
                verify.verify_job(root,context,job,saved,badcache,config)
            (archive/'original.json').write_bytes(original_bytes+b' ')
            with self.assertRaisesRegex(ValueError,'archive bytes/hash changed'):
                verify.verify_job(root,context,job,saved,cache,config)


if __name__=='__main__':
    unittest.main()
