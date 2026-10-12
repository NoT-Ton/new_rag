from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from raglab.core import digest, read_json, write_json
from scripts import audit_new50_behavior as tool


class BehaviorAuditTests(unittest.TestCase):
    def test_publication_guard_rejects_future_turn_spacing_without_rejecting_chats(self):
        for marker in ("turn_2", "TURN 3", "turn-2", "t3:"):
            with self.assertRaisesRegex(ValueError,"publication blocked"):
                tool.require_single_behavior([{"question_id":"n001-t1","conversation_id":None,
                    "expected_behavior":"actual question; " + marker + " invented future"}])
        tool.require_single_behavior([{"question_id":"nc01-t1","conversation_id":"nc01",
            "expected_behavior":"turn_2 naturally follows this actual conversation"}])

    def test_frozen_builder_cannot_publish_offending_singles_and_writer_is_restored(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            target=root/"data/study_v2/new_questions.jsonl"
            original_writer=tool.author.write_jsonl
            def fake_builder(root,config,workers):
                tool.author.write_jsonl(root/"data/study_v2/unrelated.jsonl",[{"keep":"unchanged"}])
                tool.author.write_jsonl(target,[{"question_id":"n001-t1","conversation_id":None,
                    "expected_behavior":"turn 2 invented"}])
            with patch.object(tool,"guarded_context"),patch.object(tool.author,"build_new_questions",fake_builder):
                with self.assertRaisesRegex(ValueError,"n001-t1"):
                    tool.build(root,None)
            self.assertFalse(target.exists())
            self.assertTrue((root/"data/study_v2/unrelated.jsonl").exists())
            self.assertIs(tool.author.write_jsonl,original_writer)

    def test_approved_behavior_repair_preserves_original_bytes_and_all_other_case_fields(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            context={"test_lock_hash":"locked"}
            job={"job_id":"n001","conversation_id":None,"categories":["definition"],"pattern":"single",
                "source_groups":["u"],"source_units":[{"unit_id":"u","text":"known source"}]}
            row={"question":"What is known?","reference_answer":"known","category":"definition",
                "grounding":"corpus","facets":[{"description":"known","evidence":[{"unit_id":"u","quotes":["known"]}]}],
                "history_evidence":[],"expected_behavior":"turn_1 answer known; turn_2 invented future",
                "question_id":"n001-t1","conversation_id":None,"turn_index":1,"split":"new50",
                "pattern":"single","verification_status":"ai_verified","human_reviewed":False}
            saved={"job_hash":digest([context,job]),"authoring_version":tool.author.AUTHORING_VERSION,
                "questions":[row],"source_groups":["u"],"verification":[{"approved":True,"reason":"original source review"}],
                "usage":{"api_calls":1,"events":[]},"untouched_metadata":"preserved"}
            checkpoint=root/"data/study_v2/new_question_jobs/n001.json"
            write_json(checkpoint,saved)
            write_json(root/"data/study_v2/new50_plan.json",{"fixed":"plan"})
            original_bytes=checkpoint.read_bytes()
            prompts=[]
            class FakeClient:
                events=[]
                def structured(self,prompt,schema,**kwargs):
                    prompts.append(prompt)
                    return schema.model_validate({"expected_behavior":"Answer only the actual known definition"}
                        if schema is tool.BehaviorCorrection else {"approved":True,"reason":"Source-only field correction approved"})
                def summary(self):
                    return {"api_calls":2,"paid_cost_usd":0,"logical_cost_usd":0,"events":[]}
            with patch.object(tool,"guarded_context",return_value=(context,{"n001":job})), \
                    patch.object(tool,"client_for",return_value=FakeClient()):
                result=tool.repair(root,None,"n001")
            self.assertEqual({k:v for k,v in result["questions"][0].items() if k!="expected_behavior"},
                {k:v for k,v in row.items() if k!="expected_behavior"})
            self.assertEqual(result["untouched_metadata"],"preserved")
            self.assertEqual(result["usage"]["api_calls"],3)
            archive=root/"data/study_v2/new_question_behavior_audits/n001"/digest(saved)
            self.assertEqual((archive/"original.json").read_bytes(),original_bytes)
            audit=read_json(root/result["source_only_behavior_audit"]["audit_path"])
            self.assertEqual(audit["changed_fields"],["expected_behavior"])
            self.assertEqual(audit["after_case_hash"],digest(result["questions"][0]))
            self.assertEqual(audit["frozen_review_prompt_hash"],digest(prompts[1].split("\n",1)[1]))
            self.assertEqual(result["verification"][0],saved["verification"][0])
            self.assertFalse(tool.FUTURE_TURN.search(result["questions"][0]["expected_behavior"]))
            (root/"data/study_v2/snapshot.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"after dataset publication"):
                tool.repair(root,None,"n001")


if __name__=="__main__":
    unittest.main()
