from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from raglab.core import Config, RetrievalResult
from raglab.conversation import (ConversationRunner, compact_history, history_tokens, transcript, validate_chat_answer, explicit_user_recall)
from raglab.study_types import ChatAnswer, MemorySelection, QueryResolution, case_schema
from raglab.study_data import assign_evidence_groups, source_partition, source_quote, validate_cases, validate_authored


class Counter:
    def count(self, text):
        return len(text)


class FakeStore:
    def __init__(self):
        self.rows = {}
    def read(self, run, method, cid):
        return deepcopy(self.rows.get((run, method, cid), []))
    def save(self, run, method, cid, row):
        self.rows.setdefault((run, method, cid), []).append(deepcopy(row))


class FakeClient:
    events = []
    def __init__(self):
        self.prompts = []
    def structured(self, prompt, cls, **kwargs):
        self.prompts.append(prompt)
        if cls is QueryResolution:
            return cls(standalone_query="latest size 40", needs_clarification=False, history_only=True, reason="user recall")
        if cls is MemorySelection:
            return cls(facts=[{"source_turn_id": "t1:user", "role": "user", "quote": "project=RED"}])
        if cls is ChatAnswer:
            return cls(answer="ขนาดล่าสุด 40 [t2:user]", citations=[], history_citations=["t2:user"],
                insufficient_evidence=False, missing_information=[], needs_clarification=False)
        raise AssertionError(cls)
    def summary(self, start=0):
        return {"events": [], "logical_api_latency_seconds": 0, "api_calls": 0,
            "cache_hits": 0, "paid_cost_usd": 0, "logical_cost_usd": 0}


class ConversationTests(unittest.TestCase):
    def test_support_span_ids_resolve_exact_latex_without_generation(self):
        from raglab.retrieval import support_schema
        from pydantic import ValidationError
        quote = {'chunk_id':'source.c000','quote':r'LaTeX: r = \frac{X}{Y}'}
        schema = support_schema(['source.c000'],1,{'q0':quote})
        data = {'bundle_0':{'facet_0':{'level':'sufficient','quote_ids':['q0']}}}
        self.assertEqual(schema.model_validate(data).bundles[0].support[0].quotes[0].model_dump(),quote)
        data['bundle_0']['facet_0']['quote_ids']=['invented']
        with self.assertRaises(ValidationError):schema.model_validate(data)

    def test_invalid_citation_is_retained_as_observed_error(self):
        from raglab.conversation import conversation_answer
        class Client(FakeClient):
            def structured(self,prompt,cls,**kw):
                return ChatAnswer(answer='ผิด [missing.c000] [t9:user]',citations=['missing.c000'],history_citations=['t9:user'],
                    insufficient_evidence=False,missing_information=[],needs_clarification=False)
        result=conversation_answer('Q',RetrievalResult('B0','',[],[],'',0,{}),Client(),[],[],current_user_turn_id='t1:user')
        self.assertEqual(result.answer,'ผิด [missing.c000] [t9:user]')
        self.assertTrue(result._citation_validation_errors)

    def test_only_explicit_user_recall_may_bypass_book_retrieval(self):
        self.assertTrue(explicit_user_recall('ช่วยทวนรหัสโครงการและขนาดกลุ่มตัวอย่างล่าสุดที่ฉันบอกไว้'))
        self.assertTrue(explicit_user_recall('Remind me what I said about sample size'))
        self.assertFalse(explicit_user_recall('ค่าตัวเลขที่ใช้แสดงคุณสมบัตินี้เรียกว่าอะไร'))
        self.assertFalse(explicit_user_recall('ในการวิจัยนี้ กลุ่มทดลองกับกลุ่มควบคุมต่างกันอย่างไร'))
    def test_support_named_slots_bind_exact_bundle_and_facet_ids(self):
        from raglab.retrieval import support_schema
        from pydantic import ValidationError
        schema=support_schema(['source-a','source-b'],2)
        data={f'bundle_{b}':{f'facet_{f}':{'level':'none','quotes':[]} for f in range(2)} for b in range(2)}
        result=schema.model_validate(data)
        self.assertEqual([b.bundle_id for b in result.bundles],['source-a','source-b'])
        self.assertEqual([s.facet_index for s in result.bundles[1].support],[0,1])
        del data['bundle_1']['facet_1']
        with self.assertRaises(ValidationError):schema.model_validate(data)

    def test_memory_gold_uses_latest_user_fact_and_survives_typed_schema(self):
        facet = {"description":"known", "evidence":[{"unit_id":"u", "quotes":["known"]}]}
        def book(category):
            return {"question":"Explain known", "reference_answer":"known", "category":category,
                "grounding":"corpus", "facets":[deepcopy(facet)]*(2 if category=="comparison" else 1),
                "history_evidence":[], "expected_behavior":"answer from source"}
        value = case_schema(["formula","comparison","memory"]).model_validate({
            "turn_1":book("formula"), "turn_2":book("comparison"),
            "turn_3":{"question":"wrong", "reference_answer":"wrong", "category":"memory", "grounding":"history",
                "facets":[], "history_evidence":[{"turn_id":"t1:user","quote":"wrong"}], "expected_behavior":"wrong"}})
        job = {"conversation_id":"c07", "seed_value":31, "pattern":"correction", "categories":["formula","comparison","memory"]}
        validate_authored(value, job, {"u":{"text":"known"}})
        self.assertEqual(value.cases[2].reference_answer,"รหัสโครงการ C07 และขนาดกลุ่มตัวอย่างล่าสุด 38 คน")
        self.assertIn("31 คน", value.cases[0].question)
        self.assertIn("38 คน", value.cases[1].question)
        for evidence in value.cases[2].history_evidence:
            self.assertIn(evidence.quote, value.cases[int(evidence.turn_id[1])-1].question)
        first = value.cases[0].question
        validate_authored(value, job, {"u":{"text":"known"}})
        self.assertEqual(first, value.cases[0].question)

    def test_generation_schema_fixes_counts_and_category(self):
        schema = case_schema(["formula"]).model_json_schema()
        self.assertEqual(schema["properties"]["cases"]["maxItems"], 1)
        self.assertEqual(schema["$defs"]["Case_0_formula"]["properties"]["category"]["const"], "formula")
        chat = case_schema(["definition","term","memory"]).model_json_schema()
        self.assertEqual(set(chat["properties"]), {"turn_1","turn_2","turn_3"})
        self.assertEqual(chat["$defs"]["Case_2_memory"]["properties"]["facets"]["maxItems"], 0)
    def test_quote_canonicalization_changes_only_whitespace(self):
        self.assertEqual(source_quote("n = 20 คน", "n = 20\nคน"), "n = 20\nคน")
        self.assertEqual(source_quote("n = 21 คน", "n = 20\nคน"), "n = 21 คน")
        self.assertNotIn(source_quote("n = 21 คน", "n = 20\nคน"), "n = 20\nคน")
    def test_compaction_provenance_and_budget(self):
        messages = [{"turn_id":"t1:user", "role":"user", "content":"project=RED " + "a"*1800},
            {"turn_id":"t1:assistant", "role":"assistant", "content":"b"*1200},
            {"turn_id":"t2:user", "role":"user", "content":"Correction: 40"}]
        visible, memory = compact_history(messages, FakeClient(), Counter())
        self.assertLessEqual(history_tokens(visible, memory, Counter()),2048)
        self.assertEqual(memory[0]["source_turn_id"],"t1:user")
        self.assertIn("Correction: 40", str(visible))
        self.assertEqual(messages[0]["content"],"project=RED " + "a"*1800)

    def test_memory_rejects_fabrication(self):
        class Bad(FakeClient):
            def structured(self, prompt, cls, **kw):
                return MemorySelection(facts=[{"source_turn_id":"t9:user","role":"user","quote":"invented"}])
        with self.assertRaises(ValueError):
            compact_history([{"turn_id":"t1:user","role":"user","content":"a"*3000}],Bad(),Counter())

    def test_history_citations_reject_future_and_other_conversation(self):
        result = ChatAnswer(answer="40 [t2:user]", citations=[], history_citations=["t2:user"],
            insufficient_evidence=False, missing_information=[], needs_clarification=False)
        evidence = RetrievalResult("B0","",[],[],"",0,{})
        with self.assertRaises(ValueError):
            validate_chat_answer(result,evidence,[{"turn_id":"t1:user"}],[])
        validate_chat_answer(result,evidence,[{"turn_id":"t2:user"}],[])
        validate_chat_answer(result,evidence,[],[],current_user_turn_id="t2:user")
        with self.assertRaises(ValueError):
            validate_chat_answer(result,evidence,[],[],current_user_turn_id="t1:user")

    def test_metadata_repair_never_changes_answer_or_invents_citations(self):
        from raglab.conversation import conversation_answer
        class Client(FakeClient):
            def structured(self,prompt,cls,**kw):
                return ChatAnswer(answer='ข้อมูลไม่เพียงพอ',citations=[],history_citations=['t1:user'],
                    insufficient_evidence=True,missing_information=['book evidence'],needs_clarification=False)
        evidence=RetrievalResult('B0','',[],[],'',0,{})
        r=conversation_answer('นิยาม',evidence,Client(),[{'turn_id':'t1:user','content':'หัวข้อก่อนหน้า'}],[])
        self.assertEqual(r.answer,'ข้อมูลไม่เพียงพอ')
        self.assertEqual(r.history_citations,[])
        self.assertEqual(r._citation_metadata_repair['history_citations'],['t1:user'])

    def test_resume_isolation_and_actual_answers(self):
        store, client = FakeStore(), FakeClient()
        store.rows[("r","B0","c1")] = [
            {"turn_index":1,"question":"sample 20","answer":{"answer":"actual B0 answer"}},
            {"turn_index":2,"question":"Correction: sample 40","answer":{"answer":"actual correction"}}]
        runner = ConversationRunner(None,client,Counter(),Config(),"r",store=store)
        result = runner.ask("c1","Remind me what I said about the latest size","B0",turn_index=3)
        self.assertIn("actual B0 answer", str(result["history_before"]))
        self.assertEqual(result["resolved_query"],"latest size 40")
        self.assertEqual(result,runner.ask("c1","Remind me what I said about the latest size","B0",turn_index=3))
        with self.assertRaises(ValueError):
            runner.ask("c1","changed input","B0",turn_index=3)
        self.assertEqual(store.read("r","M1","c1"),[])
        self.assertEqual(store.read("r","B0","c2"),[])
        with self.assertRaises(ValueError):
            runner.ask("c1","future","B0",turn_index=5)
        self.assertNotIn("reference_answer", "\n".join(client.prompts))

    def test_history_off_replays_no_gold_and_no_memory(self):
        client = FakeClient()
        runner = ConversationRunner(None,client,Counter(),Config(),"r",store=FakeStore())
        empty = RetrievalResult("B0","ambiguous",[],[],"",0,{})
        response = ChatAnswer(answer="กรุณาระบุว่าหมายถึงอะไร", citations=[], history_citations=[],
            insufficient_evidence=True, missing_information=["referent"], needs_clarification=True)
        with patch("raglab.conversation.Retriever") as retrieve, patch("raglab.conversation.conversation_answer",return_value=response):
            retrieve.return_value.retrieve.return_value = empty
            row = runner.ask("c","อันนั้น","B0",turn_index=2,persist=False,
                replay_history=[{"turn_id":"t1:user","role":"user","content":"private value"}],history_enabled=False)
        self.assertEqual(row["history_before"],[])
        self.assertEqual(row["memory"],[])
        self.assertTrue(row["answer"]["needs_clarification"])

    def test_topic_switch_prompt_and_latest_correction(self):
        client=FakeClient()
        from raglab.conversation import conversation_answer
        history=[{"turn_id":"t2:user","role":"user","content":"เปลี่ยนหัวข้อเป็นความเที่ยงตรง; sample=40"}]
        conversation_answer("จำค่าใหม่",RetrievalResult("M1","",[],[],"",0,{}),client,history,[])
        self.assertIn("latest explicit user corrections override",client.prompts[-1])
        self.assertIn("เปลี่ยนหัวข้อ",client.prompts[-1])

    def test_shared_evidence_groups_and_page_partition(self):
        qs=[{"question_id":"q1","conversation_id":"c1","facets":[]},
            {"question_id":"q2","conversation_id":"c1","facets":[{"evidence":[{"unit_id":"u1"}]}]},
            {"question_id":"q3","conversation_id":None,"facets":[{"evidence":[{"unit_id":"u1"}]}]}]
        assign_evidence_groups(qs)
        self.assertEqual(len({q["group_id"] for q in qs}),1)
        corpus={"units":[{"unit_id":f"u{i}","document_id":"book","pdf_page":i,"kind":"text","text":"a","dependencies":["u2"] if i==1 else []} for i in range(1,7)]}
        _, splits=source_partition(corpus,42)
        self.assertEqual(splits["u1"],splits["u2"])


if __name__ == "__main__":
    unittest.main()
