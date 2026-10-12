from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from raglab.conversation import ConversationRunner
from raglab.core import Config, RetrievalResult
from raglab.study_types import ChatAnswer, QueryResolution
from raglab.study_v2.runner import Runner
from raglab.study_v2.base import protect_original


class Counter:
    def count(self, text):
        return len(text)//4


class Store:
    def __init__(self, history):
        self.rows = deepcopy(history)
    def read(self, *args):
        return self.rows
    def save(self, *args):
        self.rows.append(args[-1])


class Client:
    def __init__(self):
        self.events, self.prompts = [], []
    def structured(self, prompt, cls, **kwargs):
        self.prompts.append(prompt)
        return QueryResolution(standalone_query='latest topic',needs_clarification=False,history_only=False,reason='resolved')
    def summary(self, since=0):
        return {'events':[], 'api_calls':0,'cache_hits':0,'paid_cost_usd':0.,'logical_cost_usd':0.,'logical_api_latency_seconds':0.}


class Retriever:
    def __init__(self, *args):
        self.method = args[-1]
    def retrieve(self, query, budget):
        return RetrievalResult(self.method,query,[],[],'',0,{})


class RunnerCompatibility(unittest.TestCase):
    def test_new_workbook_is_separate_while_original_bytes_are_protected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('data/corpus.json', 'data/index.json', 'data/study_v1/snapshot.json',
                         'data/study_v1/run_lock.json', 'outputs/study_v1/results.jsonl'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('original', encoding='utf-8')
            folder = root / 'outputs/01a100ad-bcd6-7540-8734-1b1dfa58e045'
            folder.mkdir(parents=True)
            original = folder / 'RAG_150_QA_450_answers_review.xlsx'
            original.write_bytes(b'old workbook')
            protected = protect_original(root)
            (folder / 'RAG_v2_200_QA_800_answers_review.xlsx').write_bytes(b'new workbook')
            self.assertEqual(protected, protect_original(root))
            original.write_bytes(b'changed original workbook')
            with self.assertRaisesRegex(ValueError, 'original protected artifact changed'):
                protect_original(root)

    def test_baselines_receive_identical_answer_arguments_and_resolver_prompt(self):
        history=[{'turn_index':1,'question':'ใช้กลุ่มตัวอย่าง 25 คน','answer':{'answer':'รับทราบ'}}]
        response=ChatAnswer(answer='ตอบตามข้อมูล',citations=[],history_citations=[],insufficient_evidence=True,missing_information=[],needs_clarification=False)
        for method in ['B0','M1','M2']:
            captured=[]
            clients=[]
            for cls, module in [(ConversationRunner,'raglab.conversation'),(Runner,'raglab.study_v2.runner')]:
                client, store=Client(),Store(history)
                clients.append(client)
                def answer(*args, **kwargs):
                    captured.append((args[0],args[1].context,args[3],args[4],kwargs))
                    return response
                with patch(module+'.Retriever',Retriever), patch(module+'.conversation_answer',answer):
                    row=cls(None,client,Counter(),Config(),'run',store=store).ask('c1','แล้วค่าเฉลี่ยของกลุ่มนั้น?',method,turn_index=2)
                self.assertEqual(row['history_before'][0]['content'],'ใช้กลุ่มตัวอย่าง 25 คน')
            self.assertEqual(captured[0],captured[1])
            self.assertEqual(clients[0].prompts,clients[1].prompts)
    def test_control_resolution_is_exact_main_replay(self):
        client=Client()
        replay={'standalone_query':'original main query','needs_clarification':True,'history_only':False,'reason':'main ambiguity'}
        response=ChatAnswer(answer='ถามเพิ่ม',citations=[],history_citations=[],insufficient_evidence=True,missing_information=['referent'],needs_clarification=True)
        with patch('raglab.study_v2.runner.conversation_answer',return_value=response):
            r=Runner(None,client,Counter(),Config(),'run',replay_resolution=replay).ask('c1','แล้วอันนั้น?', 'M3_seed_context',turn_index=2,replay_history=[{'turn_id':'t1:user','role':'user','content':'topic'}],persist=False)
        self.assertEqual(r['resolution'],replay)
        self.assertEqual(client.prompts,[])


if __name__ == '__main__':
    unittest.main()
