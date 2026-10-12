import json
from copy import deepcopy
import unittest

import numpy as np
from pydantic import ValidationError

from raglab.api import OpenRouter
from raglab.core import Chunk, Config, context_text, digest
from raglab.retrieval import Index
from raglab.study_v2.m3 import (M3Retriever, M3_VERSION, decode_rank_batch,
                               rank_batch_schema, rank_batch_sources, rank_span_catalog)


def chunk(cid, unit, text, kind="text", deps=None, page=1):
    return Chunk(cid, unit, "doc", "fixture.pdf", page, "1", kind, text, 0, len(text), deps or [])


class Counter:
    def count(self, value):
        return len(value)


class Client:
    def __init__(self, incorrect_span=False, all_irrelevant=False):
        self.events, self.incorrect_span, self.all_irrelevant = [], incorrect_span, all_irrelevant
        self.prompts = []
    def embed(self, texts, query=False):
        return np.array([[1., 0.] for _ in texts])
    def structured(self, prompt, cls, **kwargs):
        self.prompts.append(prompt)
        data = json.JSONDecoder().raw_decode(prompt[prompt.index('{"query"'):])[0]
        values = {}
        first = data['candidates'][0]['chunks'][0]['ordered_source_spans'][0]['span_id']
        for item in data['candidates']:
            own = item['chunks'][0]['ordered_source_spans'][0]
            score = 0 if self.all_irrelevant else 4 if 'KR-21' in own['text'] else 2
            values[item['output_slot']] = {'relevance': score,
                'span_ids': [] if not score else [first if self.incorrect_span else own['span_id']], 'reason': 'source match'}
        return cls.model_validate(values)
    def summary(self, since=0):
        return {'events': []}


class M3Tests(unittest.TestCase):
    def index(self):
        chunks = [chunk('wrong.c000', 'u0', 'KR-20 uses p and q.'),
                  chunk('label.c000', 'u1', 'KR-21'),
                  chunk('formula.c000', 'u2', 'KR-21 formula Xbar.', 'formula', ['u3']),
                  chunk('vars.c000', 'u3', 'Xbar means average.', 'definition'),
                  chunk('otherpage.c000', 'u4', 'Unrelated next page.', page=2)]
        vectors = np.array([[1., 0.], [.9, .1], [.8, .2], [.7, .3], [.6, .4]], dtype=np.float32)
        return Index(chunks, vectors, allow_fixture=True)
    def test_rerank_and_exact_formula_dependencies(self):
        client = Client()
        r = M3Retriever(self.index(), client, Counter(), Config()).retrieve('KR-21', 2000)
        self.assertEqual(r.trace['judgments']['formula.c000']['relevance'], 4)
        core, neighbors = M3Retriever(self.index(), client, Counter(), Config()).bundle('formula.c000')
        self.assertEqual({c.chunk_id for c in core}, {'formula.c000', 'vars.c000'})
        self.assertNotIn('otherpage.c000', {c.chunk_id for c in neighbors})
        self.assertEqual(len(r.context_ids) if hasattr(r, 'context_ids') else len(r.chunks), len({c.chunk_id for c in r.chunks}))
        self.assertNotIn('reference_answer', '\n'.join(client.prompts))
    def test_foreign_span_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'candidate_'):
            M3Retriever(self.index(), Client(incorrect_span=True), Counter(), Config()).retrieve('KR-21', 2000)
    def test_wire_slots_have_distinct_own_span_enums(self):
        common = chunk('shared.c000', 'shared', 'shared source')
        sources = rank_batch_sources(['a', 'b'], {'a': ([common], []), 'b': ([common], [])})
        schema = rank_batch_schema(sources)
        fields = schema.model_json_schema()
        self.assertEqual(fields['required'], ['candidate_0', 'candidate_1'])
        for index in (0, 1):
            self.assertEqual(fields['properties'][f'candidate_{index}']['anyOf'],
                [{'$ref': f'#/$defs/M3JudgementLowSlot_{index}'},
                 {'$ref': f'#/$defs/M3JudgementHighSlot_{index}'}])
            for branch in ('Low', 'High'):
                definition = fields['$defs'][f'M3Judgement{branch}Slot_{index}']
                item = definition['properties']['span_ids']
                self.assertEqual(item['items']['const'], f'q{index}')
                self.assertEqual(item['maxItems'], 2)
                self.assertFalse(definition['additionalProperties'])
        wire = {'candidate_0': {'relevance': 3, 'span_ids': ['q0'], 'reason': 'literal'},
                'candidate_1': {'relevance': 3, 'span_ids': ['q1'], 'reason': 'literal'}}
        decoded = decode_rank_batch(wire, sources)
        self.assertEqual(decoded['a']['quotes'], decoded['b']['quotes'])
        wire['candidate_1']['span_ids'] = ['q0']
        # Both candidates contain the same source chunk, but q0 belongs only to slot0.
        with self.assertRaises(ValidationError):
            schema.model_validate(wire)
        with self.assertRaises(ValidationError):
            decode_rank_batch(wire, sources)
    def test_literal_catalog_boundaries_and_support_requirement(self):
        text = 'ก' * 359 + '\n' + 'ข้อเท็จจริง' + '\\frac{1}{2}'
        sources = rank_batch_sources(['a'], {'a': ([chunk('a.c000', 'a', text)], [])})
        catalog = rank_span_catalog(sources)
        self.assertEqual(catalog['q0']['quote'], text[:360])
        self.assertEqual(catalog['q1']['quote'], text[360:720])
        wire = {'candidate_0': {'relevance': 4, 'span_ids': ['q0', 'q1'], 'reason': 'full source'}}
        self.assertEqual(decode_rank_batch(wire, sources)['a']['quotes'], list(catalog.values()))
        wire['candidate_0']['span_ids'] = []
        with self.assertRaises(ValidationError):
            decode_rank_batch(wire, sources)
        wire['candidate_0']['relevance'] = 1
        self.assertEqual(decode_rank_batch(wire, sources)['a']['quotes'], [])
        wire['candidate_0']['span_ids'] = ['q0', 'q1', 'q0']
        with self.assertRaises(ValidationError):
            rank_batch_schema(sources).model_validate(wire)
    def test_empty_source_can_only_select_no_spans(self):
        sources = rank_batch_sources(['empty'], {'empty': ([chunk('empty.c000', 'empty', '')], [])})
        wire = {'candidate_0': {'relevance': 0, 'span_ids': [], 'reason': 'no source'}}
        self.assertEqual(decode_rank_batch(wire, sources)['empty']['quotes'], [])
        wire['candidate_0']['span_ids'] = ['q0']
        with self.assertRaises(ValidationError):
            rank_batch_schema(sources).model_validate(wire)
        wire['candidate_0']['span_ids'] = []
        for relevance in (2, 3, 4):
            wire['candidate_0']['relevance'] = relevance
            with self.assertRaises(ValidationError):
                rank_batch_schema(sources).model_validate(wire)
    def test_high_relevance_requires_proof_on_the_wire_without_score_repair(self):
        sources = rank_batch_sources(['a'], {'a': ([chunk('a.c000', 'a', 'known source')], [])})
        schema = rank_batch_schema(sources)
        for relevance in range(5):
            wire = {'candidate_0': {'relevance': relevance, 'span_ids': [], 'reason': 'same reason'}}
            if relevance < 2:
                self.assertEqual(decode_rank_batch(wire, sources)['a']['relevance'], relevance)
            else:
                with self.assertRaises(ValidationError):
                    schema.model_validate(wire)
            wire['candidate_0']['span_ids'] = ['q0']
            decoded = decode_rank_batch(wire, sources)['a']
            self.assertEqual(decoded['relevance'], relevance)
            self.assertEqual(decoded['reason'], 'same reason')
            self.assertEqual(decoded['quotes'], [{'chunk_id':'a.c000','quote':'known source'}])
    def test_api_wire_retains_nested_anyof_and_minimum_proof_constraint(self):
        sources = rank_batch_sources(['a'], {'a': ([chunk('a.c000', 'a', 'known source')], [])})
        schema = rank_batch_schema(sources)
        calls = []
        # Exercise the real wire serializer with an in-memory request stub.
        client = OpenRouter.__new__(OpenRouter)
        client.config = Config()
        client._provider = lambda role: {}
        def request(endpoint, payload, role, max_tokens):
            calls.append(payload)
            return {'choices':[{'message':{'content':json.dumps({'candidate_0':
                {'relevance':4,'span_ids':['q0'],'reason':'literal proof'}})}}]}
        client._request = request
        value = client.structured('literal sources only', schema, max_tokens=1800)
        self.assertEqual(value.candidate_0.relevance, 4)
        wire = calls[0]['response_format']['json_schema']
        self.assertTrue(wire['strict'])
        self.assertEqual(len(wire['schema']['properties']['candidate_0']['anyOf']), 2)
        high = wire['schema']['$defs']['M3JudgementHighSlot_0']
        self.assertEqual(high['properties']['relevance']['enum'], [2, 3, 4])
        self.assertEqual(high['properties']['span_ids']['minItems'], 1)
        self.assertEqual(high['properties']['span_ids']['maxItems'], 2)
        self.assertEqual(high['required'], ['relevance','span_ids','reason'])
        self.assertFalse(high['additionalProperties'])
    def test_rerank_batch_provenance_is_exact_wire_and_source_schema(self):
        client = Client()
        r = M3Retriever(self.index(), client, Counter(), Config()).retrieve('KR-21', 2000)
        self.assertEqual(r.trace['version'], M3_VERSION)
        self.assertEqual(len(r.trace['rerank_batches']), 1)
        record = r.trace['rerank_batches'][0]
        payload = json.JSONDecoder().raw_decode(client.prompts[0][client.prompts[0].index('{"query"'):])[0]
        sources = payload['candidates']
        self.assertEqual(record['candidate_ids'], [s['seed_chunk_id'] for s in sources])
        self.assertEqual(record['input_hash'], digest(payload))
        self.assertEqual(record['span_catalog_hash'], digest(rank_span_catalog(sources)))
        self.assertEqual(record['schema_name'], rank_batch_schema(sources).__name__)
        self.assertEqual(record['schema_hash'], digest(rank_batch_schema(sources).model_json_schema()))
        self.assertEqual(decode_rank_batch(record['raw_wire'], sources), r.trace['judgments'])
    def test_no_support_and_tiny_budget_do_not_fabricate_context(self):
        r = M3Retriever(self.index(), Client(all_irrelevant=True), Counter(), Config()).retrieve('KR-21', 2000)
        self.assertEqual(r.context, '')
        r = M3Retriever(self.index(), Client(), Counter(), Config()).retrieve('KR-21', 1)
        self.assertEqual(r.context_tokens, 0)
        self.assertTrue(any(s['reason']=='atomic_core_exceeds_remaining_budget' for s in r.trace['skipped']))
    def test_control_reuses_rank_and_rejects_changed_query(self):
        index, client = self.index(), Client()
        main = M3Retriever(index, client, Counter(), Config()).retrieve('KR-21', 2000)
        before = len(client.prompts)
        control = M3Retriever(index, client, Counter(), Config(), 'M3_seed_context', replay_trace=main.trace).retrieve('KR-21', 2000)
        self.assertEqual(main.trace['reranked_seeds'], control.trace['reranked_seeds'])
        self.assertEqual(main.trace['rerank_batches'], control.trace['rerank_batches'])
        self.assertEqual(len(client.prompts), before)
        with self.assertRaisesRegex(ValueError, 'share main'):
            M3Retriever(index, client, Counter(), Config(), 'M3_seed_context', replay_trace=main.trace).retrieve('KR-20', 2000)
        outdated = deepcopy(main.trace)
        outdated['version'] = 'm3-pointwise-v2'
        with self.assertRaisesRegex(ValueError, 'share main'):
            M3Retriever(index, client, Counter(), Config(), 'M3_seed_context', replay_trace=outdated).retrieve('KR-21', 2000)


if __name__ == '__main__':
    unittest.main()
