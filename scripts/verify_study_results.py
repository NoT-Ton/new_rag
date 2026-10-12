"""Verify saved research provenance and completeness without making model calls."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raglab.cli import setup
from raglab.core import read_json, write_json, TokenCounter, digest
from raglab.conversation import transcript, history_tokens
from raglab.study import all_trials, pilot_ids, active_run_id, implementation_lock
from raglab.study_data import load_snapshot, paths, validate_dataset
from raglab.study_types import MAIN_METHODS, ABLATIONS
from raglab.database import open_store


def verify(root, config, stage):
    data, out = paths(root)
    snapshot = load_snapshot(root)
    lock = read_json(data / 'run_lock.json')
    for key,value in implementation_lock(root, config, snapshot).items():
        assert lock[key] == value, f'Implementation/config changed: {key}'
    for name,expected_hash in lock['source_hashes'].items():
        assert digest((data/'source_snapshot'/name).read_text(encoding='utf-8')) == expected_hash, f'Source snapshot changed: {name}'
    if stage == 'final':
        assert read_json(data/'test_lock.json') == lock, 'Test protocol differs from main run'
    corpus = read_json(root / 'data/corpus.json')
    validate_dataset(snapshot['questions'], corpus, read_json(data / 'source_partition.json'))
    units = {u['unit_id']: u for u in corpus['units']}
    chunks = {c['chunk_id']: c for c in corpus['chunks']}
    for q in snapshot['questions']:
        for facet in q['facets']:
            for evidence in facet['evidence']:
                assert all(quote and quote in units[evidence['unit_id']]['text'] for quote in evidence['quotes'])
    rows = all_trials(active_run_id(root, snapshot))
    lookup = {(r['question_id'], r['method']): r for r in rows}
    assert len(lookup) == len(rows), 'Duplicate trial'
    questions = snapshot['questions']
    if stage == 'pilot':
        expected = {(q, m) for q in pilot_ids(questions) for m in MAIN_METHODS}
    else:
        expected = {(q['question_id'], m) for q in questions for m in MAIN_METHODS}
        expected |= {(q['question_id'], m) for q in questions if q['split'] == 'dev' for m in ABLATIONS}
        expected |= {(q['question_id'], m+'_no_history') for q in questions
            if q['split'] == 'dev' and q['conversation_id'] and q['turn_index'] > 1 for m in MAIN_METHODS}
    assert expected <= lookup.keys(), f'Missing {len(expected - lookup.keys())} trials'
    counter = TokenCounter(config.answer_model, root / 'data/tokenizers')
    store = open_store(root)
    for key in expected:
        r = lookup[key]
        assert r['status'] == 'ok' and r['study_hash'] == snapshot['study_hash']
        assert counter.count(r['context']) == r['context_tokens'] <= 4096
        # JSONB reorders object keys. Count the original serialized request, not a reordered reconstruction.
        request = store.cached(r['usage']['events'][-1]['cache_key'])['_request']['payload']
        assert request['response_format']['json_schema']['name'] == 'ChatAnswer'
        prompt = request['messages'][1]['content']
        supplied,_ = json.JSONDecoder().raw_decode(prompt[prompt.index('{"question":'):])
        assert supplied['question'] == r['question']
        assert supplied['history'] == r['history_visible'] and supplied['memory'] == r['memory']
        assert supplied['textbook_evidence'] == r['context']
        assert set(supplied) == {'question','current_user_turn_id','resolution','history','memory','textbook_evidence'}, 'Gold fields entered answer input'
        assert history_tokens(supplied['history'], supplied['memory'], counter) == r['history_tokens'] <= 2048
        assert set(r['context_ids']) <= chunks.keys(), 'Evidence outside the books'
        if not set(r['answer']['citations']) <= set(r['context_ids']):
            assert r['citation_validation_errors'], 'Unseen citation was not flagged'
        if r['grounding'] in {'history', 'unanswerable'}:
            assert all(value is None for value in r['metrics'].values()), 'Excluded case received a retrieval score'
        if r['method'] in MAIN_METHODS:
            prior = sorted([p for p in rows if p['method'] == r['method'] and p['conversation_id'] == r['conversation_id']
                and r['conversation_id'] and p['turn_index'] < r['turn_index']], key=lambda p:p['turn_index'])
            assert r['history_before'] == transcript(prior), 'History differs from this method actual previous answers'
        else:
            base = next(m for m in MAIN_METHODS if r['method'].startswith(m))
            main = lookup[(r['question_id'], base)]
            expected_history = [] if r['method'].endswith('_no_history') else main['history_before']
            assert r['history_before'] == expected_history, 'Control did not replay the fixed main history'
            if r['method'] in {'M2_rank', 'M2_mmr', 'M2_no_dependencies'}:
                if 'seed_candidates' in main['trace']:
                    assert r['trace']['seed_candidates'] == main['trace']['seed_candidates'], 'M2 control candidates changed'
                    assert r['trace']['facets'] == main['trace']['facets'], 'M2 control subquestions changed'
    result = {'stage':stage, 'verified_trials':len(expected), 'gold_questions':150,
        'books':len({u['document_id'] for u in units.values()}), 'source':'supplied ten-book corpus only',
        'checks':['frozen implementation and configuration', 'exact gold quotations', 'complete paired trials', 'context and history budgets',
            'original API prompt provenance', 'own actual answer history', 'control replay', 'M2 shared candidates', 'book-only evidence; invalid answer citations flagged'],
        'study_hash':snapshot['study_hash'], 'human_reviewed':False}
    write_json(out / (stage + '_verification.json'), result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['pilot','final'], default='final')
    args = parser.parse_args()
    root, config = setup(Path(__file__).resolve().parents[1])
    print(verify(root, config, args.stage))
