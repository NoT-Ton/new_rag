"""Offline oracle audit of whether fixed gold can receive Recall@10=1.

This constructs evidence-only oracle rankings for input validation. It never
reads model predictions, calls an API, changes gold, or reports these values as
experimental performance.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / '.tmp/pa0124_hard_rerun_20261115'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligibility(q):
    return (q.get('grounding') in {'corpus', 'mixed'} and bool(q.get('facets'))
            and not q.get('reference_audit', {}).get('needs_review'))


def default_reviewed_draft():
    """Build an in-memory draft only; never write/relax any frozen snapshot."""
    original_path = ROOT / 'research_artifacts/experiments/study_v2/effective_questions.json'
    review_path = ROOT / '.tmp/pa0124_hard_questions_v1_20261115/review_data.json'
    original = load_json(original_path)
    replacements = {q['question_id']: q for q in load_json(review_path)['questions']}
    result = []
    for old in original:
        q = deepcopy(old)
        replacement = replacements.get(q['question_id'])
        if replacement:
            q.update(question=replacement['question'], category=replacement['category'],
                     grounding='corpus', reference_answer=replacement['reference_answer'],
                     facets=deepcopy(replacement['facets']), reference_audit={'needs_review': False})
            if q['question_id'] == 'n030-t1':
                for facet in q['facets']:
                    for ev in facet['evidence']:
                        if ev['unit_id'] == '1664d88f6c3001ca.p0014.3':
                            ev['quotes'] = ['X | 4 | 6 | 10 | 15 | 22 | 25',
                                            'f | 2 | 3 | 4 | 5 | 3 | 1']
        result.append(q)
    return result, [original_path, review_path]


def minimum_unit_cover(unit_chunks, quotes):
    """Exact set cover with unit-local chunk masks and finite DP states."""
    quotes = list(dict.fromkeys(quotes))
    missing = [quote for quote in quotes if not any(quote in c['text'] for c in unit_chunks)]
    if missing:
        return None, missing
    target = (1 << len(quotes)) - 1
    options = []
    for c in sorted(unit_chunks, key=lambda c: c['chunk_id']):
        mask = sum(1 << i for i, quote in enumerate(quotes) if quote in c['text'])
        if mask:
            options.append((mask, c['chunk_id']))
    # Drop identical coverage masks; the lexicographically first chunk suffices.
    mask_to_chunk = {}
    for mask, cid in options:
        mask_to_chunk.setdefault(mask, cid)
    options = sorted(mask_to_chunk.items(), key=lambda x: (-x[0].bit_count(), x[1]))
    options = [(m, cid) for m, cid in options
               if not any(m != n and (m | n) == n for n, _ in options)]
    states = {0: ()}
    for mask, cid in options:
        for covered, selected in list(states.items()):
            combined = covered | mask
            candidate = selected + (cid,)
            if combined not in states or (len(candidate), candidate) < (len(states[combined]), states[combined]):
                states[combined] = candidate
    if target not in states:
        raise AssertionError('Every quote visible but finite set cover failed')
    return list(states[target]), []


def inspect(questions, corpus, calculator):
    chunks = {c['chunk_id']: c for c in corpus['chunks']}
    by_unit = defaultdict(list)
    for chunk in chunks.values():
        by_unit[chunk['unit_id']].append(chunk)
    reports = []
    for q in questions:
        if not eligibility(q):
            continue
        requirements = defaultdict(list)
        for facet in q['facets']:
            for ev in facet['evidence']:
                requirements[ev['unit_id']].extend(ev['quotes'])
        covers, unreachable = {}, []
        for unit, quotes in sorted(requirements.items()):
            cover, missing = minimum_unit_cover(by_unit[unit], quotes)
            if cover is None:
                unreachable.append({'unit_id': unit, 'missing_quotes': missing,
                                    'available_chunk_ids': [c['chunk_id'] for c in by_unit[unit]]})
            else:
                covers[unit] = cover
        total_cover = sum(map(len, covers.values())) if not unreachable else None
        # Optimal maximum recall under K is obtained by taking the cheapest
        # independent unit covers; every source unit has equal recall weight.
        selected_units, count = [], 0
        for unit, cover in sorted(covers.items(), key=lambda x: (len(x[1]), x[0])):
            if count + len(cover) <= 10:
                selected_units.append(unit)
                count += len(cover)
        # Put one first chunk of each fully covered unit before any second
        # chunk; if every unit fits, this is also ideal binary-DCG ordering.
        ordered = [covers[u][0] for u in selected_units]
        ordered += [cid for u in selected_units for cid in covers[u][1:]]
        assert len(ordered) == len(set(ordered)) <= 10
        metric = calculator({'ranking': [{'chunk_id': cid} for cid in ordered]}, q, chunks)
        possible_recall = len(selected_units) / len(requirements)
        assert abs(metric['recall@10'] - possible_recall) < 1e-12
        reports.append({'question_id': q['question_id'], 'split': q['split'],
            'required_source_units': len(requirements),
            'minimum_chunks_for_all_units': total_cover,
            'unreachable_units': unreachable,
            'oracle_top10_chunk_ids': ordered,
            'oracle_recall_at_10': metric['recall@10'],
            'oracle_ndcg_at_10': metric['ndcg@10'],
            'all_required_evidence_can_fit_in_top10': not unreachable and total_cover <= 10})
    assert reports
    failed = [r for r in reports if not r['all_required_evidence_can_fit_in_top10']]
    return {'eligible_questions': len(reports),
            'eligible_by_split': dict(Counter(r['split'] for r in reports)),
            'all_gold_can_achieve_recall_1': not failed,
            'max_required_source_units': max(r['required_source_units'] for r in reports),
            'max_minimum_chunk_count_among_reachable_questions': max(
                (r['minimum_chunks_for_all_units'] for r in reports if r['minimum_chunks_for_all_units'] is not None), default=None),
            'questions_needing_more_than_10_chunks': [r['question_id'] for r in reports
                if r['minimum_chunks_for_all_units'] is not None and r['minimum_chunks_for_all_units'] > 10],
            'questions_with_missing_literal_quotes': [r['question_id'] for r in reports if r['unreachable_units']],
            'oracle_mean_recall_at_10': sum(r['oracle_recall_at_10'] for r in reports) / len(reports),
            'oracle_mean_ndcg_at_10': sum(r['oracle_ndcg_at_10'] for r in reports) / len(reports),
            'failures': failed, 'question_reports': reports}


def historical_comparison(evaluation_questions, corpus, calculator, output):
    """Rescore the same old rankings; never count these as a new experiment."""
    original_path = ROOT / 'research_artifacts/experiments/study_v2/effective_questions.json'
    original = {q['question_id']: q for q in load_json(original_path)}
    old_ids = {qid for qid, q in original.items() if eligibility(q)}
    assert len(old_ids) == 158
    revised = {q['question_id']: q for q in evaluation_questions}
    assert old_ids <= set(revised)
    for qid in old_ids:
        assert revised[qid]['question'] == original[qid]['question'], qid
        before_units = {e['unit_id'] for f in original[qid]['facets'] for e in f['evidence']}
        after_units = {e['unit_id'] for f in revised[qid]['facets'] for e in f['evidence']}
        assert before_units == after_units, qid
    shards = sorted((ROOT / 'research_artifacts/experiments/study_v2/final_projection/results.jsonl.parts').glob('part-*.jsonl'))
    assert len(shards) == 5
    records = {}
    for file in shards:
        for line in file.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row['method'] in {'B0', 'M1', 'M3'} and row['question_id'] in old_ids:
                key = (row['method'], row['question_id'])
                assert key not in records, key
                records[key] = row
    assert len(records) == 158 * 3
    latest = ROOT / 'outputs/lrr_latency_8w_20261115/answers'
    used_latest = []
    for qid in old_ids:
        if original[qid]['split'] == 'test':
            file = latest / (qid + '.json')
            assert file.is_file()
            records[('M3', qid)] = load_json(file)
            used_latest.append(file)
    assert len(used_latest) == 96
    chunks = {c['chunk_id']: c for c in corpus['chunks']}
    per_question = []
    for (method, qid), row in sorted(records.items()):
        before = calculator(row, original[qid], chunks)
        after = calculator(row, revised[qid], chunks)
        per_question.append({'method': method, 'question_id': qid, 'split': original[qid]['split'],
                             'old': before, 'format_normalized': after})
    summary = []
    for split in ('overall', 'dev', 'test', 'new50'):
        for method, label in (('B0', 'DR'), ('M1', 'LAHR'), ('M3', 'LRR updated8w')):
            selected = [r for r in per_question if r['method'] == method and (split == 'overall' or r['split'] == split)]
            n = len(selected)
            assert n == {'overall': 158, 'dev': 25, 'test': 96, 'new50': 37}[split]
            item = {'split': split, 'method': label, 'raw_method': method, 'eligible_questions': n}
            for metric in ('recall@10', 'ndcg@10'):
                before = sum(r['old'][metric] for r in selected) / n
                after = sum(r['format_normalized'][metric] for r in selected) / n
                item.update({f'old_{metric}': before, f'format_normalized_{metric}': after,
                             f'delta_{metric}': after - before})
            item['questions_with_changed_metrics'] = [r['question_id'] for r in selected
                if any(abs(r['old'][m] - r['format_normalized'][m]) > 1e-12 for m in ('recall@10', 'ndcg@10'))]
            summary.append(item)
    expected_old_recall = {'B0': 0.6937010247136829, 'M1': 0.60750452079566, 'M3': 0.6766576250753467}
    for item in summary:
        if item['split'] == 'overall':
            assert abs(item['old_recall@10'] - expected_old_recall[item['raw_method']]) < 1e-10
    output.write_text(json.dumps({'purpose': 'offline old158 gold-format audit, not a new model experiment',
        'old_question_ids_unchanged': True, 'rankings_unchanged': True, 'questions': 158,
        'methods': 3, 'external_api_calls': 0,
        'latest_lrr8_test_rankings_used': 96,
        'summary': summary, 'per_question': per_question}, ensure_ascii=False, indent=2), encoding='utf-8')
    return [r for r in summary if r['split'] == 'overall']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('questions', nargs='?', type=Path,
                        help='Snapshot dict with questions or raw question list; default in-memory reviewed draft')
    parser.add_argument('--output', type=Path, default=WORK / 'report.json')
    parser.add_argument('--historical-compare', action='store_true',
                        help='Also rescore original158 saved rankings against the supplied evaluation questions')
    args = parser.parse_args()
    corpus_path = ROOT / 'data/corpus.json'
    calculator_path = Path(__file__).resolve().parents[1] / 'retrieval' / 'recompute_retrieval.py'
    if args.questions:
        value = load_json(args.questions)
        questions = value['questions'] if isinstance(value, dict) else value
        inputs = [args.questions]
        input_label = str(args.questions)
    else:
        questions, inputs = default_reviewed_draft()
        input_label = 'in_memory_reviewed_draft_with_n030_table_rows'
    inputs += [corpus_path, calculator_path]
    hashes = {str(p): sha(p) for p in inputs}
    spec = importlib.util.spec_from_file_location('saved_metric_definition', calculator_path)
    calculator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calculator)
    result = inspect(questions, load_json(corpus_path), calculator.calculate_metrics)
    for name, expected in hashes.items():
        assert sha(Path(name)) == expected, name
    report = {'purpose': 'gold reachability input audit, not model experimental performance',
              'input': input_label, 'input_sha256': hashes, 'external_api_calls': 0,
              'source_inputs_modified': False, **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.historical_compare:
        if args.questions is None:
            raise ValueError('Historical comparison requires an explicit normalized evaluation question file')
        comparison = historical_comparison(questions, load_json(corpus_path), calculator.calculate_metrics,
                                          WORK / 'historical_format_comparison.json')
        print(json.dumps({'historical_offline_comparison': comparison}, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ('eligible_questions', 'eligible_by_split',
        'all_gold_can_achieve_recall_1', 'max_required_source_units',
        'max_minimum_chunk_count_among_reachable_questions',
        'questions_needing_more_than_10_chunks', 'questions_with_missing_literal_quotes',
        'oracle_mean_recall_at_10', 'external_api_calls')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
