"""Recompute the original 158-question paper results after quote-format repairs.

Only archived DR/LAHR/LRR rankings and the already saved LRR8 held-out rankings
are read. No revised-200 questions, new answers, APIs, or live locks are used.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / '.tmp/pa0124_quoteformat_v9_20261115'
STUDY = ROOT / 'research_artifacts/experiments/study_v2'
QUESTIONS = STUDY / 'effective_questions.json'
CORPUS = ROOT / 'data/corpus.json'
PARTS = sorted((STUDY / 'final_projection/results.jsonl.parts').glob('part-*.jsonl'))
LRR8 = ROOT / 'outputs/lrr_latency_8w_20261115'
OVERLAY = ROOT / 'outputs/pa0124_hard_rerun_20261115/gold_quote_format_overlay.json'
HISTORICAL_AUDIT = ROOT / '.tmp/pa0124_hard_rerun_20261115/historical_format_comparison.json'
METRIC_SCRIPT = Path(__file__).resolve().parent / 'recompute_retrieval.py'
PRIOR_METRICS = ROOT / 'outputs/review_pa0124_20261105/analysis/per_question_metrics.csv'
PRIOR_BOOTSTRAP = ROOT / '.tmp/pa0124_lrr8_green_20261115/analysis/updated_dr_lrr8_heldout_intervals.csv'
SEED, RESAMPLES = 20261004, 10000
METHODS = {'B0': 'DR', 'M1': 'LAHR', 'M3': 'LRR'}
METRICS = ('recall@10', 'ndcg@10', 'evidence_qualified_mrr@10')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csv_file(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def context_coverage(row, case, chunks):
    """Match raglab.evaluation.source_coverage on saved selected context IDs."""
    visible = defaultdict(list)
    for cid in row['context_ids']:
        chunk = chunks[cid]
        visible[chunk['unit_id']].append(chunk['text'])
    required, facet_hits = defaultdict(list), []
    for facet in case['facets']:
        hits = []
        for evidence in facet['evidence']:
            present = all(any(quote in text for text in visible[evidence['unit_id']])
                          for quote in evidence['quotes'])
            required[evidence['unit_id']].append(present)
            hits.append(present)
        facet_hits.append(bool(hits) and all(hits))
    unit_hits = [all(hits) for hits in required.values()]
    return {'context_complete_evidence': int(bool(facet_hits) and all(facet_hits)),
            'context_evidence_recall': float(np.mean(unit_hits)) if unit_hits else 0.0,
            'context_facet_coverage': float(np.mean(facet_hits)) if facet_hits else 0.0}


def bootstrap(records, groups, *, normalized):
    group_ids = sorted(groups)
    sizes = np.array([len(groups[g]) for g in group_ids], dtype=float)
    draws = np.random.default_rng(SEED).integers(0, len(group_ids), (RESAMPLES, len(group_ids)))
    key = 'format_normalized' if normalized else 'strict_original'
    results = []
    for metric in METRICS:
        differences = {qid: records[('M3', qid)][key][metric] - records[('B0', qid)][key][metric]
                       for group in group_ids for qid in groups[group]}
        sums = np.array([sum(differences[qid] for qid in groups[g]) for g in group_ids], dtype=float)
        values = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        lo, hi = np.quantile(values, [.025, .975], method='linear')
        results.append({'split': 'test', 'difference_direction': 'updated_LRR_minus_DR',
            'metric': metric, 'questions': 96, 'clusters': len(group_ids),
            'resamples': RESAMPLES, 'seed': SEED,
            'dr_mean': float(np.mean([records[('B0', qid)][key][metric] for qid in sorted(differences)])),
            'lrr_mean': float(np.mean([records[('M3', qid)][key][metric] for qid in sorted(differences)])),
            'mean_difference': float(sums.sum() / sizes.sum()),
            'ci95_low': float(lo), 'ci95_high': float(hi),
            'ci_includes_zero': bool(lo <= 0 <= hi),
            'lrr_wins': sum(x > 1e-12 for x in differences.values()),
            'ties': sum(abs(x) <= 1e-12 for x in differences.values()),
            'dr_wins': sum(x < -1e-12 for x in differences.values())})
    return results


def main():
    assert len(PARTS) == 5
    originals = load(QUESTIONS)
    original_by_id = {q['question_id']: q for q in originals}
    assert len(originals) == len(original_by_id) == 200
    spec = importlib.util.spec_from_file_location('original_literal_metrics_v9', METRIC_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    eligible_ids = {qid for qid, q in original_by_id.items() if module.eligible(q)}
    assert len(eligible_ids) == 158
    assert Counter(original_by_id[qid]['split'] for qid in eligible_ids) == {'dev': 25, 'test': 96, 'new50': 37}
    normalized_by_id = deepcopy(original_by_id)
    overlay = load(OVERLAY)
    assert len(overlay['affected_questions']) == 8
    assert not overlay['unresolved']
    assert all(change['question_id'] in eligible_ids for change in overlay['changes'])
    for change in overlay['changes']:
        case = normalized_by_id[change['question_id']]
        evidence = case['facets'][change['facet_index']]['evidence'][change['evidence_index']]
        assert evidence['unit_id'] == change['unit_id']
        assert change['old_quote'] in evidence['quotes']
        new_quotes = []
        for quote in evidence['quotes']:
            new_quotes.extend(change['new_quotes'] if quote == change['old_quote'] else [quote])
        evidence['quotes'] = new_quotes
    for qid in original_by_id:
        assert {k: v for k, v in original_by_id[qid].items() if k != 'facets'} == {k: v for k, v in normalized_by_id[qid].items() if k != 'facets'}
        if qid not in overlay['affected_questions']:
            assert original_by_id[qid] == normalized_by_id[qid]
    corpus = load(CORPUS)
    chunks = {c['chunk_id']: c for c in corpus['chunks']}
    source_units = {u['unit_id']: u for u in corpus['units']}
    unit_chunks = defaultdict(list)
    for chunk in chunks.values():
        unit_chunks[chunk['unit_id']].append(chunk['text'])
    for change in overlay['changes']:
        for quote in change['new_quotes']:
            assert quote in source_units[change['unit_id']]['text']
            assert any(quote in text for text in unit_chunks[change['unit_id']])

    archive, ranking_paths = {}, {}
    for path in PARTS:
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                key = (row['method'], row['question_id'])
                assert key not in archive
                archive[key] = row
                ranking_paths[key] = path
    assert len(archive) == 1042
    fresh_paths = [LRR8/'answers'/(qid+'.json') for qid in eligible_ids if original_by_id[qid]['split'] == 'test']
    inputs = [QUESTIONS, CORPUS, OVERLAY, HISTORICAL_AUDIT, METRIC_SCRIPT, PRIOR_METRICS, PRIOR_BOOTSTRAP,
              *PARTS, *fresh_paths]
    before = {str(p): sha(p) for p in inputs}
    historical = {(r['method'], r['question_id']): r for r in load(HISTORICAL_AUDIT)['per_question']}
    prior_group = {(r['raw_method'], r['question_id']): r['group_id']
                   for r in load_csv(PRIOR_METRICS) if r['retrieval_eligible'] == 'True' and r['raw_method'] in METHODS}

    records = {}
    context_rows = []
    for method in METHODS:
        for qid in sorted(eligible_ids):
            case = original_by_id[qid]
            raw = archive[(method, qid)]
            source = ranking_paths[(method, qid)]
            if method == 'M3' and case['split'] == 'test':
                source = LRR8/'answers'/(qid+'.json')
                raw = load(source)
                assert raw['question_id'] == qid and raw['workers'] == 8
            assert raw['question'] == case['question']
            strict = module.calculate_metrics(raw, case, chunks)
            normalized = module.calculate_metrics(raw, normalized_by_id[qid], chunks)
            cached = historical[(method, qid)]
            for metric in METRICS:
                assert abs(strict[metric] - cached['old'][metric]) < 1e-12
                assert abs(normalized[metric] - cached['format_normalized'][metric]) < 1e-12
            group_id = case.get('group_id') or archive[(method, qid)].get('group_id') or qid
            assert group_id == prior_group[(method, qid)]
            records[(method, qid)] = {'question_id': qid, 'method': method,
                'method_label': METHODS[method], 'split': case['split'], 'group_id': group_id,
                'ranking_source': str(source.relative_to(ROOT)),
                'strict_original': strict, 'format_normalized': normalized,
                'quote_format_changed': qid in overlay['affected_questions']}
            strict_context = context_coverage(raw, case, chunks)
            normalized_context = context_coverage(raw, normalized_by_id[qid], chunks)
            context_rows.append({'question_id': qid, 'method': method, 'split': case['split'],
                **{'old_'+k:v for k,v in strict_context.items()},
                **{'format_normalized_'+k:v for k,v in normalized_context.items()}})

    summaries = []
    for split in ('dev', 'test', 'new50', 'overall'):
        for method in METHODS:
            selected = [r for (m, _), r in records.items() if m == method and (split == 'overall' or r['split'] == split)]
            expected_n = {'dev':25,'test':96,'new50':37,'overall':158}[split]
            assert len(selected) == expected_n
            summaries.append({'split': split, 'method': METHODS[method], 'raw_method': method,
                'eligible_questions': len(selected), 'total_questions': {'dev':30,'test':120,'new50':50,'overall':200}[split],
                'clusters': len({r['group_id'] for r in selected}),
                **{metric: float(np.mean([r['format_normalized'][metric] for r in selected])) for metric in METRICS},
                **{'old_'+metric: float(np.mean([r['strict_original'][metric] for r in selected])) for metric in METRICS}})

    groups = defaultdict(list)
    for qid in sorted(qid for qid in eligible_ids if original_by_id[qid]['split'] == 'test'):
        group_id = records[('B0', qid)]['group_id']
        assert all(records[(m, qid)]['group_id'] == group_id for m in METHODS)
        groups[group_id].append(qid)
    assert len(groups) == 62 and sum(map(len, groups.values())) == 96
    intervals = bootstrap(records, groups, normalized=True)
    original_intervals = bootstrap(records, groups, normalized=False)
    prior_intervals = {r['metric']:r for r in load_csv(PRIOR_BOOTSTRAP)}
    for row in original_intervals:
        for field in ('mean_difference','ci95_low','ci95_high'):
            assert abs(row[field] - float(prior_intervals[row['metric']][field])) < 1e-14

    context_comparisons = []
    for label, raw_lookup in [('original_LRR4', lambda qid: archive[('M3',qid)]),
                              ('updated_LRR8', lambda qid: load(LRR8/'answers'/(qid+'.json')))]:
        ids = sorted(qid for qid in eligible_ids if original_by_id[qid]['split']=='test')
        strict_values, normalized_values, changed_ids = [], [], []
        for qid in ids:
            raw = raw_lookup(qid)
            a = context_coverage(raw, original_by_id[qid], chunks)['context_complete_evidence']
            b = context_coverage(raw, normalized_by_id[qid], chunks)['context_complete_evidence']
            strict_values.append(a); normalized_values.append(b)
            if a != b:
                changed_ids.append(qid)
        assert sum(strict_values) == {'original_LRR4':66,'updated_LRR8':68}[label]
        context_comparisons.append({'method_version':label,'questions':96,
            'old_complete_context_count':sum(strict_values), 'format_normalized_complete_context_count':sum(normalized_values),
            'format_normalized_complete_context_percent':100*sum(normalized_values)/96,
            'changed_question_ids':changed_ids})

    after = {str(p): sha(p) for p in inputs}
    assert before == after
    OUT.mkdir(parents=True, exist_ok=True)
    flat = []
    for (method, qid), row in records.items():
        flat.append({k:row[k] for k in ('question_id','method','method_label','split','group_id','ranking_source','quote_format_changed')} |
            {metric:row['format_normalized'][metric] for metric in METRICS} |
            {'old_'+metric:row['strict_original'][metric] for metric in METRICS})
    csv_file('retrieval_summary.csv', summaries)
    csv_file('per_question_metrics.csv', flat)
    csv_file('heldout_paired_cluster_intervals.csv', intervals)
    csv_file('heldout_original_interval_reproduction.csv', original_intervals)
    csv_file('per_question_context_coverage.csv', context_rows)
    csv_file('heldout_selected_context_completeness.csv', context_comparisons)
    csv_file('heldout_cluster_membership.csv', [
        {'group_id':g,'question_id':qid,'eligible_cluster_size':len(groups[g])} for g in sorted(groups) for qid in groups[g]])
    report = {'analysis_version':'pa0124-quoteformat-v9-saved158',
        'purpose':'Only original question set and saved rankings with literal quote-format repairs',
        'original_question_count':200,'retrieval_eligible':158,'split_eligible_counts':{'dev':25,'test':96,'new50':37},
        'fresh_revised200_experiment_used':False,'new_answers_generated':False,'external_api_calls':0,
        'rankings_changed':False,'questions_or_reference_answers_changed':False,
        'quote_format_repair_ids':overlay['affected_questions'],
        'latest_saved_lrr8_test_rankings_used':96,
        'historical_format_audit_reproduced_per_question_metric_rows':len(records),
        'source_files_sha256':before,'source_files_unchanged':True,
        'summary':summaries,'paired_cluster_intervals':intervals,
        'original_intervals_reproduced_tolerance':1e-14,
        'heldout_selected_context_completeness':context_comparisons,
        'bootstrap_protocol':{'questions':96,'clusters':62,'resamples':RESAMPLES,'seed':SEED,
            'cluster_order':'Lexicographically sorted existing group_id clusters',
            'sampling':'Sample62clusterswithreplacement, retaining all eligible questions in each sampled group',
            'statistic':'Question-weighted paired mean difference, updated LRR minus DR, using unrounded metrics',
            'interval':'Marginal two-sided95percentpercentileinterval, NumPylinearquantiles',
            'multiple_testing':'No multiplicity adjustment; not a superiority or equivalence test',
            'numpy_version':np.__version__}}
    (OUT/'statistics_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'summary':summaries,'paired_cluster_intervals':intervals,
                      'selected_context':context_comparisons,'source_files_unchanged':True},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
