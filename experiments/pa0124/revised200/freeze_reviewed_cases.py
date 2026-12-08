"""Freeze the user-approved revised question set without touching live snapshots.

This module is pure local JSON/corpus processing. It never imports an API client.
Execution questions preserve all 178 untouched records exactly. A separately
labelled evaluation view repairs only proven quote-format/chunk-boundary issues.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
VERSION = 'pa0124-reviewed-hard22-fresh200-20261115-v1'
DEFAULT_REVIEW = ROOT / '.tmp/pa0124_hard_questions_v1_20261115/review_data.json'
DEFAULT_SOURCE = ROOT / 'research_artifacts/experiments/study_v2/effective_questions.json'
DEFAULT_CORPUS = ROOT / 'data/corpus.json'
OLD_FORMAT_IDS = {'c16-t1', 'c20-t1', 's018-t1', 's036-t1', 's043-t1', 's048-t1', 's065-t1', 's069-t1'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':')).encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def eligible(q):
    return q.get('grounding') in {'corpus', 'mixed'} and bool(q.get('facets')) and not q.get('reference_audit', {}).get('needs_review')


def strip_separator_lines(text):
    return '\n'.join(line for line in text.splitlines()
        if not re.fullmatch(r'[\s|:\-]+', line))


def canonical_layout(text):
    """Only whitespace and pure Markdown table separator rows are ignored."""
    return re.sub(r'\s+', ' ', strip_separator_lines(text)).strip()


def normalized_span_in_chunk(quote, text):
    """Map an equal whitespace-normalized quote back to a literal chunk span."""
    tokens = list(re.finditer(r'\S+', text))
    normalized, positions = [], []
    for i, token in enumerate(tokens):
        if i:
            normalized.append(' ')
            positions.append(tokens[i-1].end())
        for offset, char in enumerate(token.group()):
            normalized.append(char)
            positions.append(token.start()+offset)
    normalized = ''.join(normalized)
    needle = canonical_layout(quote)
    start = normalized.find(needle)
    if start < 0 or not needle:
        return None
    raw = text[positions[start]:positions[start+len(needle)-1]+1]
    if canonical_layout(raw) != needle:
        raise AssertionError('A proposed layout normalization changed content')
    return raw


def cover_split_source_quote(quote, chunk_texts):
    """The one known source paragraph is split into overlapping full phrases."""
    marker = 'โดยวิธีเรียนทางไกลมี 5 องค์ประกอบ'
    cut = 'และการแก้ปัญหา'
    if marker not in quote or cut not in quote:
        return None
    pieces = [quote[:quote.index(cut)], quote[quote.index(marker):]]
    if not all(any(p in text for text in chunk_texts) for p in pieces):
        return None
    covered = [False]*len(quote)
    for piece in pieces:
        at = quote.index(piece)
        covered[at:at+len(piece)] = [True]*len(piece)
    if not all(hit or char.isspace() for char, hit in zip(quote, covered)):
        raise AssertionError('Chunk-boundary splitting dropped substantive content')
    return pieces


def semantic_tokens(text):
    """Retain every data/word token; ignore only Markdown table/bullet syntax."""
    return [token for token in strip_separator_lines(text).split()
            if not re.fullmatch(r'[|:\-]+',token)]


def literal_both_layout_fragments(quote, source_text, chunk_texts):
    """Split at layout-only gaps into maximal literal source/chunk substrings.

    No word or data value is dropped. Unlike replacing a quote with reformatted
    chunk text, every resulting fragment remains literal in BOTH representations.
    """
    fragments=[]
    for line in quote.splitlines():
        if not line.strip() or re.fullmatch(r'[\s|:\-]+',line):
            continue
        if any(line in text for text in chunk_texts):
            fragments.append(line)
            continue
        span=next((value for text in chunk_texts
                   if (value:=normalized_span_in_chunk(line,text)) is not None),None)
        if span is None:
            return None
        original_tokens=list(re.finditer(r'\S+',line))
        indexed_tokens=list(re.finditer(r'\S+',span))
        if [t.group() for t in original_tokens]!=[t.group() for t in indexed_tokens]:
            return None
        start=0
        for i in range(1,len(original_tokens)):
            left_gap=line[original_tokens[i-1].end():original_tokens[i].start()]
            right_gap=span[indexed_tokens[i-1].end():indexed_tokens[i].start()]
            if left_gap != right_gap:
                piece=line[original_tokens[start].start():original_tokens[i-1].end()]
                if semantic_tokens(piece):
                    fragments.append(piece)
                start=i
        piece=line[original_tokens[start].start():original_tokens[-1].end()]
        if semantic_tokens(piece):
            fragments.append(piece)
    if not fragments:
        return []
    assert all(p in source_text and any(p in t for t in chunk_texts) for p in fragments)
    assert [token for p in fragments for token in semantic_tokens(p)] == semantic_tokens(quote), \
        'A format split must retain all substantive tokens in the original order'
    return fragments


def write_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Existing frozen artifact differs: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def build(review_path=DEFAULT_REVIEW, source_path=DEFAULT_SOURCE, corpus_path=DEFAULT_CORPUS):
    review, originals, corpus = read(review_path), read(source_path), read(corpus_path)
    assert len(originals) == len({q['question_id'] for q in originals}) == 200
    expected_targets = {q['question_id'] for q in originals if q.get('grounding') == 'unanswerable'}
    proposed = {q['question_id']:q for q in review['questions']}
    assert len(expected_targets) == len(proposed) == 22 and set(proposed) == expected_targets
    for name, expected in review['source_hashes'].items():
        assert sha(name) == expected, f'Protected input changed: {name}'
    units = {u['unit_id']:u for u in corpus['units']}
    unit_chunks = defaultdict(list)
    for chunk in corpus['chunks']:
        unit_chunks[chunk['unit_id']].append(chunk)
    raw, replacement_normalizations = [], []
    stale_fields = ('reference_audit', 'audited_source_references', 'reference_resolution',
        'reference_scope_confirmation', 'answerability_overlay', 'PDF_literal_sources',
        'effective_expected_behavior')
    for original in originals:
        qid = original['question_id']
        if qid not in proposed:
            raw.append(deepcopy(original))
            continue
        p = proposed[qid]
        q = deepcopy(original)
        for name in stale_fields:
            q.pop(name, None)
        q.update(question=p['question'], category=p['category'], grounding='corpus',
            reference_answer=p['reference_answer'], facets=deepcopy(p['facets']),
            history_evidence=[], source_references=deepcopy(p['source_references']),
            expected_behavior='ตอบจากหลักฐานในหนังสือให้ครบทุกประเด็น: ' + '; '.join(f['description'] for f in p['facets']),
            verification_status='source_checked_after_user_question_approval', human_reviewed=False,
            question_user_approved=True, revision_version=VERSION,
            revised_from_case_hash=digest(original))
        if q.get('conversation_id'):
            q['pattern'] = 'corpus_followup'
        for facet in q['facets']:
            for evidence in facet['evidence']:
                uid = evidence['unit_id']
                new_quotes = []
                for quote in evidence['quotes']:
                    assert quote in units[uid]['text']
                    if any(quote in c['text'] for c in unit_chunks[uid]):
                        new_quotes.append(quote)
                    elif qid == 'n030-t1' and uid == '1664d88f6c3001ca.p0014.3':
                        pieces = [line for line in quote.splitlines() if line.strip() and not re.fullmatch(r'[\s|:\-]+', line)]
                        assert len(pieces)==2 and all(x in units[uid]['text'] for x in pieces)
                        assert all(any(x in c['text'] for c in unit_chunks[uid]) for x in pieces)
                        replacement_normalizations.append({'question_id':qid,'unit_id':uid,
                            'reason':'Drop only the Markdown separator row; retain both complete table rows',
                            'old_quote':quote,'new_quotes':pieces})
                        new_quotes.extend(pieces)
                    else:
                        raise ValueError(f'New reference quote is unreachable in indexed chunks: {qid}/{uid}')
                evidence['quotes'] = list(dict.fromkeys(new_quotes))
        q['reference_audit']={'version':VERSION,'status':'source_checked_for_revised_retrieval',
            'needs_review':False,'human_reviewed':False,'question_user_approved':True,
            'literal_source_quotes_checked':True,'indexed_chunk_visibility_checked':True,
            'note':'Question accepted by user; gold source checks are separate from human answer grading.'}
        raw.append(q)
    old_by_id = {q['question_id']:q for q in originals}
    assert all(q == old_by_id[q['question_id']] for q in raw if q['question_id'] not in proposed)
    assert len([q for q in raw if q['question_id'] not in proposed]) == 178
    assert [q['question_id'] for q in raw] == [q['question_id'] for q in originals]
    for q in raw:
        old = old_by_id[q['question_id']]
        for name in ('question_id','split','conversation_id','turn_index'):
            assert q.get(name) == old.get(name)
    assert Counter(q['split'] for q in raw)=={'dev':30,'test':120,'new50':50}
    assert Counter(q['split'] for q in raw if eligible(q))=={'dev':27,'test':108,'new50':45}
    assert Counter(q['grounding'] for q in raw)['history']==20
    assert not any(q['grounding']=='unanswerable' for q in raw)

    evaluation = deepcopy(raw)
    changes, unresolved = [], []
    for q in evaluation:
        if not eligible(q):
            continue
        for fi, facet in enumerate(q['facets']):
            for ei, evidence in enumerate(facet['evidence']):
                uid = evidence['unit_id']
                texts = [c['text'] for c in unit_chunks[uid]]
                replacements = []
                for quote in evidence['quotes']:
                    if any(quote in text for text in texts):
                        replacements.append(quote)
                        continue
                    if q['question_id'] not in OLD_FORMAT_IDS:
                        unresolved.append({'question_id':q['question_id'],'unit_id':uid,'quote':quote})
                        replacements.append(quote)
                        continue
                    cleaned = strip_separator_lines(quote)
                    if not cleaned.strip():
                        pieces, reason = [], 'Remove a pure Markdown separator quote; every substantive original quote is retained'
                    else:
                        pieces = literal_both_layout_fragments(quote,units[uid]['text'],texts)
                        if pieces is not None:
                            reason = 'Maximal exact source/chunk fragments; every substantive token retained in order; only whitespace/table separator syntax differs'
                        elif q['question_id']=='s018-t1' and uid=='67c26679709c8b65.p0021.1':
                            pieces = cover_split_source_quote(quote,texts)
                            reason = 'Split one paragraph across overlapping indexed chunks; union retains every substantive source character'
                        else:
                            pieces = None
                    if pieces is None:
                        unresolved.append({'question_id':q['question_id'],'unit_id':uid,'quote':quote})
                        replacements.append(quote)
                        continue
                    assert all(piece in units[uid]['text'] and any(piece in text for text in texts) for piece in pieces)
                    changes.append({'question_id':q['question_id'],'facet_index':fi,'evidence_index':ei,
                        'unit_id':uid,'old_quote':quote,'new_quotes':pieces,'reason':reason,
                        'source_unit_preserved':True,'substantive_content_preserved':True,
                        'all_new_quotes_literal_in_raw_source_and_indexed_chunks':True})
                    replacements.extend(pieces)
                evidence['quotes'] = replacements
                assert evidence['quotes'], f'No substantive evidence left: {q["question_id"]}/{uid}'
    assert not unresolved, unresolved
    assert len(changes)==11 and {x['question_id'] for x in changes}==OLD_FORMAT_IDS
    all_quotes = [(q['question_id'], e['unit_id'], quote) for q in evaluation if eligible(q)
        for f in q['facets'] for e in f['evidence'] for quote in e['quotes']]
    assert all(any(quote in c['text'] for c in unit_chunks[uid]) for _,uid,quote in all_quotes)
    assert all(quote in units[uid]['text'] for _,uid,quote in all_quotes)
    for before, after in zip(raw,evaluation):
        assert before['question']==after['question'] and before['reference_answer']==after['reference_answer']
        assert {e['unit_id'] for f in before['facets'] for e in f['evidence']} == {e['unit_id'] for f in after['facets'] for e in f['evidence']}
    case_hashes={before['question_id']:{'execution_case_hash':digest(before),'evaluation_case_hash':digest(after),
        'evaluation_layout_normalized':before!=after} for before,after in zip(raw,evaluation)}
    assert {qid for qid,h in case_hashes.items() if h['evaluation_layout_normalized']} == OLD_FORMAT_IDS
    overlay={'version':VERSION,'applies_only_to_evaluation':True,'raw_questions_unchanged':True,
        'affected_questions':sorted(OLD_FORMAT_IDS),'changes':changes,'unresolved':unresolved,
        'new_n030_separator_normalizations':replacement_normalizations,
        'no_source_units_or_substantive_reference_content_removed':True,'case_hashes':case_hashes}
    snapshot={'version':VERSION,'questions':raw,'question_hash':digest(raw),
        'evaluation_question_hash':digest(evaluation),'evaluation_questions_file':'evaluation_questions.json',
        'review_data_sha256':sha(review_path),'source_effective_questions_sha256':sha(source_path),
        'corpus_sha256':sha(corpus_path),'corpus_hash':corpus['corpus_hash'],
        'replacement_ids':sorted(proposed),'unchanged_raw_cases':178,'replacement_cases':22,
        'counts':{'dev':30,'test':120,'new50':50,'overall':200},
        'retrieval_eligible':{'dev':27,'test':108,'new50':45,'overall':180},
        'history_only':20,'source_hashes':review['source_hashes'],
        'question_user_approved':True,'human_gold_review':False,'answer_grading_requested':False,
        'evaluation_gold_quote_layout_overlay_file':'gold_quote_format_overlay.json',
        'generator_must_not_receive_reference_answers_or_facets':True,
        'strict_and_format_fixed_case_hashes':case_hashes,'evaluation_normalization_question_ids':sorted(OLD_FORMAT_IDS),
        'legacy_group_ids_retained_for_trace_only_recompute_analysis_clusters':True}
    snapshot['dataset_hash']=digest(snapshot)
    verification={'version':VERSION,'raw_cases':200,'unchanged_raw_cases':178,'changed_cases':22,
        'eligible':snapshot['retrieval_eligible'],'history_only':20,
        'old_evaluation_quote_format_issue_questions':sorted(OLD_FORMAT_IDS),
        'old_evaluation_quote_format_issue_occurrences':len(changes),
        'new_quote_normalizations':len(replacement_normalizations),
        'all_evaluation_quote_requirements_visible_in_indexed_chunks':True,
        'all_evaluation_quote_requirements_literal_in_raw_source_units':True,
        'all_question_and_reference_answer_texts_preserved_between_execution_and_evaluation':True,
        'old_source_unit_ids_preserved':True,'unresolved_quote_issues':0,'api_calls':0,
        'source_files_unchanged':all(sha(name)==expected for name,expected in review['source_hashes'].items())}
    return raw,evaluation,overlay,snapshot,verification


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args()
    raw,evaluation,overlay,snapshot,verification=build()
    if not args.validate_only:
        if args.outdir is None:
            parser.error('--outdir is required unless --validate-only')
        directory=args.outdir.resolve()
        if not any(directory.is_relative_to((ROOT/name).resolve()) for name in ('outputs','.tmp')):
            raise ValueError('Output must remain in isolated workspace outputs or .tmp, never live data')
        for name,value in [('questions.json',raw),('evaluation_questions.json',{'version':VERSION,'questions':evaluation,
                'question_hash':digest(evaluation),'execution_question_hash':digest(raw),
                'normalization_question_ids':sorted(OLD_FORMAT_IDS)}),
            ('gold_quote_format_overlay.json',overlay),('snapshot.json',snapshot),
            ('freeze_verification.json',verification)]:
            write_once(directory/name,value)
    print(json.dumps(verification,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
