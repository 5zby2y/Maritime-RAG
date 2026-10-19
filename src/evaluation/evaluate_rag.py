"""Real-query Top-5 retrieval and DeepSeek answer evaluation, resumable.

python src/run.py evaluate --answers
The gold answers are never sent to the answering model. Term checks are only
preliminary checks; inspect saved claims/quotes for semantic correctness.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime


import argparse
import json
import re
from time import perf_counter

from database import PROJECT_ROOT, DatabaseConfig
from search import SearchEngine
from answer_generator import AnswerGenerator
from deepseek_client import DeepSeekClient, DeepSeekConfig, GENERATION_VERSION
from rag_retrieval import retrieve_evidence
from embeddings import _atomic_json


def evidence_hit(gold, result):
    return (result['source_file'] == gold['source_file'] and
            bool(set(result['pages']) & set(gold['pages'])) and
            (result['chunk_id'] == gold['chunk_id'] or
             ' '.join(gold['quote'].split()) in ' '.join(('\n'.join(result['section_path'])+'\n'+result['text']).split())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, default=PROJECT_ROOT/'data/evaluation/questions.json')
    parser.add_argument('--report', type=Path, default=PROJECT_ROOT/'data/evaluation/rag_report.json')
    parser.add_argument('--answers', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--strategy', choices=('hybrid','dense','lexical'), default='hybrid',
                        help='主评测检索策略；默认 hybrid')
    parser.add_argument('--multi-query', action='store_true', help='对显式跨文档比较拆解查询；需要 --answers')
    args = parser.parse_args()
    if args.multi_query and not args.answers:
        parser.error('--multi-query 需要 --answers')
    cases = json.loads(args.questions.read_text(encoding='utf-8'))['cases']
    client = DeepSeekClient(DeepSeekConfig.load(model=args.model)) if args.answers else None
    previous = json.loads(args.report.read_text(encoding='utf-8')) if args.report.is_file() else {}
    with DatabaseConfig.load().connect() as conn:
        with conn.cursor() as cur:
            cur.execute('SET TRANSACTION READ ONLY')
            cur.execute("SELECT run_id FROM maritime_rag.embedding_runs WHERE is_current AND status='ready'")
            current = cur.fetchone()
    if not current:
        raise RuntimeError('当前没有 ready 批次')
    run_id = current[0]
    existing = {r['id']:r for r in previous.get('cases', [])} if previous.get('run_id') == run_id else {}
    report = {'run_id':run_id, 'top_k':5, 'strategy':args.strategy, 'questions_file':str(args.questions), 'cases':[],
              'evaluation_note':'关键词检查与逐字引用校验不能证明语义正确；保留全文供人工复核。'}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with SearchEngine(device='cpu') as engine:
        generator = AnswerGenerator(engine=engine, client=client)
        for case in cases:
            start = perf_counter()
            record = existing.get(case['id'], {})
            if record.get('question') != case['question']:
                record = {}
            retrieval = engine.search(case['question'], top_k=5, strategy=args.strategy)
            dense = retrieval if args.strategy == 'dense' else engine.search(case['question'], top_k=5, strategy='dense')
            if args.multi_query:
                retrieval = retrieve_evidence(engine, case['question'], client, baseline=retrieval,
                                              top_k=5, strategy=args.strategy)
            if retrieval['run_id'] != run_id:
                raise RuntimeError('评测过程中当前入库批次改变，请重新运行评测')
            hits = [any(evidence_hit(gold, r) for r in retrieval['results']) for gold in case['gold_evidence']]
            record = {'id':case['id'], 'question':case['question'], 'kind':case['kind'],
                      'gold_evidence':case['gold_evidence'], 'expected_answer':case['expected_answer'],
                      'expected_status':case['expected_status'], 'evidence_hits':hits,
                      'all_evidence_recalled':bool(hits) and all(hits), 'retrieval':retrieval,
                      'dense_retrieval':dense, 'dense_evidence_hits':[any(evidence_hit(g,r) for r in dense['results']) for g in case['gold_evidence']],
                      **{k:v for k,v in record.items() if k in ('generation', 'generation_model_requested', 'generation_version', 'generation_chunk_ids')}}
            if args.answers:
                chunk_ids = [r['chunk_id'] for r in retrieval['results']]
                if not record.get('generation') or record.get('generation_model_requested') != client.config.model or record.get('generation_version') != GENERATION_VERSION or record.get('generation_chunk_ids') != chunk_ids or record['generation'].get('status') in ('invalid','error'):
                    try:
                        record['generation'] = generator.answer(case['question'], retrieval=retrieval)
                    except RuntimeError as exc:
                        record['generation'] = {'status':'error', 'error':str(exc)}
                    record['generation_model_requested'] = client.config.model
                    record['generation_version'] = GENERATION_VERSION
                    record['generation_chunk_ids'] = chunk_ids
                answer = record['generation']
                record['citation_validation_passed'] = answer.get('validation') == 'passed'
                record['status_matches_expected'] = answer['status'] == case['expected_status']
                record['answer_term_checks'] = [bool(re.search(term, answer.get('answer',''))) for term in case['required_terms']]
                cited = answer.get('citations', [])
                record['gold_sources_cited'] = [any(evidence_hit(gold, {**item, 'section_path':[]}) for item in cited) for gold in case['gold_evidence']]
            record['evaluation_seconds'] = round(perf_counter()-start, 3)
            report['cases'].append(record)
            positives = [r for r in report['cases'] if r['expected_status']=='answered']
            scored = [r for r in report['cases'] if r['gold_evidence']]
            generated = [r for r in report['cases'] if 'generation' in r]
            report['summary'] = {'completed':len(report['cases']), 'total':len(cases),
                'answerable_cases':len(positives),
                'answerable_all_evidence_recall_at_5':sum(r['all_evidence_recalled'] for r in positives)/len(positives) if positives else None,
                'all_known_evidence_recall_at_5':sum(sum(r['evidence_hits']) for r in scored)/sum(len(r['evidence_hits']) for r in scored) if scored else None,
                'generated':len(generated), 'api_errors':sum(r['generation']['status']=='error' for r in generated),
                'citation_checks_passed':sum(r.get('citation_validation_passed', False) for r in generated),
                'status_checks_passed':sum(r.get('status_matches_expected', False) for r in generated),
                'preliminary_answer_checks_passed':sum(r.get('citation_validation_passed',False) and r.get('status_matches_expected',False) and
                    (r['expected_status']=='insufficient' or (all(r['answer_term_checks']) and all(r['gold_sources_cited']))) for r in generated)}
            _atomic_json(args.report, report)
            print(f"{case['id']} {len(report['cases'])}/{len(cases)} evidence={hits} answer={record.get('generation',{}).get('status','not_run')}", flush=True)
    print(json.dumps(report['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
