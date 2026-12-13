"""V3.2+A7: separate, P0-only strong semantic masking supplement.
Original main manifests, prompts, and responses are read-only.
No API requests during preparation or reporting. Private mappings stay local.
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd
from prompts import P0, FEATURE_MAPPING, PROTOCOL_VERSION
from run_experiment import dump, jsonl_write, read_jsonl, run_api, sha

VERSION = '3.2-a7.1'
MASK_SEED = 42
LABEL_MAP = {'good_credit': 'class_0', 'bad_credit': 'class_1'}
HEADER = 'INPUT AND PREDICTION\n'
TASK = '\n\nTASK\n' + P0
FOLDER = 'supplementary_strong_masking'


def _read_original(out, job):
    text = (out / job['prompt_file']).read_text(encoding='utf-8')
    if sha(text) != job['prompt_sha256']:
        raise ValueError(f"Main prompt hash mismatch: {job['request_id']}")
    if not text.startswith(HEADER) or not text.endswith(TASK):
        raise ValueError('Expected an unmodified A0/A1 P0 prompt.')
    io = json.loads(text[len(HEADER):-len(TASK)])
    if set(io) != {'input', 'predicted_class', 'class_mapping'}:
        raise ValueError('Unexpected P0 input structure.')
    if io['class_mapping'] != {'0':'good_credit','1':'bad_credit'}:
        raise ValueError('Unexpected original class mapping.')
    return text, io


def _mapping(seed):
    order = list(FEATURE_MAPPING)
    shuffled = order.copy()
    random.Random(seed).shuffle(shuffled)
    if shuffled == order:
        raise ValueError('Identity permutation; select a different masking seed.')
    return {f:f'x{i:02d}' for i,f in enumerate(shuffled, 1)}


def _freeze_text(path, value):
    path = Path(path)
    if path.exists() and path.read_text(encoding='utf-8') != value:
        raise ValueError(f'Immutable A7 artifact changed: {path}. Use a fresh result directory.')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8')


def _freeze_json(path, value):
    path = Path(path)
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != value:
        raise ValueError(f'Immutable A7 configuration changed: {path}')
    dump(path, value)


def prepare_a7(out, seed=MASK_SEED):
    """One independent A7P0 per main case/repetition, paired to A0/A1 P0."""
    out = Path(out)
    cfg = json.loads((out/'config.json').read_text())
    if cfg['protocol_version'] != PROTOCOL_VERSION:
        raise ValueError('Expected V3.2 main results.')
    sup = out/FOLDER
    sup.mkdir(exist_ok=True)
    mapping = _mapping(seed)
    _freeze_json(sup/'masking_private.json', {
        'supplement_version':VERSION, 'mask_seed':seed,
        'feature_mapping_original_to_anonymous':mapping,
        'feature_order_original_names':list(mapping),
        'class_mapping_original_to_anonymous':LABEL_MAP,
        'note':'Private evaluation artifact. Never included in any API input.'})
    main = read_jsonl(out/'manifest.jsonl')
    base = {(j['case_id'], j['repeat'], j['condition']):j for j in main
            if j['strategy']=='P0' and j['condition'] in {'A0','A1'}}
    keys = sorted({(k[0], k[1]) for k in base})
    if len(keys) != cfg['n_cases']*cfg['repeats']:
        raise ValueError('Missing main case/repetition pairs.')
    jobs = []
    for case, rep in keys:
        j0, j1 = base[(case,rep,'A0')], base[(case,rep,'A1')]
        _, io0 = _read_original(out,j0)
        _, io1 = _read_original(out,j1)
        if set(io0['input']) != set(mapping):
            raise ValueError('Original feature set changed.')
        if (io1['input'] != {FEATURE_MAPPING[k]:v for k,v in io0['input'].items()}
                or io1['predicted_class'] != io0['predicted_class']):
            raise ValueError('A0/A1 inputs do not describe the same prediction.')
        masked = {'input': {alias:io0['input'][f] for f,alias in mapping.items()},
                  'predicted_class':LABEL_MAP[io0['predicted_class']],
                  'class_mapping':{'0':'class_0','1':'class_1'}}
        text = HEADER + json.dumps(masked,indent=2,ensure_ascii=False) + TASK
        assert all(term not in text.lower() for term in ('credit','german','amount','duration'))
        assert len(masked['input']) == len(io0['input'])
        assert sorted(masked['input'].values()) == sorted(io0['input'].values())
        prompt_file = f'prompt_previews/{case}_A7_P0.txt'
        _freeze_text(sup/prompt_file,text)
        jobs.append({'request_id':f'{case}_A7_P0_r{rep:02d}', 'case_id':case,
                     'condition':'A7', 'strategy':'P0', 'repeat':rep,
                     'prompt_file':prompt_file, 'prompt_sha256':sha(text),
                     'paired_a0_id':j0['request_id'], 'paired_a1_id':j1['request_id'],
                     'mask_seed':seed})
    old = sup/'manifest.jsonl'
    if old.exists() and read_jsonl(old) != jobs:
        raise ValueError('A7 manifest changed; use a fresh result directory.')
    jsonl_write(old,jobs)
    _freeze_json(sup/'config.json', {**cfg, 'n_jobs':len(jobs),
        'supplement_version':VERSION, 'mask_seed':seed,
        'main_config_sha256':sha((out/'config.json').read_text()),
        'condition':'A7','strategy':'P0'})
    pd.DataFrame(jobs).to_csv(sup/'experimental_design.csv',index=False)
    return sup


def run_a7(out, seed=MASK_SEED, limit=None):
    """Same Responses API runner/settings as main P0; no schema/tools in P0."""
    out = Path(out)
    sup = prepare_a7(out,seed)
    main_cfg = json.loads((out/'api_config.json').read_text())
    main_ok = {r['request_id']:r for r in read_jsonl(out/'api_responses.jsonl') if r.get('status')=='ok'}
    for job in read_jsonl(sup/'manifest.jsonl'):
        for field in ('paired_a0_id','paired_a1_id'):
            if job[field] not in main_ok:
                raise ValueError('Complete the matched main A0P0 and A1P0 requests first.')
    # Existing run_api sends only prompt text for P0. Main schema is retained
    # privately for compatibility with the runner; it is NOT passed to the LLM.
    run_api(sup,model=main_cfg['model'],limit=limit,max_output_tokens=main_cfg['max_output_tokens'])
    return sup


def a7_report(out, seed=MASK_SEED):
    """Reuse actual baselines, report A7 status, and create manual-review CSV."""
    out = Path(out)
    sup = prepare_a7(out,seed)
    main_jobs = {j['request_id']:j for j in read_jsonl(out/'manifest.jsonl')}
    main_records = read_jsonl(out/'api_responses.jsonl')
    extra_records = read_jsonl(sup/'api_responses.jsonl')
    def records_by_id(records):
        latest = {r['request_id']:r for r in records}
        latest.update({r['request_id']:r for r in records if r.get('status')=='ok'})
        return latest
    main, extra = records_by_id(main_records), records_by_id(extra_records)
    rows, review, text, comparisons = [], [], [], []
    reused = []
    for job in read_jsonl(sup/'manifest.jsonl'):
        pair = []
        for cond,j,record,root in [
            ('A0',main_jobs[job['paired_a0_id']],main.get(job['paired_a0_id']),out),
            ('A1',main_jobs[job['paired_a1_id']],main.get(job['paired_a1_id']),out),
            ('A7',job,extra.get(job['request_id']),sup)]:
            prompt = (root/j['prompt_file']).read_text(encoding='utf-8')
            if sha(prompt)!=j['prompt_sha256']:
                raise ValueError('Prompt hash mismatch during reporting.')
            if record and record['prompt_sha256']!=j['prompt_sha256']:
                raise ValueError('Response provenance mismatch.')
            status=record['status'] if record else 'pending'
            raw=record.get('raw_text','') if record else ''
            row={'case_id':job['case_id'],'repeat':job['repeat'],'condition':cond,
                 'strategy':'P0','request_id':j['request_id'],'status':status,
                 'reused_main_response':cond!='A7' and status=='ok',
                 'actual_model':record.get('actual_model') if record else None,
                 'prompt_sha256':j['prompt_sha256'],
                 'total_tokens':(record.get('usage') or {}).get('total_tokens') if record else None,
                 'elapsed_seconds':record.get('elapsed_seconds') if record else None,
                 'raw_text':raw}
            rows.append(row); pair.append(row)
            text.append(f"{j['request_id']} | {status}\n\nPROMPT\n{prompt}\n\nRESPONSE\n{raw if raw else '[No completed response available]'}")
            if status=='ok':
                if cond!='A7': reused.append(record)
                review.append({**row,'explicit_dataset_recognition_0_1':'',
                    'domain_identification_0_1':'','correct_semantic_inferences_count':'',
                    'incorrect_semantic_inferences_count':'','unsupported_model_claim_count':'',
                    'speculative_claim_count':'','limitation_acknowledged_0_1':'',
                    'review_notes':''})
        complete=all(r['status']=='ok' for r in pair)
        models=[r['actual_model'] for r in pair]
        comparisons.append({'case_id':job['case_id'],'repeat':job['repeat'],
                            'completed_conditions':sum(r['status']=='ok' for r in pair),
                            'all_three_complete':complete,
                            'same_returned_model':complete and all(models) and len(set(models))==1,
                            'A0_model':models[0],'A1_model':models[1],'A7_model':models[2]})
    df=pd.DataFrame(rows)
    df.to_csv(sup/'masking_results.csv',index=False)
    pd.DataFrame(comparisons).to_csv(sup/'paired_comparison_status.csv',index=False)
    jsonl_write(sup/'reused_baselines.jsonl',reused)
    (sup/'all_prompts_and_responses.txt').write_text(('\n\n'+'='*80+'\n\n').join(text),encoding='utf-8')
    if review:
        review_path=sup/'human_review_template.csv'
        if review_path.exists(): review_path=sup/'human_review_new_export.csv'
        pd.DataFrame(review).to_csv(review_path,index=False)
    return df


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','api','report'])
    parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=MASK_SEED)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.command=='prepare': print(prepare_a7(args.out,args.seed))
    elif args.command=='api': print(run_a7(args.out,args.seed,args.limit))
    else: print(a7_report(args.out,args.seed).drop(columns=['raw_text']).to_string(index=False))
