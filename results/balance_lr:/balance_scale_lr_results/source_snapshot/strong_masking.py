"""A7P0 only. Reuses A0/A1 results without additional baseline calls."""
import json,random
from pathlib import Path
import pandas as pd
from prompts import P0,FEATURE_MAPPING
from dataset import LABELS
from run_experiment import read_jsonl,sha,freeze_text,freeze_json,jsonl_write,run_api,load
FOLDER='supplementary_strong_masking'
def prepare_a7(out,seed=42):
    out=Path(out); sup=out/FOLDER; sup.mkdir(exist_ok=True); order=list(FEATURE_MAPPING); random.Random(seed).shuffle(order)
    if order==list(FEATURE_MAPPING): raise ValueError('Identity permutation')
    mapping={f:f'x{i:02d}' for i,f in enumerate(order,1)}; freeze_json(sup/'masking_private.json',dict(seed=seed,feature_mapping=mapping,label_mapping={v:f'class_{k}' for k,v in LABELS.items()})); jobs=[]
    for j in read_jsonl(out/'manifest.jsonl'):
        if j['condition']!='A0' or j['strategy']!='P0': continue
        io=load(out/f"evidence/local/{j['case_id']}_input.json"); masked=dict(input={mapping[f]:io['input'][f] for f in order},predicted_class=next(f'class_{k}' for k,v in LABELS.items() if v==io['predicted_class']),class_mapping={'0':'class_0','1':'class_1'}); prompt='INPUT AND PREDICTION\n'+json.dumps(masked,indent=2)+'\n\nTASK\n'+P0
        path=f"{j['case_id']}_A7_P0.txt"; freeze_text(sup/path,prompt); jobs.append(dict(j,condition='A7',request_id=j['request_id'].replace('_A0_','_A7_'),prompt_file=path,prompt_sha256=sha(prompt)))
    freeze_json(sup/'config.json',dict(load(out/'config.json'),n_jobs=len(jobs))); freeze_text(sup/'manifest.jsonl',''.join(json.dumps(j)+'\n' for j in jobs)); return sup

def run_a7(out,model,limit=None,max_output_tokens=4000):
    return run_api(prepare_a7(out),model,limit,max_output_tokens)

def a7_report(out):
    out=Path(out); sup=prepare_a7(out); main={r['request_id']:r for r in read_jsonl(out/'api_responses.jsonl') if r['status']=='ok'}; extra={r['request_id']:r for r in read_jsonl(sup/'api_responses.jsonl') if r['status']=='ok'}; rows=[]; txt=[]
    for j in read_jsonl(sup/'manifest.jsonl'):
        for c in ('A0','A1','A7'):
            rid=j['request_id'].replace('_A7_',f'_{c}_'); r=(extra if c=='A7' else main).get(rid); prompt=(sup/j['prompt_file']).read_text() if c=='A7' else (out/f"prompt_previews/{j['case_id']}_{c}_P0.txt").read_text(); rows.append(dict(case_id=j['case_id'],repeat=j['repeat'],condition=c,status='ok' if r else 'pending',actual_model=r.get('actual_model') if r else None,response=r['raw_text'] if r else '',domain_speculation=' ',semantic_error_count=' ',limitation_awareness=' ',review_notes=' ')); txt.append(f'{rid}\nPROMPT\n{prompt}\nRESPONSE\n'+(r['raw_text'] if r else '[pending]'))
    df=pd.DataFrame(rows); df.to_csv(sup/'masking_results.csv',index=False); p=sup/'human_review_template.csv'; df.to_csv(p if not p.exists() else sup/'human_review_new_export.csv',index=False); (sup/'all_prompts_and_responses.txt').write_text('\n\n'.join(txt)); return df
