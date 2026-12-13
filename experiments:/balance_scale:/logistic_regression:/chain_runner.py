"""Resumable B3P4 sequential experiment. No corrected ground truth is fed back."""
from pathlib import Path
from run_experiment import load,read_jsonl,freeze_text,freeze_json,sha,request,api_config
from chain_prompts import build_stage,STAGE_SCHEMAS
FOLDER='chained_experiment'
def prepare_chain(out):
    out=Path(out); dest=out/FOLDER; dest.mkdir(exist_ok=True); jobs=[]
    for j in read_jsonl(out/'manifest.jsonl'):
        if j['condition']=='B3' and j['strategy']=='P3':
            rid=j['request_id'].replace('_P3_','_P4_')
            for s in range(1,5): jobs.append(dict(request_id=rid,stage_id=f'{rid}_s{s}',case_id=j['case_id'],condition='B3',strategy='P4',repeat=j['repeat'],stage=s,paired_p3_id=j['request_id']))
    import json
    freeze_text(dest/'chain_manifest.jsonl',''.join(json.dumps(j)+'\n' for j in jobs)); freeze_json(dest/'stage_schemas.json',STAGE_SCHEMAS); return dest

def run_chain(out,model,limit=None,max_output_tokens=8000):
    from openai import OpenAI
    out=Path(out); dest=prepare_chain(out); api_config(dest,model,max_output_tokens,'chain_api_config.json'); log=dest/'chain_responses.jsonl'; ok={r['stage_id']:r for r in read_jsonl(log) if r['status']=='ok'}; client=OpenAI(timeout=120,max_retries=2); count=0
    artifacts={'training_code':(out/'source_snapshot/train.py').read_text(),'inference_code':(out/'source_snapshot/predict.py').read_text(),'global_evidence':load(out/'evidence/global_evidence.json')}
    for j in read_jsonl(dest/'chain_manifest.jsonl'):
        if j['stage_id'] in ok: continue
        if limit is not None and count>=limit: break
        previous=[ok.get(f"{j['request_id']}_s{i}") for i in range(1,j['stage'])]
        if not all(previous): continue
        cid=j['case_id']; io=load(out/f'evidence/local/{cid}_input.json'); intervention=load(out/f'evidence/local/{cid}_intervention.json'); text=build_stage(j['stage'],io,artifacts,intervention,[r['raw_text'] for r in previous]); path=f"prompts/{j['stage_id']}.txt"; freeze_text(dest/path,text); job=dict(j,prompt_file=path,prompt_sha256=sha(text)); r=request(client,job,text,STAGE_SCHEMAS[j['stage']],model,max_output_tokens,log); count+=1
        if r['status']=='ok': ok[j['stage_id']]=r
    return dest
