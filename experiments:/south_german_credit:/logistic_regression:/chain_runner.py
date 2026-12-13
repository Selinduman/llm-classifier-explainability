"""Opt-in P4 runner; separate logs from the immutable main P0-P3 experiment."""
import importlib.metadata, json, os, time
from pathlib import Path
import pandas as pd
from jsonschema import validate
from dataset import FEATURES
from prompts import PROTOCOL_VERSION, build_prompt
from run_experiment import read_jsonl, dump, sha, jsonl_write
from chain_prompts import CHAIN_VERSION, CHAIN_CONDITIONS, STAGES, STAGE_SCHEMAS, build_stage


def inputs(out):
    out=Path(out); cfg=json.loads((out/'config.json').read_text())
    if cfg['protocol_version']!=PROTOCOL_VERSION: raise ValueError('Use V3.2 results.')
    arts={'training_code':(out/'evidence/train.py').read_text(), 'inference_code':(out/'evidence/predict.py').read_text(), 'global_evidence':json.loads((out/'evidence/global_evidence.json').read_text())}
    # Do not load ground_truth.json or training statistics in the runner.
    cases=pd.read_csv(out/'selected_cases.csv').set_index('case_id')
    jobs=[]
    for j in read_jsonl(out/'manifest.jsonl'):
        if j['condition'] not in CHAIN_CONDITIONS or j['strategy']!='P3': continue
        r=cases.loc[j['case_id']]; raw={f:int(r[f]) for f in FEATURES}
        io={'input':raw,'predicted_class':r['prediction'],'class_mapping':{'0':'good_credit','1':'bad_credit'}}
        f=cfg['counterfactual_feature']; iv={'feature_id':f,'original_value':raw[f],'modified_value':cfg['counterfactual_value']}
        # Prove the same external evidence and intervention as the matching P3.
        original=(out/j['prompt_file']).read_text()
        if sha(original)!=j['prompt_sha256'] or original!=build_prompt(j['condition'],'P3',io,arts,iv):
            raise ValueError('P3 manifest/evidence mismatch')
        job={**j,'strategy':'P4','request_id':j['request_id'].replace('_P3_','_P4_'),'paired_p3_id':j['request_id']}
        jobs.append((job,io,iv))
    return cfg,arts,jobs


def prepare_chain(out):
    out=Path(out); cfg,arts,jobs=inputs(out); dest=out/'chained_experiment'; dest.mkdir(exist_ok=True)
    plan=[]
    for j,io,iv in jobs:
        for stage,name in enumerate(STAGES,1):
            plan.append({k:j[k] for k in ('request_id','case_id','condition','repeat','paired_p3_id')}|{'stage':stage,'stage_name':name,'stage_id':f"{j['request_id']}_s{stage}",'depends_on':f"{j['request_id']}_s{stage-1}" if stage>1 else None})
    jsonl_write(dest/'chain_manifest.jsonl',plan); pd.DataFrame(plan).to_csv(dest/'chain_design.csv',index=False)
    # Stage 1 is previewable; later stages require real earlier outputs.
    if jobs:
        j,io,iv=jobs[0]; (dest/'stage_1_preview.txt').write_text(build_stage(1,io,arts,iv,[]),encoding='utf-8')
    return dest


def _execute(out,api_cfg,call,limit=None,allow_synthetic=False):
    out=Path(out); cfg,arts,jobs=inputs(out)
    if cfg['dataset'].startswith('SYNTHETIC') and not allow_synthetic: raise ValueError('Synthetic data cannot be used for real API results')
    dest=prepare_chain(out); cp=dest/'chain_api_config.json'
    frozen={**api_cfg,'chain_version':CHAIN_VERSION,'protocol_version':PROTOCOL_VERSION,'conditions':list(CHAIN_CONDITIONS),'stage_schemas':{str(k):v for k,v in STAGE_SCHEMAS.items()},'main_config_sha256':sha((out/'config.json').read_text())}
    if cp.exists() and json.loads(cp.read_text())!=frozen: raise ValueError('Chain configuration changed; use a new result directory.')
    dump(cp,frozen)
    log=dest/'chain_responses.jsonl'; done={r['stage_id']:r for r in read_jsonl(log) if r.get('status')=='ok'}
    count=0
    for job,io,iv in jobs:
        previous=[]; previous_ids=[]
        for stage,name in enumerate(STAGES,1):
            sid=f"{job['request_id']}_s{stage}"; text=build_stage(stage,io,arts,iv,previous)
            digest=sha(text); p=dest/'prompts'/f'{sid}.txt'; p.parent.mkdir(exist_ok=True)
            if p.exists() and p.read_text()!=text: raise ValueError(f'Prompt changed for {sid}; do not overwrite chain history.')
            p.write_text(text,encoding='utf-8')
            if sid in done:
                row=done[sid]
                if row['prompt_sha256']!=digest or row['upstream_response_ids']!=previous_ids: raise ValueError('Stored chain provenance mismatch')
                validate(json.loads(row['raw_text']),STAGE_SCHEMAS[stage])
            else:
                if limit is not None and count>=limit: return dest
                row={k:job[k] for k in ('request_id','case_id','condition','strategy','repeat','paired_p3_id')}
                row.update(stage=stage,stage_name=name,stage_id=sid,prompt_file=str(p.relative_to(dest)),prompt_sha256=digest,upstream_response_ids=list(previous_ids),requested_model=api_cfg['model'])
                t=time.monotonic(); count+=1
                try:
                    response=call(text,STAGE_SCHEMAS[stage],stage)
                    row.update(response)
                    if row.get('response_status')!='completed' or not row.get('raw_text'): raise ValueError('Incomplete or refused response')
                    parsed=json.loads(row['raw_text']); validate(parsed,STAGE_SCHEMAS[stage]); row.update(parsed=parsed,status='ok')
                except Exception as exc:
                    row.update(status='error',error_type=type(exc).__name__,error=str(exc))
                row['elapsed_seconds']=round(time.monotonic()-t,3)
                with log.open('a',encoding='utf-8') as fp: fp.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
                print(sid,row['status'],flush=True)
                if row.get('error_type') in {'AuthenticationError','PermissionDeniedError','NotFoundError','BadRequestError'}: raise RuntimeError('API configuration error; see chain_responses.jsonl')
                if row['status']!='ok': break # stop this chain, never inject a corrected/reference answer
                done[sid]=row
            previous.append(row['raw_text']); previous_ids.append(row['response_id'])
    return dest


def run_chain(out,model=None,max_output_tokens=None,limit=None):
    """Requires the main API config to keep P3/P4 requested model/settings aligned.
    limit counts new stage requests, not chains. Completed stages are reused exactly.
    """
    from openai import OpenAI
    out=Path(out); main=json.loads((out/'api_config.json').read_text())
    model=model or main['model']; budget=max_output_tokens or main['max_output_tokens']
    if model!=main['model'] or budget!=main['max_output_tokens']: raise ValueError('Keep model and per-call budget identical to P3 for this pilot.')
    if not os.getenv('OPENAI_API_KEY'): raise RuntimeError('Set OPENAI_API_KEY first.')
    client=OpenAI(timeout=120,max_retries=2)
    api_cfg={'model':model,'max_output_tokens':budget,'store':False,'tools':[],'reasoning_effort':'provider_default','temperature':'provider_default','openai_sdk':importlib.metadata.version('openai')}
    def call(text,schema,stage):
        r=client.responses.create(model=model,input=text,store=False,max_output_tokens=budget,text={'format':{'type':'json_schema','name':f'chain_stage_{stage}','strict':True,'schema':schema}})
        return {'raw_text':r.output_text or '', 'response_status':r.status,'response_id':r.id,'actual_model':r.model,'usage':r.usage.model_dump() if r.usage else None,'raw_response':r.model_dump(mode='json')}
    return _execute(out,api_cfg,call,limit=limit)
