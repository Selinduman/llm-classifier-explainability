"""Prepare paired experiments and execute immutable, independently logged API requests."""
import argparse, hashlib, json, os, random, time, platform, importlib.metadata
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from dataset import FEATURES,LABELS,binary,original,physical_label,feature_dictionary,SOURCE
from train import train
from predict import predict
from evidence import LogisticRegressionAdapter,XGBoostAdapter
from prompts import CONDITIONS,PROMPTS,PROTOCOL_VERSION,ANSWER_SCHEMA,build_prompt,P0,FEATURE_MAPPING
from training_statistics import feature_distribution_statistics,feature_target_statistics,observed_group_reference
from model_settings import CLASSIFIER
ROOT=Path(__file__).resolve().parent
GLOBAL={'B1','B3','C2'}; LOCAL={'B2','C3'}; MODEL=GLOBAL|LOCAL; ALGORITHM=MODEL|{'A3','A4'}

def sha(s): return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()
def dump(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def read_jsonl(p): return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()] if Path(p).exists() else []
def jsonl_write(p,rows): Path(p).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8')
def append(p,r):
    with Path(p).open('a',encoding='utf-8') as f: f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,default=str)+'\n')
def freeze_text(path,text):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_text(encoding='utf-8')!=text: raise ValueError(f'Artifact changed: {p}; choose a fresh directory')
    p.write_text(text,encoding='utf-8')
def freeze_json(p,v): freeze_text(p,json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False))

def split_data(seed):
    df=binary(); ids_train,ids_test=train_test_split(df.row_id.to_numpy(),test_size=.3,random_state=seed,stratify=df.target)
    df=df.set_index('row_id',drop=False); return df.loc[ids_train].copy(),df.loc[ids_test].copy()

def choose_cases(test,n,seed):
    # Model-independent selection: a physical-label-changing, in-domain intervention exists.
    candidates=[]
    for _,r in test.sort_index().iterrows():
        raw={f:int(r[f]) for f in FEATURES}
        alternatives=[]
        for v in range(1,6):
            changed={**raw,'left_weight':v}; label=physical_label(changed)
            if label!='B' and label!=r.original_label: alternatives.append(v)
        if alternatives:
            v=min(alternatives,key=lambda a:(abs(a-raw['left_weight']),a)); candidates.append((int(r.row_id),v))
    random.Random(seed).shuffle(candidates)
    if not 1<=n<=len(candidates): raise ValueError(f'n_cases must be 1..{len(candidates)}')
    return candidates[:n]

def ab_for(condition,g,cf):
    original_available=condition in MODEL
    # LR local package has no coefficient/scaler. XGB local can verify unchanged paths only.
    local_cf=CLASSIFIER=='xgboost' and cf.get('all_paths_unchanged',False)
    return dict(q1=condition in ALGORITHM,q2=original_available,q3=original_available,q4=True,q5=True,q6a=original_available,q6b=condition in GLOBAL or (condition in LOCAL and local_cf),q7=original_available,q8=original_available)

def prepare(out,n_cases=1,repeats=1,seed=42):
    out=Path(out); settings=dict(protocol_version=PROTOCOL_VERSION,classifier=CLASSIFIER,n_cases=n_cases,repeats=repeats,seed=seed)
    if repeats<1: raise ValueError('repeats must be positive')
    if out.exists() and any(out.iterdir()):
        cfg=load(out/'config.json')
        if any(cfg.get(k)!=v for k,v in settings.items()): raise ValueError('Existing configuration differs; use a new OUT directory')
        for j in read_jsonl(out/'manifest.jsonl'): assert sha((out/j['prompt_file']).read_text())==j['prompt_sha256']
        for name,digest in cfg['source_sha256'].items(): assert sha((ROOT/name).read_bytes())==digest, f'Source changed: {name}'
        print('Reusing frozen experiment:',out); return out
    out.mkdir(parents=True,exist_ok=True); (out/'evidence/local').mkdir(parents=True); (out/'prompt_previews').mkdir(); (out/'source_snapshot').mkdir()
    tr,te=split_data(seed); tr.to_csv(out/'train_rows.csv',index=False); te.to_csv(out/'test_rows.csv',index=False); binary().to_csv(out/'balance_binary.csv',index=False)
    Xtr=tr[FEATURES]; ytr=tr.target; Xte=te[FEATURES]; yte=te.target
    model=train(Xtr,ytr,out/'model.joblib'); adapter=(LogisticRegressionAdapter if CLASSIFIER=='logistic_regression' else XGBoostAdapter)(model)
    if CLASSIFIER=='xgboost': model.save_model(out/'model.json')
    pred,prob=predict(model,Xte); perf=dict(n_train=len(tr),n_test=len(te),test_accuracy=float(accuracy_score(yte,pred)),balanced_accuracy=float(balanced_accuracy_score(yte,pred)),roc_auc=float(roc_auc_score(yte,prob)),confusion_matrix=confusion_matrix(yte,pred,labels=[0,1]).tolist())
    dump(out/'classifier_metrics.json',perf)
    # Verify the serialized evidence against the actual classifier on all held-out rows.
    for i in Xte.index: adapter.ground_truth(Xte.loc[[i]])
    pd.DataFrame(dict(row_id=te.row_id.to_numpy(),true_class=yte.map(LABELS).to_numpy(),prediction=[LABELS[int(i)] for i in pred],class_1_probability=prob)).to_csv(out/'test_predictions.csv',index=False)
    G=adapter.global_evidence(); F=feature_dictionary(); D1=feature_distribution_statistics(Xtr); D2=feature_target_statistics(Xtr,ytr,D1)
    artifacts={'training_code':(ROOT/'train.py').read_text(),'inference_code':(ROOT/'predict.py').read_text(),'global_evidence':G,'feature_dictionary':F,'training_feature_distributions':D1,'training_feature_target_statistics':D2}
    for k in ('global_evidence','feature_dictionary','training_feature_distributions','training_feature_target_statistics'): dump(out/f'evidence/{k}.json',artifacts[k])
    source_hash={p.name:sha(p.read_bytes()) for p in ROOT.glob('*.py')}
    for name in source_hash: (out/'source_snapshot'/name).write_bytes((ROOT/name).read_bytes())
    cases=[]; gt={}; answers={}; jobs=[]; stats=[]; terms=[]; paths=[]; contributions=[]; cf_rows=[]
    for idx,(rid,new) in enumerate(choose_cases(te,n_cases,seed),1):
        cid=f'case_{idx:03d}'; row=te.loc[rid]; raw={f:int(row[f]) for f in FEATURES}; X=pd.DataFrame([raw],columns=FEATURES); changed={**raw,'left_weight':new}; Xnew=pd.DataFrame([changed],columns=FEATURES)
        g=adapter.ground_truth(X); cf=adapter.ground_truth(Xnew); intervention=dict(feature_id='left_weight',original_value=raw['left_weight'],modified_value=new)
        cf.update(intervention,prediction_changed=cf['prediction']!=g['prediction'],physical_label=physical_label(changed))
        if CLASSIFIER=='xgboost': cf['all_paths_unchanged']=all(a['leaf_id']==b['leaf_id'] for a,b in zip(g['tree_paths'],cf['tree_paths']))
        g['counterfactual']=cf; g['physical_label']=str(row.original_label); g['row_id']=rid; gt[cid]=g; answers[cid]={c:ab_for(c,g,cf) for c in CONDITIONS}
        cases.append(dict(case_id=cid,row_id=rid,**raw,true_class=LABELS[int(row.target)],prediction=g['prediction'],class_1_probability=g['probability'],decision_score=g['decision_score'],modified_left_weight=new,modified_true_class={'L':'left','R':'right'}[physical_label(changed)],modified_prediction=cf['prediction'],modified_probability=cf['probability']))
        cf_rows.append(dict(case_id=cid,**intervention,prediction=cf['prediction'],prediction_changed=cf['prediction_changed'],decision_score=cf['decision_score'],probability=cf['probability'],physical_label=cf['physical_label']))
        stats.extend(dict(case_id=cid,**r) for r in observed_group_reference(raw,D1,D2))
        if CLASSIFIER=='logistic_regression':
            contributions.extend(dict(case_id=cid,feature_id=f,contribution=v) for f,v in g['feature_contributions'].items()); terms.extend(dict(case_id=cid,**t) for t in g['term_contributions'])
        else: paths.extend(dict(case_id=cid,tree_id=t['tree_id'],leaf_id=t['leaf_id'],leaf_score=t['leaf_score'],path=json.dumps(t['path'])) for t in g['tree_paths'])
        L=adapter.local_evidence(X); dump(out/f'evidence/local/{cid}.json',L); a={**artifacts,'local_evidence':L}; io=dict(input=raw,predicted_class=g['prediction'],class_mapping={str(k):v for k,v in LABELS.items()})
        dump(out/f'evidence/local/{cid}_input.json',io); dump(out/f'evidence/local/{cid}_intervention.json',intervention)
        for c in CONDITIONS:
            for p in PROMPTS:
                text=build_prompt(c,p,io,a,intervention); path=f'prompt_previews/{cid}_{c}_{p}.txt'; freeze_text(out/path,text)
                for rep in range(1,repeats+1): jobs.append(dict(request_id=f'{cid}_{c}_{p}_r{rep:02d}',case_id=cid,condition=c,strategy=p,repeat=rep,prompt_file=path,prompt_sha256=sha(text)))
    pd.DataFrame(cases).to_csv(out/'selected_cases.csv',index=False); pd.DataFrame(cf_rows).to_csv(out/'counterfactual_ground_truth.csv',index=False); pd.DataFrame(stats).to_csv(out/'training_statistics_case_reference.csv',index=False)
    if contributions: pd.DataFrame(contributions).to_csv(out/'ground_truth_contributions.csv',index=False); pd.DataFrame(terms).to_csv(out/'ground_truth_terms.csv',index=False); pd.DataFrame(G['payload']['terms']).to_csv(out/'fitted_coefficients.csv',index=False)
    if paths: pd.DataFrame(paths).to_csv(out/'ground_truth_tree_paths.csv',index=False)
    dump(out/'ground_truth.json',gt); dump(out/'answerability.json',answers); pd.DataFrame(jobs).to_csv(out/'experimental_design.csv',index=False); random.Random(seed).shuffle(jobs); jsonl_write(out/'manifest.jsonl',jobs)
    packages=['numpy','pandas','scikit-learn','joblib']+(['xgboost'] if CLASSIFIER=='xgboost' else [])
    dump(out/'config.json',{**settings,'dataset':'UCI Balance Scale rule reconstruction (576 nonbalanced rows)','source':SOURCE,'data_sha256':sha((out/'balance_binary.csv').read_bytes()),'training_rows_sha256':sha((out/'train_rows.csv').read_bytes()),'test_rows_sha256':sha((out/'test_rows.csv').read_bytes()),'model_sha256':sha((out/'model.joblib').read_bytes()),'source_sha256':source_hash,'python':platform.python_version(),'versions':{p:importlib.metadata.version(p) for p in packages},'n_jobs':len(jobs),'answer_schema':ANSWER_SCHEMA,'selection_rule':'Seeded test rows having a valid left_weight intervention that flips physical label; nearest value, smaller on tie; independent of fitted predictions'})
    print(f'Prepared {len(jobs)} independent requests. No API calls.'); print(perf); print(pd.DataFrame(cases).to_string(index=False)); return out

def api_config(out,model,max_output_tokens,filename='api_config.json'):
    cfg=dict(model=model,max_output_tokens=max_output_tokens,store=False,openai_sdk=importlib.metadata.version('openai'),temperature='provider_default',reasoning_effort='provider_default',tools=[])
    freeze_json(Path(out)/filename,cfg); return cfg

def request(client,job,text,schema,model,max_output_tokens,log):
    assert sha(text)==job['prompt_sha256']; kw=dict(model=model,input=text,store=False,max_output_tokens=max_output_tokens)
    if schema is not None: kw['text']=dict(format=dict(type='json_schema',name='classifier_explanation',strict=True,schema=schema))
    row=dict(job,requested_model=model); start=time.monotonic(); resp=None
    try:
        resp=client.responses.create(**kw); raw=resp.output_text or ''; parsed=None
        row.update(raw_text=raw,actual_model=resp.model,response_id=resp.id,usage=resp.usage.model_dump() if resp.usage else None,response_status=resp.status,raw_response=resp.model_dump(mode='json'))
        if schema is not None and raw:
            from jsonschema import validate
            parsed=json.loads(raw); validate(parsed,schema)
        row.update(parsed=parsed,status='ok' if resp.status=='completed' and raw and (schema is None or isinstance(parsed,dict)) else 'incomplete_or_refused')
    except Exception as e: row.update(status='error',error_type=type(e).__name__,error=str(e),raw_text=row.get('raw_text',''))
    row['elapsed_seconds']=round(time.monotonic()-start,3); append(log,row); print(job['request_id'],row['status'],flush=True)
    if row.get('error_type') in {'AuthenticationError','PermissionDeniedError','NotFoundError','BadRequestError'}: raise RuntimeError('API configuration error; see response log.')
    return row

def run_api(out,model,limit=None,max_output_tokens=4000):
    from openai import OpenAI
    out=Path(out); cfg=load(out/'config.json'); assert cfg['answer_schema']==ANSWER_SCHEMA; api_config(out,model,max_output_tokens); dest=out/'api_responses.jsonl'; done={r['request_id'] for r in read_jsonl(dest) if r['status']=='ok'}; jobs=[r for r in read_jsonl(out/'manifest.jsonl') if r['request_id'] not in done]; client=OpenAI(timeout=120,max_retries=2)
    for j in jobs[:limit]: request(client,j,(out/j['prompt_file']).read_text(),None if j['strategy']=='P0' else ANSWER_SCHEMA,model,max_output_tokens,dest)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results/pilot'); p.add_argument('--n-cases',type=int,default=1); p.add_argument('--repeats',type=int,default=1); p.add_argument('--seed',type=int,default=42); p.add_argument('--model'); p.add_argument('--limit',type=int); a=p.parse_args(); prepare(a.out,a.n_cases,a.repeats,a.seed)
    if a.model: run_api(a.out,a.model,a.limit)
