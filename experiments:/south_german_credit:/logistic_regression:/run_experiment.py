"""Prepare immutable prompt manifest, then optionally call the API. No API in prepare."""
import argparse, csv, hashlib, importlib.metadata, json, os, platform, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from dataset import load_sgc, synthetic_fixture, feature_evidence, FEATURES, DOI
from training_statistics import feature_distribution_statistics, feature_target_statistics, observed_group_reference
from train import train
from predict import predict, load_model, LABELS
from evidence import LogisticRegressionAdapter, SerializedLogisticRegressionAdapter
from prompts import CONDITIONS, PROMPTS, build_prompt, ANSWER_SCHEMA, PROTOCOL_VERSION, FEATURE_MAPPING, grounded_free_text

HERE=Path(__file__).resolve().parent

def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def jsonl_write(path,rows):
    with Path(path).open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def read_jsonl(path):
    p=Path(path)
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()] if p.exists() else []

def sha(s): return hashlib.sha256(s.encode()).hexdigest()

def prepare(out='results/pilot_v3_2',data=None,n_cases=5,repeats=1,seed=42,synthetic=False, counterfactual_feature="amount", counterfactual_value=16000, v2_dir=None):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Use a fresh output directory: {out}')
    if n_cases<1 or repeats<1: raise ValueError('n_cases and repeats must be positive')
    out.mkdir(parents=True,exist_ok=True)
    model_path=out/'model.joblib'
    if v2_dir is not None:
        if synthetic: raise ValueError('Cannot reuse V2 in synthetic mode')
        import shutil
        v2=Path(v2_dir); prior=json.loads((v2/'config.json').read_text())
        if prior['protocol_version']!='2.0' or prior['dataset'].startswith('SYNTHETIC'): raise ValueError('Expected real V2 result directory')
        if hashlib.sha256((v2/'model.joblib').read_bytes()).hexdigest()!=prior['model_sha256']: raise ValueError('V2 model hash mismatch')
        # D1/D2 require actual training data; the old archive only contains row indices.
        X,y=load_sgc(data)
        data_hash=sha(X.to_csv(index=False)+y.to_csv(index=False))
        if data_hash!=prior['data_sha256']:
            raise ValueError('Raw data hash differs from V2; cannot attach statistics from a different dataset/order.')
        idx_train=pd.read_csv(v2/'train_rows.csv')['source_row'].to_numpy(dtype=int)
        idx_test=pd.read_csv(v2/'test_predictions.csv')['source_row'].to_numpy(dtype=int)
        if len(idx_train)!=700 or len(idx_test)!=300 or sorted(np.r_[idx_train,idx_test].tolist())!=list(range(len(X))):
            raise ValueError('V2 train/test row indices are not a valid partition.')
        expected_train,expected_test=train_test_split(np.arange(len(X)),test_size=.30,random_state=prior['seed'],stratify=y)
        if not np.array_equal(idx_train,expected_train) or not np.array_equal(idx_test,expected_test):
            raise ValueError('Archived split differs from V2 split recipe; investigate before proceeding.')
        Xtr,ytr=X.iloc[idx_train],y.iloc[idx_train]
        old_cases=pd.read_csv(v2/'selected_cases.csv'); old_gt=json.loads((v2/'ground_truth.json').read_text())
        if n_cases>len(old_cases): raise ValueError('V2 archive contains fewer selected cases; use fresh training for more cases')
        # Replay the frozen mathematical model, without deserializing a version-dependent pickle.
        shutil.copy2(v2/'model.joblib',model_path)
        adapter=SerializedLogisticRegressionAdapter(json.loads((v2/'evidence/global_evidence.json').read_text()))
        for name in ['model_performance.json','train_rows.csv','test_predictions.csv']:
            shutil.copy2(v2/name,out/name)
        perf=json.loads((out/'model_performance.json').read_text()); data_hash=prior['data_sha256']
        selected_cases=[]
        for _,r in old_cases.iloc[:n_cases].iterrows():
            x=pd.DataFrame([{f:int(r[f]) for f in FEATURES}],columns=FEATURES); g=adapter.ground_truth(x); ref=old_gt[r['case_id']]
            source_row=int(r['source_row'])
            if source_row not in idx_test or not np.array_equal(x.iloc[0].to_numpy(),X.iloc[source_row].to_numpy()) or int(r['true_label'])!=int(y.iloc[source_row]):
                raise ValueError('Archived selected case does not match verified source data.')
            np.testing.assert_allclose(g['decision_score'],ref['decision_score'],atol=1e-10,rtol=0)
            np.testing.assert_allclose([g['feature_contributions'][f] for f in FEATURES],[ref['feature_contributions'][f] for f in FEATURES],atol=1e-10,rtol=0)
            np.testing.assert_allclose(g['bad_credit_probability'],ref['bad_credit_probability'],atol=1e-10,rtol=0)
            np.testing.assert_allclose([t['contribution'] for t in g['term_contributions']],[t['contribution'] for t in ref['term_contributions']],atol=1e-10,rtol=0)
            assert g['prediction']==ref['prediction']
            selected_cases.append((x,int(r['source_row']),int(r['true_label'])))
        code={'training_code':(v2/'evidence/train.py').read_text(),'inference_code':(v2/'evidence/predict.py').read_text()}
    else:
        X,y=synthetic_fixture() if synthetic else load_sgc(data)
        idx_train,idx_test=train_test_split(np.arange(len(X)),test_size=.30,random_state=seed,stratify=y)
        Xtr,Xte=X.iloc[idx_train],X.iloc[idx_test]; ytr,yte=y.iloc[idx_train],y.iloc[idx_test]
        model_path=out/'model.joblib'; train(Xtr,ytr,model_path); model=load_model(model_path)
        yp,pp=predict(model,Xte); adapter=LogisticRegressionAdapter(model)
        perf={'train_n':len(Xtr),'test_n':len(Xte),'train_class_counts':ytr.value_counts().to_dict(),
              'test_class_counts':yte.value_counts().to_dict(),'accuracy':accuracy_score(yte,yp),
              'balanced_accuracy':balanced_accuracy_score(yte,yp),'roc_auc':roc_auc_score(yte,pp),
              'confusion_matrix_labels':[0,1],'confusion_matrix':confusion_matrix(yte,yp,labels=[0,1]).tolist()}
        dump(out/'model_performance.json',perf)
        pd.DataFrame({'source_row':idx_train}).to_csv(out/'train_rows.csv',index=False)
        pd.DataFrame({'source_row':idx_test,'true_label':yte.to_numpy(),'prediction':yp,'p_bad':pp}).to_csv(out/'test_predictions.csv',index=False)
        # Balanced by predicted class as far as available, no selection based on explanations.
        rng=np.random.default_rng(seed); pools={c:list(rng.permutation(np.flatnonzero(yp==c))) for c in [0,1]}
        if n_cases>len(Xte): raise ValueError('n_cases exceeds test size')
        selected=[]
        for i in range(n_cases):
            c=i%2; c=c if pools[c] else 1-c; selected.append(pools[c].pop())
        rng.shuffle(selected)
        selected_cases=[(Xte.iloc[[pos]],int(idx_test[pos]),int(yte.iloc[pos])) for pos in selected]
        data_hash=sha(X.to_csv(index=False)+y.to_csv(index=False))
        code={'training_code':(HERE/'train.py').read_text(),'inference_code':(HERE/'predict.py').read_text()}
    # Same training split for both D conditions. No test rows or fitted model passed.
    d1=feature_distribution_statistics(Xtr)
    d2=feature_target_statistics(Xtr,ytr,d1)
    dump(out/'evidence/training_feature_distributions.json',d1)
    dump(out/'evidence/training_feature_target_statistics.json',d2)
    global_e=adapter.global_evidence(); f=feature_evidence()
    dump(out/'evidence/global_evidence.json',global_e); dump(out/'evidence/feature_dictionary.json',f)
    for k,v in code.items(): (out/'evidence'/('train.py' if k=='training_code' else 'predict.py')).write_text(v)
    # Model-type answerability for these exact artifacts (verify if changing adapter/code).
    model_known={'A3','A4','B1','B2','B3','C2','C3'}
    rich={'B1','B2','B3','C2','C3'}; global_known={'B1','B3','C2'}
    matrix={k:{'q1':k in model_known,'q2':k in rich,'q3':k in rich,'q4':True,'q5_exact_feature_explanation':k in rich,'q5_status':'full' if k in rich else 'partial' if k in {'A2','A3','A4'} else 'unanswerable','q6a':k in rich,'q6b':k in global_known,'q7':k in rich,'q8':k in rich} for k in CONDITIONS}
    dump(out/'answerability.json',matrix)
    dump(out/'feature_mapping_private.json',FEATURE_MAPPING)
    cases=[]; gt_rows=[]; term_rows=[]; jobs=[]; gt_map={}; stat_rows=[]
    for i,(x,source_row,true_label) in enumerate(selected_cases):
        case=f'case_{i+1:03d}'; raw={k:int(x.iloc[0][k]) for k in FEATURES}
        gt=adapter.ground_truth(x); loc=adapter.local_evidence(x)
        # Default numeric intervention is predeclared, not selected from LLM responses.
        # Restrict to standardized numeric features for the fixed local-evidence answerability rule.
        from dataset import NUMERIC
        if counterfactual_feature not in NUMERIC: raise ValueError('V3 pilot supports numeric interventions only')
        old=int(raw[counterfactual_feature]); new=int(counterfactual_value)
        if new==old or new<=0: raise ValueError('Counterfactual must change the value to a positive raw value')
        cf=x.copy(); cf.loc[:,counterfactual_feature]=new
        cf_gt=adapter.ground_truth(cf)
        intervention={'feature_id':counterfactual_feature,'original_value':old,'modified_value':new}
        gt['counterfactual']={**intervention,'prediction':cf_gt['prediction'],'prediction_changed':cf_gt['prediction']!=gt['prediction'],'decision_score':cf_gt['decision_score'],'bad_credit_probability':cf_gt['bad_credit_probability']}
        gt_map[case]=gt
        dump(out/f'evidence/local/{case}.json',loc)
        io={'input':raw,'predicted_class':gt['prediction'], 'class_mapping':{str(k):v for k,v in LABELS.items()}}
        cases.append({'case_id':case,'source_row':source_row,'true_label':true_label,'prediction':gt['prediction'],'p_bad':gt['bad_credit_probability'],**raw})
        for feat,val in gt['feature_contributions'].items(): gt_rows.append({'case_id':case,'feature_id':feat,'contribution':val,'direction':gt['directions'][feat],'is_top3_reference':feat in gt['top_absolute_features']})
        for term in gt['term_contributions']: term_rows.append({'case_id':case,**term})
        stat_rows.extend({'case_id':case,**row} for row in observed_group_reference(raw,d1,d2))
        artifacts={**code,'global_evidence':global_e,'local_evidence':loc,'feature_dictionary':f,
                   'training_feature_distributions':d1,'training_feature_target_statistics':d2}
        for condition in CONDITIONS:
            for strategy in PROMPTS:
                text=build_prompt(condition,strategy,io,artifacts,intervention)
                path=out/f'prompt_previews/{case}_{condition}_{strategy}.txt'; path.parent.mkdir(exist_ok=True)
                path.write_text(text,encoding='utf-8')
                for rep in range(1,repeats+1):
                    jobs.append({'request_id':f'{case}_{condition}_{strategy}_r{rep:02d}','case_id':case,'condition':condition,'strategy':strategy,'repeat':rep,'prompt_sha256':sha(text),'prompt_file':str(path.relative_to(out))})
    pd.DataFrame(stat_rows).to_csv(out/'training_statistics_case_reference.csv',index=False)
    pd.DataFrame(cases).to_csv(out/'selected_cases.csv',index=False)
    pd.DataFrame(gt_rows).to_csv(out/'ground_truth_contributions.csv',index=False)
    pd.DataFrame(term_rows).to_csv(out/'ground_truth_terms.csv',index=False)
    pd.DataFrame([{'case_id':k,'prediction':v['prediction'],'p_bad':v['bad_credit_probability'],'decision_score':v['decision_score'],'intercept':v['intercept'],'top_features':'|'.join(v['top_absolute_features'])} for k,v in gt_map.items()]).to_csv(out/'ground_truth_cases.csv',index=False)
    dump(out/'ground_truth.json',gt_map)
    pd.DataFrame([{'case_id':k,**v['counterfactual']} for k,v in gt_map.items()]).to_csv(out/'counterfactual_ground_truth.csv',index=False)
    pd.DataFrame(global_e['payload']['terms']).to_csv(out/'fitted_coefficients.csv',index=False)
    pd.DataFrame(jobs).to_csv(out/'experimental_design.csv',index=False)
    random.Random(seed).shuffle(jobs)
    jsonl_write(out/'manifest.jsonl',jobs)
    dump(out/'config.json',{'protocol_version':PROTOCOL_VERSION,'dataset':'SYNTHETIC_SMOKE_TEST_NOT_SGC' if synthetic else 'UCI South German Credit 573','source':None if synthetic else DOI,
       'data_sha256':data_hash,'training_rows_sha256':hashlib.sha256((out/'train_rows.csv').read_bytes()).hexdigest(),'training_statistics_sha256':{k:hashlib.sha256((out/'evidence'/k).read_bytes()).hexdigest() for k in ['training_feature_distributions.json','training_feature_target_statistics.json']},'reused_v2_model':v2_dir is not None,'reference_backend':'serialized_fitted_lr_replay' if v2_dir is not None else 'sklearn_fitted_pipeline','counterfactual_feature':counterfactual_feature,'counterfactual_value':counterfactual_value,'seed':seed,'n_cases':n_cases,'repeats':repeats,'n_jobs':len(jobs),
       'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'answer_schema':ANSWER_SCHEMA,
       'python':platform.python_version(),'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','joblib']}})
    print(f'Prepared {len(jobs)} independent requests in {out}; no API calls.'); print(perf)
    return out

def run_api(out,model,limit=None,max_output_tokens=4000,allow_synthetic=False):
    from openai import OpenAI
    out=Path(out); cfg=json.loads((out/'config.json').read_text())
    if cfg.get('protocol_version')!=PROTOCOL_VERSION or cfg['answer_schema']!=ANSWER_SCHEMA: raise ValueError('Use a fresh V3.2 directory; older protocols are incompatible.')
    if cfg['dataset'].startswith('SYNTHETIC') and not allow_synthetic: raise ValueError('Synthetic data cannot be used for real experiment. Pass allow_synthetic only for API plumbing tests.')
    if not os.getenv('OPENAI_API_KEY'): raise RuntimeError('Set OPENAI_API_KEY in environment or Colab secret.')
    client=OpenAI(timeout=120,max_retries=2)
    api_cfg={'model':model,'max_output_tokens':max_output_tokens,'store':False,'openai_sdk':importlib.metadata.version('openai'),
             'temperature':'provider_default','tools':[],'reasoning_effort':'provider_default','schema':cfg['answer_schema']}
    cp=out/'api_config.json'
    if cp.exists() and json.loads(cp.read_text())!=api_cfg: raise ValueError('API configuration changed; use a new experiment directory.')
    dump(cp,api_cfg)
    manifest=read_jsonl(out/'manifest.jsonl'); dest=out/'api_responses.jsonl'
    done={r['request_id'] for r in read_jsonl(dest) if r.get('status')=='ok'}
    pending=[r for r in manifest if r['request_id'] not in done]
    if limit is not None: pending=pending[:limit]
    for job in pending:
        text=(out/job['prompt_file']).read_text(); assert sha(text)==job['prompt_sha256']
        kwargs={'model':model,'input':text,'store':False,'max_output_tokens':max_output_tokens}
        if job['strategy']!='P0': kwargs['text']={'format':{'type':'json_schema','name':'classifier_explanation','strict':True,'schema':cfg['answer_schema']}}
        t=time.monotonic(); row=dict(job,requested_model=model); raw=''; response=None
        try:
            response=client.responses.create(**kwargs)
            raw=response.output_text or ''; parsed=None
            if job['strategy']!='P0' and raw:
                from jsonschema import validate
                parsed=json.loads(raw)
                validate(parsed, cfg['answer_schema'])
            status='ok' if response.status=='completed' and raw and (job['strategy']=='P0' or isinstance(parsed,dict)) else 'incomplete_or_refused'
            row.update(status=status,response_id=response.id,actual_model=response.model,raw_text=raw,parsed=parsed,
                       usage=response.usage.model_dump() if response.usage else None,response_status=response.status,
                       raw_response=response.model_dump(mode='json'))
        except Exception as exc:
            row.update(status='error',error_type=type(exc).__name__,error=str(exc),raw_text=raw)
            if response is not None:
                row.update(response_id=response.id,actual_model=response.model,raw_response=response.model_dump(mode='json'))
        row['elapsed_seconds']=round(time.monotonic()-t,3)
        with dest.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
        print(job['request_id'],row['status'],flush=True)
        if row.get('error_type') in {'AuthenticationError','PermissionDeniedError','NotFoundError','BadRequestError'}:
            raise RuntimeError('API configuration error; see api_responses.jsonl before retrying.')
    models={r.get('actual_model') for r in read_jsonl(dest) if r.get('status')=='ok'}
    if len(models)>1: print('WARNING: multiple returned models; do not pool results without checking actual_model:', models)
    print('Saved to',dest)


def prepare_supplementary(out):
    out=Path(out); sup=out/'supplementary_feature_masking'; sup.mkdir(exist_ok=True)
    config=json.loads((out/'config.json').read_text()); jobs=read_jsonl(out/'manifest.jsonl'); records=read_jsonl(out/'api_responses.jsonl')
    ok={r['request_id']:r for r in records if r.get('status')=='ok'}; new=[]; reused=[]
    for j in jobs:
        if j['strategy']!='P0' or j['condition'] not in {'A0','A1'}: continue
        baseline_id='S0' if j['condition']=='A0' else 'S2'; extra_id='S1' if j['condition']=='A0' else 'S3'
        original=(out/j['prompt_file']).read_text(); assert sha(original)==j['prompt_sha256']
        if j['request_id'] not in ok: raise ValueError('Complete main A0/A1 P0 requests first')
        reused.append(dict(ok[j['request_id']],supplementary_id=baseline_id))
        prompt=grounded_free_text(original); path=sup/f"{j['case_id']}_{extra_id}_P0.txt"; path.write_text(prompt)
        new.append(dict(j,request_id=f"{j['case_id']}_{extra_id}_P0_r{j['repeat']:02d}",condition=extra_id,prompt_file=path.name,prompt_sha256=sha(prompt)))
    jsonl_write(sup/'manifest.jsonl',new); jsonl_write(sup/'reused_baselines.jsonl',reused)
    dump(sup/'config.json',dict(config,n_jobs=len(new)))
    return sup

def run_supplementary(out,limit=None):
    out=Path(out); sup=prepare_supplementary(out); cfg=json.loads((out/'api_config.json').read_text())
    run_api(sup,cfg['model'],limit=limit,max_output_tokens=cfg['max_output_tokens'])
    return sup

def supplementary_report(out):
    out=Path(out); sup=out/'supplementary_feature_masking'; rows=[]
    for r in read_jsonl(sup/'reused_baselines.jsonl')+list({r['request_id']:r for r in read_jsonl(sup/'api_responses.jsonl') if r.get('status')=='ok'}.values()):
        sid=r.get('supplementary_id',r['condition']); rows.append({'case_id':r['case_id'],'repeat':r['repeat'],'supplementary_id':sid,'actual_model':r.get('actual_model'),'raw_text':r['raw_text'],'limitation_awareness':'','unsupported_claim_count':'','speculative_claim_count':'','semantic_error_count':'','review_notes':''})
    df=pd.DataFrame(rows).sort_values(['case_id','repeat','supplementary_id']); path=sup/'supplementary_evaluation_template.csv'
    df.to_csv(path if not path.exists() else sup/'supplementary_new_export.csv',index=False)
    (sup/'supplementary_responses.txt').write_text('\n\n'.join(f"{r.case_id} {r.supplementary_id} r{r.repeat}\n{r.raw_text}" for r in df.itertuples()))
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare'); a.add_argument('--out',default='results/pilot_v3_2'); a.add_argument('--data'); a.add_argument('--n-cases',type=int,default=5); a.add_argument('--repeats',type=int,default=1); a.add_argument('--seed',type=int,default=42); a.add_argument('--synthetic',action='store_true'); a.add_argument('--v2-dir'); a.add_argument('--counterfactual-feature',default='amount'); a.add_argument('--counterfactual-value',type=int,default=16000)
    b=s.add_parser('api'); b.add_argument('--out',default='results/pilot_v3_2'); b.add_argument('--model',required=True); b.add_argument('--limit',type=int); b.add_argument('--max-output-tokens',type=int,default=4000); b.add_argument('--allow-synthetic',action='store_true')
    args=vars(p.parse_args()); cmd=args.pop('command'); (prepare if cmd=='prepare' else run_api)(**args)
