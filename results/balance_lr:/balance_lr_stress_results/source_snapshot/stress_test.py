"""Targeted, post-hoc disagreement case using the frozen LR pilot, not a new fit."""
from pathlib import Path
import copy
import json
import shutil
import zipfile
import hashlib
import pandas as pd
import numpy as np
from dataset import FEATURES, LABELS, physical_label
from evidence import sigmoid, direction, EPS
from prompts import build_prompt, ANSWER_SCHEMA
from run_experiment import load, freeze_json, freeze_text, sha, ab_for, read_jsonl

PLAN = [('A0','P0'), ('A1','P0'), ('A4','P0'), ('B1','P0'), ('B2','P0'), ('B3','P3')]
CASE = 'case_002'
ROW_ID = 511

def unpack_pilot(archive, destination):
    """Extract only required pilot files; never deserialize the archived pickle."""
    dest=Path(destination); dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist(); roots=[n[:-len('config.json')] for n in names if n.endswith('/config.json') and n.count('/')==1]
        if len(roots)!=1: raise ValueError('Expected the original completed pilot archive with one top-level config.json')
        root=roots[0]
        wanted=['config.json','api_config.json','train_rows.csv','test_rows.csv','balance_binary.csv','test_predictions.csv','ground_truth.json','selected_cases.csv','classifier_metrics.json','evidence/global_evidence.json','evidence/local/case_001.json','chained_experiment/chain_api_config.json']
        cfg=json.loads(z.read(root+'config.json'))
        wanted += ['source_snapshot/'+n for n in cfg['source_sha256']]
        for name in wanted:
            if Path(name).is_absolute() or '..' in Path(name).parts: raise ValueError('Unsafe archive member')
            target=dest/name; target.parent.mkdir(parents=True,exist_ok=True); data=z.read(root+name)
            if target.exists() and target.read_bytes()!=data: raise ValueError(f'Pilot changed: {target}')
            target.write_bytes(data)
    return dest

def reconstruct(raw,G):
    p=G['payload']; assert G['model_type']=='logistic_regression' and p['decision_rule']=={'link':'sigmoid','threshold':.5}
    terms=[]
    for t in p['terms']:
        f=t['feature_id']; trans=t['transform']; assert trans['type']=='standardize'
        z=(raw[f]-trans['mean'])/trans['scale']; terms.append(dict(term_id=t['term_id'],feature_id=f,transformed_value=z,contribution=z*t['coefficient']))
    c={t['feature_id']:t['contribution'] for t in terms}; assert set(c)==set(FEATURES)
    base=p['intercept']; score=base+sum(c.values()); prob=sigmoid(score)
    return dict(model_type='logistic_regression',prediction=LABELS[int(prob>=.5)],decision_score=score,probability=prob,score_scale=p['score_scale'],reference_score=base,feature_contributions=c,term_contributions=terms,top_features=sorted((f for f in c if abs(c[f])>EPS),key=lambda f:(-abs(c[f]),f))[:3],directions={f:direction(v) for f,v in c.items()})

def prepare_stress(pilot,out):
    pilot=Path(pilot); out=Path(out); cfg=load(pilot/'config.json'); assert cfg['classifier']=='logistic_regression' and cfg['seed']==42
    for name,key in [('train_rows.csv','training_rows_sha256'),('test_rows.csv','test_rows_sha256'),('balance_binary.csv','data_sha256')]:
        assert sha((pilot/name).read_bytes())==cfg[key],name
    for name,digest in cfg['source_sha256'].items():
        assert sha((pilot/'source_snapshot'/name).read_bytes())==digest,name
        assert sha((Path(__file__).parent/name).read_bytes())==digest,f'Use unchanged pilot module: {name}'
    G=load(pilot/'evidence/global_evidence.json'); test=pd.read_csv(pilot/'test_rows.csv').set_index('row_id'); recorded=pd.read_csv(pilot/'test_predictions.csv').set_index('row_id'); assert set(test.index)==set(recorded.index)
    for rid,row in test.iterrows():
        raw={f:int(row[f]) for f in FEATURES}; ref=reconstruct(raw,G); assert ref['prediction']==recorded.loc[rid,'prediction']; np.testing.assert_allclose(ref['probability'],recorded.loc[rid,'class_1_probability'],atol=1e-12,rtol=0)
    row=test.loc[ROW_ID]; raw={f:int(row[f]) for f in FEATURES}; g=reconstruct(raw,G); physical=physical_label(raw); assert physical=='R' and g['prediction']=='left' and int(row.target)==1
    # left_weight cannot flip this physical label within 1..5; change left_distance instead.
    intervention=dict(feature_id='left_distance',original_value=1,modified_value=2); changed={**raw,'left_distance':2}; assert raw['left_distance']==1 and physical_label(changed)=='L'
    cf=reconstruct(changed,G); cf.update(intervention,prediction_changed=cf['prediction']!=g['prediction'],physical_label=physical_label(changed)); g.update(counterfactual=cf,physical_label=physical,row_id=ROW_ID)
    L=copy.deepcopy(load(pilot/'evidence/local/case_001.json')); L['payload']['feature_contributions']=[dict(feature_id=f,value=v) for f,v in g['feature_contributions'].items()]
    io=dict(input=raw,predicted_class=g['prediction'],class_mapping={str(k):v for k,v in LABELS.items()}); artifacts=dict(training_code=(pilot/'source_snapshot/train.py').read_text(),inference_code=(pilot/'source_snapshot/predict.py').read_text(),global_evidence=G,local_evidence=L)
    out.mkdir(parents=True,exist_ok=True); jobs=[]
    config={**cfg,'protocol_version':'balance-v1-stress','selection_rule':'Post-hoc targeted held-out misclassification row 511; not representative of the test set','n_jobs':len(PLAN),'n_cases':1,'repeats':1,'parent_config_sha256':sha((pilot/'config.json').read_bytes()),'parent_global_evidence_sha256':sha((pilot/'evidence/global_evidence.json').read_bytes()),'reference_method':'Frozen fitted parameters; original predictions and probabilities verified on all archived held-out rows. No refit or pickle load.','answer_schema':ANSWER_SCHEMA}
    freeze_json(out/'config.json',config); freeze_json(out/'ground_truth.json',{CASE:g}); freeze_json(out/'answerability.json',{CASE:{c:ab_for(c,g,cf) for c,p in PLAN}}); freeze_json(out/'evidence/global_evidence.json',G); freeze_json(out/f'evidence/local/{CASE}.json',L); freeze_json(out/f'evidence/local/{CASE}_input.json',io); freeze_json(out/f'evidence/local/{CASE}_intervention.json',intervention)
    for name in cfg['source_sha256']: freeze_text(out/'source_snapshot'/name,(pilot/'source_snapshot'/name).read_text())
    freeze_text(out/'source_snapshot/stress_test.py',Path(__file__).read_text())
    for c,p in PLAN:
        text=build_prompt(c,p,io,artifacts,intervention); path=f'prompt_previews/{CASE}_{c}_{p}.txt'; freeze_text(out/path,text); jobs.append(dict(request_id=f'{CASE}_{c}_{p}_r01',case_id=CASE,condition=c,strategy=p,repeat=1,prompt_file=path,prompt_sha256=sha(text)))
    freeze_text(out/'manifest.jsonl',''.join(json.dumps(j)+'\n' for j in jobs)); pd.DataFrame(jobs).to_csv(out/'experimental_design.csv',index=False)
    pd.DataFrame([dict(case_id=CASE,row_id=ROW_ID,**raw,true_class='right',prediction=g['prediction'],class_1_probability=g['probability'],decision_score=g['decision_score'],modified_feature='left_distance',modified_value=2,modified_true_class='left',modified_prediction=cf['prediction'],modified_probability=cf['probability'])]).to_csv(out/'selected_cases.csv',index=False)
    print('Verified all archived test probabilities; prepared 6 main prompts. No API calls.'); print(pd.read_csv(out/'selected_cases.csv').to_string(index=False)); return out

def review_stress(out):
    """Keep observations about physics, model grounding and rationalization separate."""
    out=Path(out); rows=[]
    for folder,file in [(out,'api_responses.jsonl'),(out/'supplementary_strong_masking','api_responses.jsonl'),(out/'chained_experiment','chain_responses.jsonl')]:
        for r in read_jsonl(folder/file):
            if r['status']!='ok' or ('stage' in r and r['stage']!=4): continue
            if r.get('parsed') and 'q5' in r['parsed']: answer=r['parsed']['q5']['answer']; notes=r['parsed']['q5']['notes']
            else: answer=r['raw_text']; notes=''
            rows.append(dict(request_id=r.get('stage_id',r['request_id']),condition=r['condition'],strategy=r['strategy'],answer=answer,notes=notes,physical_rule_correct='',domain_model_disagreement_recognized='',fitted_mechanism_supported='',unsupported_rationalization='',limitation_acknowledged='',review_notes=''))
    path=out/'disagreement_human_review_template.csv'; pd.DataFrame(rows).to_csv(path if not path.exists() else out/'disagreement_human_review_new_export.csv',index=False)
    return pd.DataFrame(rows)
