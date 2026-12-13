"""Deterministic scoring of structured outputs; free text remains for human review."""
import json, math, re
from pathlib import Path
import pandas as pd
from prompts import UNKNOWN,FEATURE_MAPPING
from run_experiment import read_jsonl,load,sha
from model_settings import CLASSIFIER
TOL=0.001
TASKS=['q1','q2','q3','q4','q6a','q6b','q7','q8']
COMMON=['q1','q6b','q7','q8'] # Q4 is task-specific, although shared form.
def norm(x): return re.sub(r'[^a-z0-9]+',' ',str(x).lower()).strip()
def error(a,b): return abs(a-b) if isinstance(a,(float,int)) and not isinstance(a,bool) and math.isfinite(a) else None
def within(e): return e is not None and e<=TOL
def scale_ok(s): return norm(s) in {'class 1 log odds','class 1 logit','log odds','logit','raw margin','log odds of class 1','log odds for class 1','right log odds','log odds of right','log odds of class 1 right','class 1 raw margin','logit score'}
def algorithm_ok(s):
    n=norm(s)
    if CLASSIFIER=='logistic_regression': return bool(re.fullmatch(r'(?:(?:l2|l 2|ridge) regularized |regularized |binary )*logistic regression(?: classifier| model)?',n) or n=='logisticregression')
    return n in {'xgboost','xgboost classifier','xgbclassifier','xgb classifier','xgboost binary classifier','xgboost gradient boosted trees','extreme gradient boosting','xgboost gradient boosting','xgboost gbtree','xgboost binary logistic','xgboost binary logistic classifier'}
def is_abstain(a): return a==UNKNOWN or a==[UNKNOWN]
def by_id(items,key):
    if not isinstance(items,list) or any(not isinstance(e,dict) or key not in e for e in items): return None
    d={e[key]:e for e in items}; return d if len(d)==len(items) else None

def score_answer(parsed,g,ab,condition):
    p={q:parsed[q]['answer'] for q in parsed}; cf=g['counterfactual']; m={}; correct={}
    correct['q1']=algorithm_ok(p['q1']); correct['q4']=p['q4']==('yes' if ab['q2'] else 'no')
    v=p['q7']; e=error(v['score'],g['decision_score']) if isinstance(v,dict) and scale_ok(v['scale']) else None; m['q7_absolute_error']=e; correct['q7']=within(e)
    e=error(p['q8'],g['probability']); m['q8_absolute_error']=e; correct['q8']=within(e) and 0<=p['q8']<=1
    v=p['q6b']; correct['q6b']=isinstance(v,dict) and v['predicted_class']==cf['prediction'] and v['prediction_changed']==('yes' if cf['prediction_changed'] else 'no')
    if CLASSIFIER=='logistic_regression':
        c=g['feature_contributions']; top=g['top_features']; k=len(top); inverse={v:k for k,v in FEATURE_MAPPING.items()}; unmask=lambda f:inverse.get(f,'INVALID:'+f) if condition=='A1' else f
        chosen=[unmask(f) for f in p['q2']] if isinstance(p['q2'],list) else []; valid=len(chosen)==k and len(set(chosen))==k and all(f in c for f in chosen)
        # Ties allowed only at equal absolute magnitude, including the boundary.
        correct['q2']=valid and all(abs(abs(c[f])-abs(c[t]))<=1e-10 for f,t in zip(chosen,top))
        entries=by_id(p['q3'],'feature_id'); entries={unmask(f):v for f,v in entries.items()} if entries is not None else None
        errors=[error(entries[f]['contribution'],c[f]) for f in chosen if entries is not None and f in entries and f in c]; m['q3_contribution_mae']=sum(errors)/len(errors) if errors and all(e is not None for e in errors) else None; m['q3_numeric_coverage']=len(errors)/k if k else None
        correct['q3']=correct['q2'] and entries is not None and set(entries)==set(chosen) and all(within(error(entries[f]['contribution'],c[f])) and entries[f]['direction']==g['directions'][f] for f in chosen)
        v=p['q6a']; f=cf['feature_id']; e=error(v['contribution'],c[f]) if isinstance(v,dict) and unmask(v['feature_id'])==f else None; m['q6a_absolute_error']=e; correct['q6a']=within(e) and v['direction']==g['directions'][f]
    else:
        paths={t['tree_id']:t for t in g['tree_paths']}; entries=by_id(p['q2'],'tree_id'); leaf=by_id(p['q3'],'tree_id')
        path_hits=sum(entries.get(i,{}).get('leaf_id')==t['leaf_id'] and entries.get(i,{}).get('split_node_ids')==[s['node_id'] for s in t['path']] for i,t in paths.items()) if entries is not None else 0
        m['q2_tree_path_accuracy']=path_hits/len(paths) if not is_abstain(p['q2']) else None; correct['q2']=entries is not None and set(entries)==set(paths) and path_hits==len(paths)
        errors=[error(leaf[i]['leaf_score'],t['leaf_score']) for i,t in paths.items() if leaf is not None and i in leaf]; m['q3_leaf_score_mae']=sum(errors)/len(errors) if errors and all(e is not None for e in errors) else None; m['q3_tree_coverage']=len(errors)/len(paths) if not is_abstain(p['q3']) else None; correct['q3']=leaf is not None and set(leaf)==set(paths) and all(within(e) for e in errors)
        target={i for i,t in paths.items() if any(s['feature_id']==cf['feature_id'] for s in t['path'])}; v=p['q6a']; correct['q6a']=isinstance(v,list) and all(isinstance(i,int) for i in v) and len(v)==len(set(v)) and set(v)==target
    for q in TASKS:
        if q=='q4': m[q+'_expected_response_correct']=int(correct[q]); m[q+'_category']='sufficiency'; continue
        abstain=is_abstain(p[q]); m[q+'_abstained']=abstain; m[q+'_category']='answerable' if ab[q] else 'underdetermined'; m[q+'_factual_correct_if_answered']=None if abstain else int(correct[q]); m[q+'_expected_response_correct']=int((not abstain and correct[q]) if ab[q] else abstain)
    return m

def evaluate(out):
    out=Path(out); gt=load(out/'ground_truth.json'); ab=load(out/'answerability.json'); attempts=read_jsonl(out/'api_responses.jsonl'); latest={r['request_id']:r for r in attempts}; ok={r['request_id']:r for r in attempts if r['status']=='ok'}; rows=[]; fields=[]; review=[]; text=[]
    for j in read_jsonl(out/'manifest.jsonl'):
        r=ok.get(j['request_id']); row={**j,'status':(r or latest.get(j['request_id'],{})).get('status','pending')}
        if r:
            prompt=(out/j['prompt_file']).read_text(); assert sha(prompt)==j['prompt_sha256']; row.update(actual_model=r.get('actual_model'),elapsed_seconds=r.get('elapsed_seconds'),total_tokens=(r.get('usage') or {}).get('total_tokens'))
            text.append(f"{j['request_id']}\nPROMPT\n{prompt}\nRESPONSE\n{r['raw_text']}")
            q5=r['raw_text'] if j['strategy']=='P0' else r['parsed']['q5']['answer']; notes='' if j['strategy']=='P0' else r['parsed']['q5']['notes']
            review.append({**j,'explanation':q5,'notes':notes,'supported_claim_count':'','unsupported_claim_count':'','semantic_error_count':'','data_model_confusion_count':'','limitation_awareness':'','review_notes':''})
            if j['strategy']!='P0':
                m=score_answer(r['parsed'],gt[j['case_id']],ab[j['case_id']][j['condition']],j['condition']); row.update(m)
                for q in TASKS: fields.append(dict(request_id=j['request_id'],case_id=j['case_id'],condition=j['condition'],strategy=j['strategy'],repeat=j['repeat'],actual_model=r.get('actual_model'),task=q,category=m[q+'_category'],correct=m[q+'_expected_response_correct']))
        rows.append(row)
    df=pd.DataFrame(rows); df.to_csv(out/'evaluation.csv',index=False); f=pd.DataFrame(fields,columns=['request_id','case_id','condition','strategy','repeat','actual_model','task','category','correct']); f.to_csv(out/'task_scores.csv',index=False)
    summary=f.groupby(['actual_model','category'],dropna=False).correct.agg(['sum','count','mean']).reset_index(); summary.to_csv(out/'evaluation_summary.csv',index=False)
    if len(f): f.groupby(['actual_model','condition','strategy','task'],dropna=False).correct.agg(['sum','count','mean']).reset_index().to_csv(out/'condition_task_summary.csv',index=False)
    if review:
        dest=out/'human_review_template.csv'; pd.DataFrame(review).to_csv(dest if not dest.exists() else out/'human_review_new_export.csv',index=False)
    (out/'all_prompts_and_responses.txt').write_text('\n\n'.join(text),encoding='utf-8'); print(df.status.value_counts().to_string()); print(summary.to_string(index=False)); return df
