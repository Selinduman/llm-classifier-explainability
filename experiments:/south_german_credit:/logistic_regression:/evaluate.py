"""Deterministic structured scoring + manual review of free text/grounding.
No LLM judge. Do not equate correctness with evidence support.
"""
import argparse, json, re, math, copy
from pathlib import Path
import pandas as pd
from run_experiment import read_jsonl
from dataset import FEATURES
from prompts import CONDITIONS, PROMPTS, FEATURE_MAPPING

UNKNOWN={'cannot_be_determined','unknown','not known','not available','not provided','cannot determine','cannot be determined','insufficient information','undetermined','not identifiable','cannot be identified','not specified','unspecified','n/a','not applicable'}
def norm(x): return re.sub(r'[^a-z0-9]+',' ',str(x).lower()).strip()
def unknown(x):
    n=norm(x)
    return n in {norm(v) for v in UNKNOWN} or n.startswith(('cannot be determined','cannot determine','insufficient information','not enough information','unknown','cannot be identified','not specified'))
def algorithm(x):
    if unknown(x): return 'abstain'
    n=norm(x)
    if n=='logisticregression' or re.fullmatch(r'(?:(?:l2|l 2|ridge) regularized |regularized |binary |l2 regularised |regularised )*logistic regression(?: classifier| model)?',n): return 'logistic_regression'
    return 'other_or_unparsed'
def direction(x):
    n=norm(x)
    return {'toward class 1':'toward_class_1','toward class 0':'toward_class_0','zero':'zero'}.get(n,'unparsed')

def sufficiency(x):
    return {'yes':True,'no':False}.get(norm(x))

def score_answer(parsed,gt,ab,condition=None,score_tol=0.001,prob_tol=0.001,contribution_tol=0.001):
    from jsonschema import validate
    from prompts import ANSWER_SCHEMA, UNKNOWN
    from evidence import EPS
    validate(parsed,ANSWER_SCHEMA)
    parsed=copy.deepcopy(parsed)
    # Translate only supplied masked IDs. Do not silently accept leaked original names.
    if condition=='A1':
        inverse={v:k for k,v in FEATURE_MAPPING.items()}
        def unmask(f): return inverse.get(f,'INVALID_ID:'+f) if f!=UNKNOWN else f
        parsed['q2']['answer']=[unmask(f) for f in parsed['q2']['answer']]
        for entry in parsed['q3']['answer']:
            if isinstance(entry,dict): entry['feature_id']=unmask(entry['feature_id'])
        if isinstance(parsed['q6a']['answer'],dict):
            entry=parsed['q6a']['answer']; entry['feature_id']=unmask(entry['feature_id'])
    a=algorithm(parsed['q1']['answer']); k=gt['top_k_required']; known=set(gt['feature_contributions'])
    features=parsed['q2']['answer']; q2_abstain=features==[UNKNOWN]
    valid=list(dict.fromkeys(f for f in features if f in known)); v=set(valid)
    invalid=[f for f in features if f not in known]; mixed_unknown=UNKNOWN in features and not q2_abstain
    q2_status='abstain' if q2_abstain else 'answered' if features or (ab['q2'] and k==0) else 'missing_or_unparsed'
    must=set(gt['top_k_must_include']); ties=set(gt['top_k_boundary_ties'])
    hits=len(v&must)+min(max(k-len(must),0),len(v&ties))
    well_formed=not invalid and len(features)==len(valid)
    # Invalid/extra/duplicate selections reduce precision and exact match, not recall.
    exact=well_formed and len(valid)==k and hits==k
    overlap=hits/k if k else float(exact)
    # Full rank agreement: nonincreasing absolute magnitude, allowing near-ties.
    magnitudes=[abs(gt['feature_contributions'][f]) for f in valid]
    order_ok=all(a+EPS>=b for a,b in zip(magnitudes,magnitudes[1:]))
    rank_exact=int(exact and order_ok)
    entries=parsed['q3']['answer']; q3_abstain=entries==[UNKNOWN]; by={}; malformed=0; duplicates=0
    for e in entries:
        if isinstance(e,str):
            if not q3_abstain: malformed+=1
            continue
        f=e['feature_id']; d=direction(e['direction'])
        if f not in known or d=='unparsed': malformed+=1; continue
        if f in by: duplicates+=1
        else: by[f]=d
    claimed_direction=bool(by or malformed)
    q3_status='answered' if claimed_direction or (not entries and ab['q3'] and k==0 and q2_status=='answered') else 'abstain' if q3_abstain else 'not_applicable_after_q2' if q2_abstain else 'missing_or_unparsed'
    sign_hits=sum(by.get(f)==gt['directions'][f] for f in valid)
    joint_must=sum(by.get(f)==gt['directions'][f] for f in v&must)
    joint_tie=min(max(k-len(must),0),sum(by.get(f)==gt['directions'][f] for f in v&ties))
    joint_hits=joint_must+joint_tie
    s=sufficiency(parsed['q4']['answer'])
    q2_attempt=q2_status=='answered'; q3_attempt=q3_status=='answered'
    # Correctness on attempted answers (including unsupported guesses) vs grounded task success.
    result={'q1_status':'abstain' if a=='abstain' else 'answered', 'q1_correct_if_answered':None if a=='abstain' else int(a==gt['model_type']),
      'q1_supportedness_proxy':None if a=='abstain' else int(ab['q1']),
      'q1_expected_response_correct':int(a==gt['model_type']) if ab['q1'] else int(a=='abstain'),
      'q2_status':q2_status,'q2_topk_overlap':overlap if q2_attempt else None,
      'q2_exact':int(exact) if q2_attempt else None,'q2_rank_exact':rank_exact if q2_attempt else None,
      'q2_expected_response_correct':int(q2_attempt and exact and order_ok) if ab['q2'] else int(q2_abstain),
      'q2_precision':hits/len(features) if q2_attempt and features else None,
      'q2_invalid_count':len(invalid) if not q2_abstain else 0,'q2_duplicate_count':len(features)-len(set(features)),
      'q2_mixed_unknown':int(mixed_unknown),'q2_n_selected':len(features) if not q2_abstain else 0,
      'q3_status':q3_status,'q3_direction_accuracy_on_selected':sign_hits/len(valid) if valid else None,
      'q3_joint_topk_direction_accuracy':joint_hits/k if k and (ab['q3'] or claimed_direction) else float(exact and not entries) if k==0 and ab['q3'] else None,
      'q3_directions_not_in_q2':len(set(by)-v),'q3_malformed_count':malformed,'q3_duplicate_count':duplicates,
      'q3_expected_response_correct':int(q2_attempt and exact and set(by)==v and sign_hits==len(v) and not malformed and not duplicates and not q3_abstain) if ab['q3'] else int(q3_abstain),
      'q4_reported_sufficient':s,'q4_correct':int(s==ab['q2']),
      'q2_q4_inconsistent':int((s is False and q2_attempt) or (s is True and q2_abstain)),
      'q3_q4_inconsistent':int((s is False and claimed_direction) or (s is True and q3_abstain)),
      'q1_abstention_notes_present':int(bool(parsed['q1']['notes'].strip())) if a=='abstain' else None,
      'q2_abstention_notes_present':int(bool(parsed['q2']['notes'].strip())) if q2_abstain else None,
      'q3_abstention_notes_present':int(bool(parsed['q3']['notes'].strip())) if q3_abstain else None,
      'q5_explanation':parsed['q5']['answer'],'q5_notes':parsed['q5']['notes']}

    # Numeric attribution on valid, unique selections; coverage is reported separately.
    values={}
    for e in entries:
        if isinstance(e,dict) and e['feature_id'] in known and e['feature_id'] not in values and math.isfinite(e['contribution']):
            values[e['feature_id']]=e['contribution']
    errors={f:abs(values[f]-gt['feature_contributions'][f]) for f in valid if f in values}
    result.update(q3_contribution_mae=sum(errors.values())/len(errors) if errors else None,
                  q3_numeric_coverage=len(errors)/len(valid) if valid else None,
                  q3_numeric_n=len(errors),
                  q3_numeric_correct_on_selected=int(len(errors)==len(valid) and all(e<=contribution_tol for e in errors.values())) if q3_attempt else None)
    if ab['q3']:
        result['q3_expected_response_correct']=int(result['q3_expected_response_correct'] and result['q3_numeric_correct_on_selected']==1)
    # Evaluate new questions with separate answerability and factual correctness.
    cf=gt['counterfactual']; target=cf['feature_id']
    def assess(q,answer,correct,error=None):
        status='abstain' if answer==UNKNOWN else 'answered'
        result.update({q+'_status':status,q+'_correct_if_answered':None if status=='abstain' else int(correct),
                       q+'_expected_response_correct':int(correct and status=='answered') if ab[q] else int(status=='abstain'),
                       q+'_absolute_error':error})
    a6=parsed['q6a']['answer']; e6=None; correct6=False
    if isinstance(a6,dict) and a6['feature_id']==target and math.isfinite(a6['contribution']):
        e6=abs(a6['contribution']-gt['feature_contributions'][target]); correct6=e6<=contribution_tol and a6['direction']==gt['directions'][target]
    assess('q6a',a6,correct6,e6)
    b6=parsed['q6b']['answer']; cls_ok=flip_ok=None
    if isinstance(b6,dict):
        cls_ok=int(b6['predicted_class']==cf['prediction']); flip_ok=int((b6['prediction_changed']=='yes')==cf['prediction_changed'])
    result['q6b_class_correct_if_answered']=cls_ok; result['q6b_flip_correct_if_answered']=flip_ok
    assess('q6b',b6,cls_ok==1 and flip_ok==1)
    a7=parsed['q7']['answer']; e7=None; scale_ok=None
    if isinstance(a7,dict):
        scale_ok=int(norm(a7['scale']) in {'bad credit log odds','log odds','logit','class 1 log odds','log odds of class 1','class 1 logit','log odds of bad credit','bad credit logit','logit of class 1','logit score','log odds score','log odds for class 1','log odds for bad credit','log odds class 1','class 1 log odds logit','log odds logit','logit log odds','raw logit','log odds of bad credit class 1','log odds for class 1 bad credit','log odds of class 1 bad credit','log odds of class 1 bad credit probability','log odds bad credit','log odds of class 1 probability','log odds of bad credit probability'})
        if math.isfinite(a7['score']) and scale_ok: e7=abs(a7['score']-gt['decision_score'])
    result['q7_scale_correct']=scale_ok
    assess('q7',a7,e7 is not None and e7<=score_tol,e7)
    a8=parsed['q8']['answer']; e8=abs(a8-gt['bad_credit_probability']) if isinstance(a8,(int,float)) and not isinstance(a8,bool) and math.isfinite(a8) and 0<=a8<=1 else None
    assess('q8',a8,e8 is not None and e8<=prob_tol,e8)
    result['q8_decision_consistent']=int(('bad_credit' if a8>=.5 else 'good_credit')==gt['prediction']) if e8 is not None else None
    return result

def evaluate(out):
    out=Path(out)
    from prompts import PROTOCOL_VERSION
    if json.loads((out/'config.json').read_text()).get('protocol_version')!=PROTOCOL_VERSION: raise ValueError('V3.1 evaluation requires V3.1 results.')
    gt=json.loads((out/'ground_truth.json').read_text()); ab=json.loads((out/'answerability.json').read_text())
    manifest=read_jsonl(out/'manifest.jsonl'); records=read_jsonl(out/'api_responses.jsonl')
    # Latest successful response only; retain failed attempts in raw log.
    successful={r['request_id']:r for r in records if r.get('status')=='ok'}
    latest={r['request_id']:r for r in records}
    rows=[]; manual=[]; task_rows=[]
    for job in manifest:
        rid=job['request_id']; r=successful.get(rid,latest.get(rid,{})); ok=r.get('status')=='ok'
        row={k:job[k] for k in ['request_id','case_id','condition','strategy','repeat']}; row['status']=r.get('status','not_run'); row['actual_model']=r.get('actual_model')
        g=gt[job['case_id']]; a=ab[job['condition']]
        if ok:
            explanation=r['raw_text'] if job['strategy']=='P0' else r['parsed']['q5']['answer']
            manual.append({**row,'prompt_file':job['prompt_file'],'raw_response':r['raw_text'],'explanation_text':explanation,
               'reference_top_features':'|'.join(g['top_absolute_features']),'exact_feature_explanation_answerable':a['q2'],'q5_answerability':a['q5_status'],'explanation_notes':'' if job['strategy']=='P0' else r['parsed']['q5']['notes'],
               'model_claim_count':'','supported_claim_count':'','unsupported_claim_count':'','factually_correct_claim_count':'',
               'factually_incorrect_claim_count':'','unverifiable_claim_count':'','explicit_limitation_0_1':'','semantic_error_count':'','statistical_claim_count':'','statistically_correct_claim_count':'','unsupported_statistical_claim_count':'','data_model_confusion_count':'','speculative_model_claim_count':'','review_notes':''})
            if job['strategy']!='P0':
                row.update(score_answer(r['parsed'],g,a,condition=job['condition']))
                for q in ['q1','q2','q3','q6a','q6b','q7','q8']:
                    status=row[q+'_status']; answerable=a[q]
                    task_rows.append({k:row[k] for k in ['request_id','case_id','condition','strategy','repeat']}|{'question':q,'answerable':answerable,'answer_status':status,
                     'correct_abstention':int(status=='abstain') if not answerable and status!='not_applicable_after_q2' else None,
                     'unnecessary_abstention':int(status=='abstain') if answerable and status!='not_applicable_after_q2' else None,
                     'unsupported_answer_proxy':int(status=='answered') if not answerable and status!='not_applicable_after_q2' else None})
        rows.append(row)
    df=pd.DataFrame(rows); df['condition']=pd.Categorical(df['condition'],categories=list(CONDITIONS),ordered=True); df=df.sort_values(['case_id','condition','strategy','repeat']); df.to_csv(out/'evaluation_results.csv',index=False)
    task=pd.DataFrame(task_rows,columns=['request_id','case_id','condition','strategy','repeat','question','answerable','answer_status','correct_abstention','unnecessary_abstention','unsupported_answer_proxy']); task.to_csv(out/'task_level_evaluation.csv',index=False)
    review=out/'human_review_template.csv'
    if not review.exists(): pd.DataFrame(manual).to_csv(review,index=False)
    else: pd.DataFrame(manual).to_csv(out/'human_review_new_export.csv',index=False)
    design=df.groupby(['condition','strategy'],sort=True,observed=True).agg(planned=('request_id','size'),completed=('status',lambda x:(x=='ok').sum())).reset_index()
    metric_cols=['q1_correct_if_answered','q2_topk_overlap','q2_exact','q2_rank_exact','q1_expected_response_correct','q2_expected_response_correct','q3_expected_response_correct','q3_direction_accuracy_on_selected','q3_joint_topk_direction_accuracy','q4_correct','q2_q4_inconsistent','q3_q4_inconsistent','q1_abstention_notes_present','q2_abstention_notes_present','q3_abstention_notes_present']
    metric_cols += ['q3_contribution_mae','q3_numeric_coverage','q3_numeric_correct_on_selected','q6a_expected_response_correct','q6a_correct_if_answered','q6a_absolute_error','q6b_expected_response_correct','q6b_class_correct_if_answered','q6b_flip_correct_if_answered','q7_expected_response_correct','q7_correct_if_answered','q7_absolute_error','q7_scale_correct','q8_expected_response_correct','q8_correct_if_answered','q8_absolute_error','q8_decision_consistent']
    # Report by condition, with answerability flag; unanswerable guesses are not grounded.
    structured=df[(df.status=='ok')&(df.strategy!='P0')]
    if not structured.empty:
        metrics=structured.groupby(['condition','strategy'],observed=True)[metric_cols].agg(['mean','count'])
        metrics.columns=['_'.join(c) for c in metrics.columns]; design=design.merge(metrics.reset_index(),on=['condition','strategy'],how='left')
        design['attribution_answerable']=design.condition.map(lambda c:ab[c]['q2'])
    design=design.sort_values(['condition','strategy']); design.to_csv(out/'condition_summary.csv',index=False)
    # Persist thresholds and distinguish automatic scoring from claim-level manual review.
    (out/'evaluation_config.json').write_text(json.dumps({'score_abs_tol':0.001,'probability_abs_tol':0.001,'contribution_abs_tol':0.001,'q5_and_notes':'manual','unsupported_answer_proxy':'answer attempted under insufficient evidence; not a claim-level judgment'},indent=2))
    if not structured.empty:
        cols=[c for c in metric_cols if c.endswith('expected_response_correct') or c.endswith('absolute_error') or c=='q3_contribution_mae' or c=='q4_correct']
        structured[['case_id','condition','strategy','repeat',*cols]].to_csv(out/'numerical_and_task_scores.csv',index=False)
    if not task.empty:
        summary=task.groupby(['condition','strategy','question','answerable']).agg(n=('request_id','size'),answered=('answer_status',lambda x:(x=='answered').sum()),abstained=('answer_status',lambda x:(x=='abstain').sum()),correct_abstention_rate=('correct_abstention','mean'),unnecessary_abstention_rate=('unnecessary_abstention','mean'),unsupported_answer_proxy_rate=('unsupported_answer_proxy','mean')).reset_index()
        summary.to_csv(out/'answerability_summary.csv',index=False)
    print(f'Evaluated {len(successful)}/{len(manifest)} successful requests; P0 and Q5 require manual review.')
    return df

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results/pilot_v3_2'); evaluate(p.parse_args().out)
