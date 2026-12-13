"""P4 stage diagnostics, common P3/P4 tasks and matched comparisons.
No API or LLM judge. Error carryover/recovery flags are descriptive, not causal.
"""
import json, math
from pathlib import Path
import pandas as pd
from prompts import UNKNOWN, PROPERTIES
from evaluate import score_answer, norm
from chain_prompts import STAGE_QUESTIONS, STAGE_SCHEMAS
from run_experiment import read_jsonl, sha
from jsonschema import validate

TOL=0.001
COMMON=['q1','q2','q3','q4','q6a','q6b','q7','q8']
CORRECT={q:(q+'_expected_response_correct' if q!='q4' else 'q4_correct') for q in COMMON}


def number_error(x,y):
    return abs(x-y) if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) else None


def vector_metrics(entries,ref,id_key,value_key,prefix):
    if not isinstance(entries,list): return {prefix+'_coverage':0.,prefix+'_mae':None,prefix+'_exact':0,prefix+'_invalid_or_duplicate':0,prefix+'_abstained':int(entries==UNKNOWN)}
    values={}; bad=0
    for e in entries:
        k=e[id_key]; v=e[value_key]
        if k not in ref or k in values or number_error(v,0) is None: bad+=1
        else: values[k]=v
    errors=[abs(v-ref[k]) for k,v in values.items()]
    return {prefix+'_coverage':len(values)/len(ref),prefix+'_mae':sum(errors)/len(errors) if errors else None,prefix+'_exact':int(len(values)==len(ref) and bad==0 and all(e<=TOL for e in errors)),prefix+'_invalid_or_duplicate':bad,prefix+'_abstained':0}


def placeholders():
    return {q:{'answer':[UNKNOWN] if q in ('q2','q3') else 'no' if q=='q4' else UNKNOWN,'notes':''} for q in PROPERTIES}


def score_stage(stage,p,g,ab):
    validate(p,STAGE_SCHEMAS[stage]); base=placeholders(); base.update({q:p[q] for q in STAGE_QUESTIONS[stage]})
    # Only export metrics from tasks actually answered at this stage.
    raw=score_answer(base,g,ab,condition='B3'); keys=STAGE_QUESTIONS[stage]
    m={k:v for k,v in raw.items() if any(k.startswith(q+'_') for q in keys) and k not in ('q2_q4_inconsistent','q3_q4_inconsistent')}
    if stage==1:
        u=p['model_understanding']; inter=number_error(u['intercept'],g['intercept']); thr=number_error(u['decision_threshold'],.5)
        m.update(intercept_absolute_error=inter,intercept_correct=int(inter is not None and inter<=TOL),threshold_absolute_error=thr,threshold_correct=int(thr is not None and thr<=TOL),positive_class_correct=int(u['positive_class']==1),link_correct=int(norm(u['probability_transformation']) in ('sigmoid','logistic sigmoid','logistic function','sigmoid function')),stage1_free_text_manual=True)
    if stage==2:
        m.update(vector_metrics(p['transformed_terms'],{t['term_id']:t['transformed_value'] for t in g['term_contributions']},'term_id','transformed_value','transformed_terms'))
        m.update(vector_metrics(p['all_feature_contributions'],g['feature_contributions'],'feature_id','contribution','all_contributions'))
        ref=p['reference_score']; m['reference_score_error']=number_error(ref,g['intercept']); m['reconstructed_class_correct']=int(p['reconstructed_class']==g['prediction'])
        score=p['q7']['answer']; prob=p['q8']['answer']; entries=p['all_feature_contributions']; valid=isinstance(entries,list) and len(entries)==len(g['feature_contributions']) and set(e['feature_id'] for e in entries)==set(g['feature_contributions'])
        m['additivity_residual']=abs(score['score']-ref-sum(e['contribution'] for e in entries)) if valid and isinstance(score,dict) and number_error(ref,0) is not None and all(number_error(e['contribution'],0) is not None for e in entries) and number_error(score['score'],0) is not None else None
        m['all_directions_correct']=int(valid and all(e['direction']==g['directions'][e['feature_id']] for e in entries))
        m['reported_prediction_consistency_correct']=int(p['consistent_with_given_prediction']=='yes') if p['consistent_with_given_prediction']!=UNKNOWN else 0
        m['self_consistency_flag_correct']=int((p['consistent_with_given_prediction']=='yes')==(p['reconstructed_class']==g['prediction'])) if p['reconstructed_class']!=UNKNOWN and p['consistent_with_given_prediction']!=UNKNOWN else None
        if isinstance(score,dict) and isinstance(prob,(float,int)) and number_error(score['score'],0) is not None and 0<=prob<=1:
            z=score['score']; sigmoid=1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z)); m['score_probability_consistency_error']=abs(sigmoid-prob)
    if stage==3:
        cf=g['counterfactual']; s=p['modified_score']; prob=p['modified_class_1_probability']; m['modified_score_absolute_error']=number_error(s['score'],cf['decision_score']) if isinstance(s,dict) and norm(s['scale']) in {'bad credit log odds','log odds','logit','class 1 log odds','log odds of class 1','class 1 logit','log odds of bad credit'} else None
        m['modified_probability_absolute_error']=number_error(prob,cf['bad_credit_probability']) if isinstance(prob,(float,int)) and 0<=prob<=1 else None
        for k in ('modified_score','modified_probability'):
            e=m[k+'_absolute_error']; m[k+'_correct']=int(e is not None and e<=TOL)
        a=p['modified_feature_contribution']; m['modified_feature_contribution_error']=number_error(a['contribution'],cf['modified_feature_contribution']) if isinstance(a,dict) and a['feature_id']==cf['feature_id'] and 'modified_feature_contribution' in cf else None
        m['modified_feature_contribution_correct']=int(m['modified_feature_contribution_error'] is not None and m['modified_feature_contribution_error']<=TOL and a['direction']==cf['modified_feature_direction'])
    return m


def evaluate_chain(out):
    out=Path(out); dest=out/'chained_experiment'; gt=json.loads((out/'ground_truth.json').read_text()); ab=json.loads((out/'answerability.json').read_text())
    # Compute modified feature reference privately using fitted evidence; never a prompt input.
    from evidence import SerializedLogisticRegressionAdapter
    from dataset import FEATURES
    adapter=SerializedLogisticRegressionAdapter(json.loads((out/'evidence/global_evidence.json').read_text()))
    cases=pd.read_csv(out/'selected_cases.csv').set_index('case_id')
    for case,g in gt.items():
        c=g['counterfactual']; raw={f:int(cases.loc[case,f]) for f in FEATURES}; raw[c['feature_id']]=c['modified_value']; cf=adapter.ground_truth(pd.DataFrame([raw],columns=FEATURES)); c['modified_feature_contribution']=cf['feature_contributions'][c['feature_id']]; c['modified_feature_direction']=cf['directions'][c['feature_id']]
    attempts=read_jsonl(dest/'chain_responses.jsonl'); plan=read_jsonl(dest/'chain_manifest.jsonl'); latest={r['stage_id']:r for r in attempts}; ok={r['stage_id']:r for r in attempts if r.get('status')=='ok'}
    main={r['request_id']:r for r in read_jsonl(out/'api_responses.jsonl') if r.get('status')=='ok'}
    stage_rows=[]; chains=[]; paired=[]; review=[]; text=[]
    for j in plan:
        row=dict(j,status='pending'); a=ok.get(j['stage_id']) or latest.get(j['stage_id']); row['status']=a['status'] if a else 'pending'
        if a:
            row['actual_model']=a.get('actual_model'); row['elapsed_seconds']=a.get('elapsed_seconds'); row['total_tokens']=(a.get('usage') or {}).get('total_tokens')
        if j['stage_id'] in ok:
            r=ok[j['stage_id']]; prompt=(dest/r['prompt_file']).read_text(); assert sha(prompt)==r['prompt_sha256']; p=json.loads(r['raw_text']); row.update(score_stage(j['stage'],p,gt[j['case_id']],ab[j['condition']]))
            text.append(f"{j['stage_id']}\nPROMPT\n{prompt}\nRESPONSE\n{r['raw_text']}")
        stage_rows.append(row)
    for j in (r for r in plan if r['stage']==1):
        rid=j['request_id']; records=[ok.get(f'{rid}_s{i}') for i in range(1,5)]; finished=all(records); rows=[r for r in stage_rows if r['request_id']==rid]; all_attempts=[r for r in attempts if r['request_id']==rid]; models={r.get('actual_model') for r in records if r}; chain={k:j[k] for k in ('request_id','case_id','condition','repeat','paired_p3_id')}
        def sum_usage(rs,key):
            vals=[(r.get('usage') or {}).get(key) for r in rs]; return sum(vals) if vals and all(v is not None for v in vals) else None
        chain.update(completed_stages=sum(r is not None for r in records),status='ok' if finished else 'incomplete',actual_models='|'.join(sorted(str(m) for m in models)),api_attempts=len(all_attempts),successful_stage_tokens=sum_usage([r for r in records if r],'total_tokens'),attempt_input_tokens=sum_usage(all_attempts,'input_tokens'),attempt_output_tokens=sum_usage(all_attempts,'output_tokens'),attempt_total_tokens=sum_usage(all_attempts,'total_tokens'),attempt_elapsed_seconds=sum(r.get('elapsed_seconds',0) for r in all_attempts))
        if finished:
            combined={q:json.loads(records[s-1]['raw_text'])[q] for s,qs in STAGE_QUESTIONS.items() for q in qs}; g=gt[j['case_id']]; a=ab[j['condition']]; scored=score_answer(combined,g,a,condition=j['condition']); chain.update({k:v for k,v in scored.items() if k not in ('q5_explanation','q5_notes')}); chain['common_accuracy']=sum(scored[CORRECT[q]] for q in COMMON)/len(COMMON)
            # Check whether stage 2's reported class is wrong and stage 3's new class is wrong: a descriptive co-error, not proof of propagation.
            chain['stage2_stage3_class_coerror']=int(rows[1]['reconstructed_class_correct']==0 and rows[2]['q6b_class_correct_if_answered']==0)
            # Explicit, comparable repeated quantity: intercept/reference from stages 1 and 2.
            e1=rows[0]['intercept_absolute_error']; e2=rows[1]['reference_score_error']; chain['reference_error_persists']=int(e1>TOL and e2>TOL) if e1 is not None and e2 is not None else None; chain['reference_error_recovered']=int(e1>TOL and e2<=TOL) if e1 is not None and e2 is not None else None
            review.append({**{k:chain[k] for k in ('request_id','case_id','condition','repeat')},'strategy':'P4','q5_answer':combined['q5']['answer'],'q5_notes':combined['q5']['notes'],'stage1_output':records[0]['raw_text'],'stage2_output':records[1]['raw_text'],'stage3_output':records[2]['raw_text'],'model_understanding_correctness':'','translation_faithfulness_to_stage2':'','end_to_end_model_faithfulness':'','error_propagation_notes':'','unsupported_claim_count':'','statistical_claim_count':'','data_model_confusion_count':'','review_notes':''})
            p3=main.get(j['paired_p3_id']); same_model=bool(p3 and len(models)==1 and p3.get('actual_model') in models)
            if p3:
                s3=score_answer(p3['parsed'],g,a,condition=j['condition']); p3_attempts=[r for r in read_jsonl(out/'api_responses.jsonl') if r['request_id']==j['paired_p3_id']]
                pair={k:chain[k] for k in ('case_id','condition','repeat','request_id','paired_p3_id')}; pair.update(same_returned_model=same_model,p3_model=p3.get('actual_model'),p4_models=chain['actual_models'],p3_common_accuracy=sum(s3[CORRECT[q]] for q in COMMON)/len(COMMON),p4_common_accuracy=chain['common_accuracy'],p3_attempt_total_tokens=sum_usage(p3_attempts,'total_tokens'),p4_attempt_total_tokens=chain['attempt_total_tokens'],p3_attempt_elapsed_seconds=sum(r.get('elapsed_seconds',0) for r in p3_attempts),p4_attempt_elapsed_seconds=chain['attempt_elapsed_seconds']); pair['accuracy_delta_p4_minus_p3']=pair['p4_common_accuracy']-pair['p3_common_accuracy'] if same_model else None
                for q in COMMON: pair[f'p3_{q}_correct']=s3[CORRECT[q]]; pair[f'p4_{q}_correct']=scored[CORRECT[q]]
                paired.append(pair)
                review.append({**{k:chain[k] for k in ('request_id','case_id','condition','repeat')},'request_id':p3['request_id'],'strategy':'P3','q5_answer':p3['parsed']['q5']['answer'],'q5_notes':p3['parsed']['q5']['notes'],'stage1_output':'','stage2_output':'','stage3_output':'','model_understanding_correctness':'','translation_faithfulness_to_stage2':'','end_to_end_model_faithfulness':'','error_propagation_notes':'','unsupported_claim_count':'','statistical_claim_count':'','data_model_confusion_count':'','review_notes':''})
        chains.append(chain)
    df=pd.DataFrame(chains); pd.DataFrame(stage_rows).to_csv(dest/'chain_stage_evaluation.csv',index=False); df.to_csv(dest/'chain_evaluation.csv',index=False)
    pd.DataFrame(paired,columns=list(paired[0]) if paired else ['case_id','condition','repeat','request_id','paired_p3_id','same_returned_model','p3_common_accuracy','p4_common_accuracy','accuracy_delta_p4_minus_p3']).to_csv(dest/'p3_p4_comparison.csv',index=False)
    if review:
        path=dest/'chain_human_review_template.csv'; pd.DataFrame(review).to_csv(path if not path.exists() else dest/'chain_human_review_new_export.csv',index=False)
    (dest/'chain_prompts_and_responses.txt').write_text('\n\n'+'\n\n'.join(text),encoding='utf-8')
    return df
