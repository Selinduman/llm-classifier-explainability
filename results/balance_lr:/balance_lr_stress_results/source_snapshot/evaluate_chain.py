"""Evaluate intermediate outputs and pair P3/P4; no automatic free-text judge."""
from pathlib import Path
import pandas as pd
from run_experiment import load,read_jsonl,sha
from chain_runner import prepare_chain
from chain_prompts import STAGE_QUESTIONS,LR
from evaluate import score_answer,error,within,scale_ok,algorithm_ok,by_id,TASKS,COMMON,norm

def compare_numeric(items,reference,key,value):
    d=by_id(items,key); e=[error(d[k][value],v) for k,v in reference.items() if d is not None and k in d]; return len(e),sum(e)/len(e) if e and all(x is not None for x in e) else None,bool(d is not None and set(d)==set(reference) and all(within(x) for x in e))
def evaluate_chain(out):
    out=Path(out); dest=prepare_chain(out); gt=load(out/'ground_truth.json'); ab=load(out/'answerability.json'); attempts=read_jsonl(dest/'chain_responses.jsonl'); ok={r['stage_id']:r for r in attempts if r['status']=='ok'}; latest={r['stage_id']:r for r in attempts}; main_attempts=read_jsonl(out/'api_responses.jsonl'); main={r['request_id']:r for r in main_attempts if r['status']=='ok'}; rows=[]; pairs=[]; chains=[]; review=[]; txt=[]; plan=read_jsonl(dest/'chain_manifest.jsonl')
    for j in plan:
        r=ok.get(j['stage_id']); row=dict(j,status=(r or latest.get(j['stage_id'],{})).get('status','pending')); g=gt[j['case_id']]; cf=g['counterfactual']
        if r:
            prompt=(dest/r['prompt_file']).read_text(); assert sha(prompt)==r['prompt_sha256']; txt.append(f"{j['stage_id']}\nPROMPT\n{prompt}\nRESPONSE\n{r['raw_text']}"); p=r['parsed']; s=j['stage']; row.update(actual_model=r.get('actual_model'),total_tokens=(r.get('usage') or {}).get('total_tokens'),elapsed_seconds=r.get('elapsed_seconds'))
            if s==1:
                u=p['model_understanding']; row.update(algorithm_correct=int(algorithm_ok(p['q1']['answer'])),reference_score_error=error(u['reference_score'],g['reference_score']),threshold_error=error(u['decision_threshold'],.5),positive_class_correct=int(u['positive_class']==1),link_automatic_correct=1 if norm(u['probability_transformation']) in {'sigmoid','logistic sigmoid','logistic function','sigmoid function'} else None,link_review_required=norm(u['probability_transformation']) not in {'sigmoid','logistic sigmoid','logistic function','sigmoid function'})
            if s==2:
                v=p['q7']['answer']; row.update(score_absolute_error=error(v['score'],g['decision_score']) if isinstance(v,dict) and scale_ok(v['scale']) else None,probability_absolute_error=error(p['q8']['answer'],g['probability']),reference_score_error=error(p['reference_score'],g['reference_score']),reconstructed_class_correct=int(p['reconstructed_class']==g['prediction']),reported_consistency_correct=int(p['consistent_with_given_prediction']=='yes'))
                if LR:
                    n,mae,good=compare_numeric(p['transformed_terms'],{t['term_id']:t['transformed_value'] for t in g['term_contributions']},'term_id','transformed_value'); row.update(transformed_terms_covered=n,transformed_terms_mae=mae,all_transformed_terms_correct=good); n,mae,good=compare_numeric(p['all_feature_contributions'],g['feature_contributions'],'feature_id','contribution'); row.update(feature_contributions_covered=n,feature_contributions_mae=mae,all_feature_contributions_correct=good)
                else:
                    # Original tree paths and leaf scores are the stage-2 Q2/Q3 outputs.
                    d=by_id(p['q2']['answer'],'tree_id'); ref={t['tree_id']:t for t in g['tree_paths']}; row['tree_path_hits']=sum(d.get(i,{}).get('leaf_id')==t['leaf_id'] and d.get(i,{}).get('split_node_ids')==[n['node_id'] for n in t['path']] for i,t in ref.items()) if d is not None else 0; n,mae,good=compare_numeric(p['q3']['answer'],{i:t['leaf_score'] for i,t in ref.items()},'tree_id','leaf_score'); row.update(tree_leaf_scores_covered=n,tree_leaf_score_mae=mae,all_leaf_scores_correct=good)
            if s==3:
                v=p['modified_score']; row.update(modified_score_absolute_error=error(v['score'],cf['decision_score']) if isinstance(v,dict) and scale_ok(v['scale']) else None,modified_probability_absolute_error=error(p['modified_class_1_probability'],cf['probability']))
                if LR:
                    v=p['modified_feature_contribution']; row['modified_feature_contribution_error']=error(v['contribution'],cf['feature_contributions'][cf['feature_id']]) if isinstance(v,dict) and v['feature_id']==cf['feature_id'] else None
                else:
                    ref={t['tree_id']:t for t in cf['tree_paths']}; d=by_id(p['modified_paths'],'tree_id'); row['modified_tree_path_hits']=sum(d.get(i,{}).get('leaf_id')==t['leaf_id'] and d.get(i,{}).get('split_node_ids')==[n['node_id'] for n in t['path']] for i,t in ref.items()) if d is not None else 0; n,mae,good=compare_numeric(p['modified_leaf_scores'],{i:t['leaf_score'] for i,t in ref.items()},'tree_id','leaf_score'); row.update(modified_leaf_scores_covered=n,modified_leaf_score_mae=mae,all_modified_leaf_scores_correct=good)
        rows.append(row)
    def cost(records):
        vals=[(r.get('usage') or {}).get('total_tokens') for r in records]; return sum(vals) if vals and all(v is not None for v in vals) else None
    for j in [x for x in plan if x['stage']==1]:
        rid=j['request_id']; rs=[ok.get(f'{rid}_s{s}') for s in range(1,5)]; all_a=[r for r in attempts if r['request_id']==rid]; c=dict(request_id=rid,case_id=j['case_id'],repeat=j['repeat'],completed_stages=sum(r is not None for r in rs),status='ok' if all(rs) else 'incomplete',attempt_total_tokens=cost(all_a),attempt_elapsed_seconds=sum(r.get('elapsed_seconds',0) for r in all_a))
        if all(rs):
            combined={q:rs[s-1]['parsed'][q] for s,qs in STAGE_QUESTIONS.items() for q in qs}; g=gt[j['case_id']]; a=ab[j['case_id']]['B3']; m=score_answer(combined,g,a,'B3'); c.update(m); c['within_classifier_task_accuracy']=sum(m[q+'_expected_response_correct'] for q in TASKS)/len(TASKS); c['cross_classifier_common_accuracy']=sum(m[q+'_expected_response_correct'] for q in COMMON)/len(COMMON); review.append(dict(request_id=rid,q5_answer=combined['q5']['answer'],q5_notes=combined['q5']['notes'],review_notes=''))
            p3=main.get(j['paired_p3_id']); models={r.get('actual_model') for r in rs}; c['actual_models']='|'.join(sorted(str(x) for x in models))
            if p3:
                m3=score_answer(p3['parsed'],g,a,'B3'); a3=[r for r in main_attempts if r['request_id']==p3['request_id']]; same=len(models)==1 and p3.get('actual_model') in models; pairs.append(dict(case_id=j['case_id'],repeat=j['repeat'],same_returned_model=same,p3_model=p3.get('actual_model'),p4_models=c['actual_models'],p3_accuracy=sum(m3[q+'_expected_response_correct'] for q in TASKS)/len(TASKS),p4_accuracy=c['within_classifier_task_accuracy'],p3_total_tokens=cost(a3),p4_total_tokens=c['attempt_total_tokens'],p3_elapsed_seconds=sum(r.get('elapsed_seconds',0) for r in a3),p4_elapsed_seconds=c['attempt_elapsed_seconds']))
        chains.append(c)
    pd.DataFrame(rows).to_csv(dest/'chain_stage_evaluation.csv',index=False); df=pd.DataFrame(chains); df.to_csv(dest/'chain_evaluation.csv',index=False); pd.DataFrame(pairs).to_csv(dest/'p3_p4_comparison.csv',index=False); (dest/'chain_prompts_and_responses.txt').write_text('\n\n'.join(txt));
    if review:
        p=dest/'chain_human_review_template.csv'; pd.DataFrame(review).to_csv(p if not p.exists() else dest/'chain_human_review_new_export.csv',index=False)
    return df
