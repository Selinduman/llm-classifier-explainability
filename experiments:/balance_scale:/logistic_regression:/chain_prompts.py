"""P4: four independent requests with actual unverified predecessor outputs."""
import json
from prompts import PROPERTIES,obj,STR,NUM,either,enum,QUESTIONS,DEFINITIONS,EVIDENCE_RULE,ATTR
from model_settings import CLASSIFIER
LR=CLASSIFIER=='logistic_regression'; INT={'type':'integer'}
STAGE_QUESTIONS={1:['q1'],2:['q2','q3','q4','q6a','q7','q8'],3:['q6b'],4:['q5']}
STAGE_SCHEMAS={s:obj({q:PROPERTIES[q] for q in qs}) for s,qs in STAGE_QUESTIONS.items()}
def extend(s,fields): STAGE_SCHEMAS[s]=obj({**STAGE_SCHEMAS[s]['properties'],**fields})
extend(1,{'model_understanding':obj(dict(preprocessing=STR,learned_parameter_types=STR,decision_function=STR,reference_score=either(NUM),probability_transformation=STR,decision_threshold=either(NUM),positive_class=either(INT),score_scale=STR))})
extra={'transformed_terms':either({'type':'array','items':obj({'term_id':STR,'transformed_value':NUM})}),'all_feature_contributions':either({'type':'array','items':ATTR})} if LR else {}
extend(2,{**extra,'reference_score':either(NUM),'reconstructed_class':either(enum('left','right')),'consistent_with_given_prediction':either(enum('yes','no'))})
extra3={'modified_feature_contribution':either(ATTR)} if LR else {'modified_paths':PROPERTIES['q2']['properties']['answer'],'modified_leaf_scores':PROPERTIES['q3']['properties']['answer']}
extend(3,{'modified_score':PROPERTIES['q7']['properties']['answer'],'modified_class_1_probability':either(NUM),**extra3})
def block(k,v): return k+'\n'+(v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False))
def build_stage(stage,io,artifacts,intervention,previous):
    assert len(previous)==stage-1
    names=('training_code','inference_code','global_evidence') if stage in (1,4) else ('global_evidence',)
    blocks=[] if stage==1 else [block('INPUT AND PREDICTION',io)]
    blocks += [block(n.upper(),artifacts[n]) for n in names]+[block(f'PREVIOUS LLM OUTPUT — STAGE {i} (UNVERIFIED)',v) for i,v in enumerate(previous,1)]
    tasks={1:'Identify the classifier and describe fitted preprocessing, learned parameter types, decision function, reference score (intercept/base margin), probability transformation, threshold, positive class and score scale. No customer is supplied.',2:'Reconstruct the original numerical prediction independently. Report the reference score, reconstructed class and agreement with the supplied prediction. Do not copy the class as a substitute for computation.'+(' Compute every transformed term and all original-feature contributions.' if LR else ' Traverse every tree and report ordered paths and selected leaf scores.'),3:'Modify only the specified raw input feature, keep the same fitted model and do not retrain. Report modified score and class-1 probability.'+(' Report the modified feature contribution.' if LR else ' Report all modified tree paths and leaf scores.'),4:'Explain the ORIGINAL prediction in clear natural language. Relate numerical evidence to the decision; distinguish model computations from causal claims. Counterfactual context belongs in notes.'}
    q=QUESTIONS.format(feature=intervention['feature_id'],old=intervention['original_value'],new=intervention['modified_value']); selected=STAGE_QUESTIONS[stage]; task=tasks[stage]+'\n\n'+'\n\n'.join(part for part in q.split('\n\n') if part.split('.',1)[0].lower() in selected)
    blocks += [block('TASK',task+'\nTreat prior outputs as unverified. Correct errors where evidence permits.'),EVIDENCE_RULE]
    if stage!=1: blocks.append(DEFINITIONS)
    blocks.append('Return only the fields in this stage JSON schema. No external tools or additional evidence.')
    return '\n\n'.join(blocks)
