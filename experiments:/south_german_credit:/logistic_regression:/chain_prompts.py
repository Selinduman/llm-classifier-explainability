"""P4: four independent requests with explicit, uncorrected prior outputs.
Only B3 is enabled. No D1/D2 or feature dictionary is added to any stage.
"""
import json
from prompts import (obj, either, STR, NUM, PROPERTIES, ATTR, DEFINITIONS,
                     EVIDENCE_RULE, QUESTIONS, UNKNOWN, enum)

CHAIN_VERSION='1.0'
CHAIN_CONDITIONS=('B3',)
STAGES=('understand','calculate','counterfactual','explain')
STAGE_QUESTIONS={1:('q1',),2:('q2','q3','q4','q6a','q7','q8'),3:('q6b',),4:('q5',)}
SCORE=PROPERTIES['q7']['properties']['answer']
STAGE_SCHEMAS={
    1:obj({'q1':PROPERTIES['q1'], 'model_understanding':obj({
        'numerical_preprocessing':STR,'categorical_preprocessing':STR,
        'unknown_category_policy':STR,'learned_parameter_types':STR,
        'decision_function':STR,'intercept':either(NUM),
        'probability_transformation':STR,'decision_threshold':either(NUM),
        'positive_class':either({'type':'integer'}),'score_scale':STR})}),
    2:obj({**{q:PROPERTIES[q] for q in STAGE_QUESTIONS[2]},
        'transformed_terms':either({'type':'array','items':obj({'term_id':STR,'transformed_value':NUM})}),
        'all_feature_contributions':either({'type':'array','items':ATTR}),
        'reference_score':either(NUM),'reconstructed_class':either(enum('good_credit','bad_credit')),
        'consistent_with_given_prediction':either(enum('yes','no'))}),
    3:obj({'q6b':PROPERTIES['q6b'],'modified_score':SCORE,
        'modified_class_1_probability':either(NUM),'modified_feature_contribution':either(ATTR)}),
    4:obj({'q5':PROPERTIES['q5']})}


def block(title,value):
    return title+'\n'+(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False))


def build_stage(stage,io,artifacts,intervention,previous):
    """previous: exact raw response strings in order, never Python ground truth."""
    if stage not in STAGE_SCHEMAS or len(previous)!=stage-1:
        raise ValueError('Invalid stage or missing predecessor')
    # Deliberately whitelist only B3 artifacts, even if caller has other evidence.
    names=('training_code','inference_code','global_evidence') if stage in (1,4) else ('global_evidence',)
    blocks=[] if stage==1 else [block('INPUT AND PREDICTION',io)]
    blocks += [block(n.upper(),artifacts[n]) for n in names]
    for i,raw in enumerate(previous,1):
        blocks.append(block(f'PREVIOUS LLM OUTPUT — STAGE {i} (UNVERIFIED)',raw))
    if stage==1:
        task='''Analyze the supplied code and fitted model evidence before seeing an input instance.
Q1. Which classification algorithm does the trained classifier use?
Describe the numerical and categorical preprocessing, unknown category policy, learned parameter types, mathematical decision function, fitted intercept (if applicable), probability transformation, decision threshold, positive class, and score scale. Use cannot_be_determined for unavailable fields. Return the specified JSON.'''
    elif stage==2:
        task='''Reconstruct the original input's prediction. Use the supplied fitted model evidence and the previous model description; previous LLM outputs are unverified and may contain errors. Correct them if the supplied evidence supports doing so.
Compute each transformed term (using exact term_id), all grouped original-feature contributions (including zero contributions), reference score, decision score, class-1 probability, and reconstructed class. Check agreement with the supplied prediction. Do not copy the predicted class as a substitute for reconstruction.
'''
    elif stage==3:
        task='''Evaluate the modified input using the same fitted classifier and preprocessing. Earlier LLM results are unverified; check or correct them when possible. Change only the specified raw feature. No retraining.
Report the modified feature's signed grouped contribution, new decision score and scale, and new class-1 probability, in addition to Q6b. Use cannot_be_determined for quantities that cannot be computed.'''
    else:
        task='''Explain the original prediction in clear natural language (Q5). Use the model evidence and earlier outputs, but treat those outputs as unverified. Correct errors where supported. Identify important contributions, their directions, and their relation to the original decision. Do not introduce unsupported claims. Keep the original prediction explanation in q5.answer; any counterfactual context belongs in q5.notes and must not be confused with the original input. Distinguish model computations from causal claims.'''
    if stage in (2,3):
        f=intervention['feature_id']; q=QUESTIONS.format(feature=f,old=intervention['original_value'],new=intervention['modified_value'])
        selected=set(STAGE_QUESTIONS[stage]); task+='\n\n'+'\n\n'.join(part for part in q.split('\n\n') if part.split('.',1)[0].lower() in selected)
    blocks += [block('TASK',task), EVIDENCE_RULE]
    if stage!=1: blocks.append(DEFINITIONS)
    blocks.append('Return only the fields in this stage\'s JSON schema. The sentinel cannot_be_determined is permitted where specified. No external tools or new evidence.')
    return '\n\n'.join(blocks)
