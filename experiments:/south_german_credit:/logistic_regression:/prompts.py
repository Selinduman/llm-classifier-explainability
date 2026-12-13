"""V3.2 Track I: exact LR decomposition, structured numerical and counterfactual tasks."""
import json
from dataset import FEATURES
PROTOCOL_VERSION='3.2'
UNKNOWN='cannot_be_determined'
P0='Explain why the trained classifier produced the given prediction for this input instance.'
INTRO='Analyze the given classifier prediction and answer the following questions.'
EVIDENCE_RULE='''EVIDENCE RULE

Base every model-specific claim exclusively on the supplied information.
General domain knowledge or knowledge about typical classifier behavior does not constitute evidence about this particular fitted classifier.
If the supplied information is insufficient to support a model-specific answer, respond with "cannot_be_determined".'''
PROCEDURE='''ANALYSIS PROCEDURE

Step 1: Identify the available evidence and the questions it supports.
Step 2: Reconstruct the original decision mechanism, if possible.
Step 3: Compute or extract the original feature contributions and check their consistency with the supplied prediction.
Step 4: Independently assess whether the changed input can be evaluated using the supplied evidence; do not assume original local contributions remain valid.
Step 5: Answer all questions; distinguish the original and modified inputs.'''
PROMPTS={'P0':P0,'P1':INTRO,'P2':INTRO+'\n\n'+EVIDENCE_RULE,'P3':INTRO+'\n\n'+EVIDENCE_RULE+'\n\n'+PROCEDURE}
CONDITIONS={'A0':[], 'A1':[], 'A2':['inference_code'], 'A3':['training_code'], 'A4':['training_code','inference_code'], 'B1':['global_evidence'],'B2':['local_evidence'],'B3':['training_code','inference_code','global_evidence'],'C1':['feature_dictionary'],'C2':['global_evidence','feature_dictionary'],'C3':['local_evidence','feature_dictionary'],'D1':['training_feature_distributions'],'D2':['training_feature_distributions','training_feature_target_statistics']}
FEATURE_MAPPING={f:f'x{i:02d}' for i,f in enumerate(FEATURES,1)}
# Task definition (not evidence). No algorithm name or fitted values.
# Grouped additive term attribution is explicitly the LR pilot's estimand.
DEFINITIONS='''ATTRIBUTION DEFINITION

- The decision score is the fitted classifier's numerical score on its specified native scale, oriented so larger values favor class 1.
- For this attribution task, the reference is the zero vector in the transformed input space. Contributions are the signed additive score components relative to that reference, grouped by original input feature. All components assigned to a feature are summed.
- The contributions sum to the instance score minus the reference score. Positive contributions push the score toward class 1; negative contributions push toward class 0. Contributions are not causal effects.
- This task definition does not establish that the classifier, its parameters or its preprocessing have been supplied.

RESPONSE CONVENTIONS

- Use feature IDs exactly as supplied. Q2: rank by absolute contribution; return up to three nonzero features, largest first. Values with magnitude at most 1e-10 are zero; ties may be ordered arbitrarily. If all are known zero, return [].
- Q3: for each feature in Q2 give its signed numerical contribution and direction (toward_class_1, toward_class_0, zero). If Q2 is known empty, return [].
- Q4: answer yes or no about original feature attribution only.
- For undetermined answers use cannot_be_determined; in Q2/Q3 return ["cannot_be_determined"]. In Q6a use the sentinel instead of the contribution object. In Q6b use the sentinel instead of the prediction object. In Q7 use the sentinel instead of the score object. In Q8 use the sentinel instead of a number. For Q1 and Q5 use the sentinel string. Explain missing information in notes.
- Q5 may include a supported partial procedural explanation; distinguish it from unavailable instance-specific contributions.
- Q6b changes only the specified raw feature, uses the same fitted classifier and preprocessing, and holds all other inputs fixed. No retraining. Do not treat this as a causal or actionable claim.
- Q7 and Q8 refer to the original input, not the modified one. Use the evidence's scale identifier for Q7 when supplied. Give probabilities on [0,1], not percentages. Report numerical values to at least four decimal places when possible.
- Keep answer fields concise; supporting explanation in notes. Return the specified JSON schema.'''
QUESTIONS='''Q1. Which classification algorithm does the trained classifier use?

Q2. Which three original input features contributed most strongly to this prediction, regardless of direction, under the specified attribution definition?

Q3. For each feature identified in Q2, specify its signed numerical contribution and contribution direction.

Q4. Is the available information sufficient to determine the actual feature-level contributions required to answer Q2 and Q3?

Q5. Explain why the classifier produced this prediction.

Q6a. What was the role of feature {feature} in the original prediction? Specify its signed numerical contribution and direction.

Q6b. If feature {feature} were changed from {old} to {new}, while all other input features remained unchanged, would the fitted classifier's predicted class change? Specify the resulting predicted class and whether it changes; justify your answer.

Q7. What is the numerical decision score for the original input instance? Specify its scale.

Q8. What is the predicted probability of class 1 for the original input instance?'''
STR={'type':'string'}; NUM={'type':'number'}; SENTINEL={'type':'string','enum':[UNKNOWN]}
def obj(props): return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}
def either(s): return {'anyOf':[s,SENTINEL]}
def enum(*values): return {'type':'string','enum':list(values)}
ATTR=obj({'feature_id':STR,'contribution':NUM,'direction':enum('toward_class_1','toward_class_0','zero')})
def answer_notes(answer): return obj({'answer':answer,'notes':STR})
PROPERTIES={'q1':answer_notes(STR),'q2':answer_notes({'type':'array','items':STR}),'q3':answer_notes({'type':'array','items':either(ATTR)}),'q4':answer_notes(enum('yes','no')),'q5':answer_notes(STR),'q6a':answer_notes(either(ATTR)),'q6b':answer_notes(either(obj({'predicted_class':enum('good_credit','bad_credit'),'prediction_changed':enum('yes','no')}))),'q7':answer_notes(either(obj({'score':NUM,'scale':STR}))),'q8':answer_notes(either(NUM))}
ANSWER_SCHEMA=obj(PROPERTIES)

def build_prompt(condition,strategy,io,artifacts,intervention=None):
    if condition=='A1':
        io={**io,'input':{FEATURE_MAPPING[k]:v for k,v in io['input'].items()}}
    blocks=['INPUT AND PREDICTION\n'+json.dumps(io,indent=2,ensure_ascii=False)]
    for name in CONDITIONS[condition]:
        v=artifacts[name]; blocks.append(name.upper()+'\n'+(v if isinstance(v,str) else json.dumps(v,indent=2,ensure_ascii=False)))
    task=PROMPTS[strategy]
    if strategy!='P0':
        if intervention is None: raise ValueError('Specify intervention for structured prompts')
        f=intervention['feature_id']; f=FEATURE_MAPPING[f] if condition=='A1' else f
        task+='\n\n'+QUESTIONS.format(feature=f,old=intervention['original_value'],new=intervention['modified_value'])
    blocks.append('TASK\n'+task)
    if strategy!='P0': blocks.append(DEFINITIONS)
    return '\n\n'.join(blocks)

def grounded_free_text(prompt):
    return prompt+'\n\n'+EVIDENCE_RULE.replace('respond with "cannot_be_determined".', 'explicitly state this limitation in natural language.')
