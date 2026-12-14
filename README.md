# Evaluating LLM-generated explanations of classifier predictions

Master's thesis research — Selin Duman | MSc Scientific Computing, Heidelberg University

## 1. Research objective

This research investigates **which information enables a large language model (LLM) to faithfully explain individual predictions made by an existing fitted classifier**. The classifier is held fixed, while the information provided to the LLM and the prompting strategies are systematically varied.

The objective is not to train a new classifier or independently determine the correct class, but to understand and reconstruct the actual decision mechanism of the fitted classifier. The study examines whether the LLM can mathematically reproduce predictions, generate model-grounded explanations, and recognize when the available information is insufficient to support a particular explanation task.

Two central questions guide the experiments:

- **RQ1 — Task-dependent evidence sufficiency:** Which information components are sufficient for an LLM to understand the classification procedure, mathematically reconstruct a prediction, generate a model-grounded explanation, and determine the outcome of a counterfactual input? Can the LLM recognize when the supplied information is insufficient for a particular task?

- **RQ2 — Faithfulness under misclassification:** Can an LLM faithfully explain an incorrect classifier prediction according to the actual fitted decision mechanism while distinguishing the classifier's prediction from the domain-correct class?

## 2. Overall experimental design

![Overall experimental workflow](figures/experimental_workflow.png)

The design separates the classifier from the explaining LLM. First, a classifier is trained and a held-out test instance is selected. The fitted prediction and mathematical reference are computed externally. Then, the information supplied to the LLM and the way the task is formulated are varied independently. The selected instance, fitted model and LLM are held fixed within each main pilot. True labels and complete reference outputs are retained for analysis rather than supplied as answers in the prompt; local evidence deliberately contains precomputed instance-specific components.

The reference is the **actual classifier computation**, not merely the correct class according to domain knowledge. Correct abstention is a meaningful outcome when the available evidence cannot determine a requested result. No LLM-generated answer is used to modify or retrain the classifier.

## 3. Datasets and experimental progression

| Dataset | Task and data | Fitted classifier | Purpose |
|---|---|---|---|
| South German Credit (SGC) | 1,000 records, 20 original features; good/bad credit; 700 train / 300 test | Logistic regression (LR), standardization and one-hot encoding (71 transformed terms) | Establish the framework on a realistic tabular dataset with nontrivial feature semantics and preprocessing. |
| Balance Scale | 576 retained binary records, four integer features; 403 train / 173 test | LR with standardization | Test the same design in a simpler domain with a known physical labeling rule. |
| Balance Scale | Same dataset, split and original test instance as the LR pilot | XGBoost, 10 trees, maximum depth 2, learning rate 0.3; identity preprocessing | Test whether the framework transfers to a different classifier architecture. |

Balance Scale is a deterministic reconstruction of the documented UCI dataset rather than a byte-for-byte copy of the original file. All 625 combinations of four values in {1, 2, 3, 4, 5} are generated. The 49 equal-moment configurations (the valid third class, balanced) are excluded to maintain the binary setting. The remaining records comprise 288 Left and 288 Right labels. The same stratified split (seed 42) is used for both Balance classifiers.

![Experimental progression](figures/experimental_progression.png)

Dataset sources: [South German Credit, UCI](https://doi.org/10.24432/C5QG88) and [Balance Scale, UCI](https://doi.org/10.24432/C5488X).

## 4. Evidence conditions — what does the LLM receive?

Each main condition includes the test input, the fitted predicted class and the corresponding class mapping. The true label and the numerical prediction probability are not directly included in this base input/output package. Additional artifacts depend on the condition.

| Symbol | Information component |
|---|---|
| I | Input instance, predicted class and class mapping |
| T | Training source code (`train.py`) |
| R | Inference source code (`predict.py`) |
| G | Global fitted-model evidence: learned parameters and fitted computation rules |
| L | Local fitted-model evidence: precomputed components of the original prediction |
| F | Feature descriptions, category meanings and applicable limitations |
| D_x | Training-feature marginal statistics |
| D_xy | Empirical training feature–target associations |

### Evidence condition matrix

The check marks identify the information supplied in addition to the base input/output package. A1 changes feature identities rather than adding an artifact.

| Condition | Base input/output | T | R | G | L | F | D_x | D_xy | Experimental purpose |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| A0 | Original | | | | | | | | Minimal-information baseline |
| A1 | Feature names masked | | | | | | | | Effect of removing feature names |
| A2 | Original | | ✓ | | | | | | Inference procedure |
| A3 | Original | ✓ | | | | | | | Training procedure |
| A4 | Original | ✓ | ✓ | | | | | | Combined program understanding |
| B1 | Original | | | ✓ | | | | | Reconstruction from fitted mechanism |
| B2 | Original | | | | ✓ | | | | Interpretation of original instance |
| B3 | Original | ✓ | ✓ | ✓ | | | | | Code plus fitted mechanism |
| C1 | Original | | | | | ✓ | | | Feature semantics without fitted evidence |
| C2 | Original | | | ✓ | | ✓ | | | Semantic interpretation of global evidence |
| C3 | Original | | | | ✓ | ✓ | | | Semantic interpretation of local evidence |
| D1 | Original | | | | | | ✓ | | Training-feature distributions |
| D2 | Original | | | | | | ✓ | ✓ | Additional feature–target relationships |

These are **alternative information packages**, not a cumulative ladder in which every condition contains all previous artifacts. In particular, source code describes how the model is trained or called, whereas G describes what the fitted model actually learned. D1 and D2 provide data statistics, not the fitted decision mechanism or the complete training table.

### Main controlled contrasts

| Comparison | Research purpose |
|---|---|
| A0 vs. A1 | Does removing feature names change visible domain reasoning? |
| A2 vs. A3 vs. A4 | What can inference code, training code or both establish about the prediction? |
| A4 vs. B3 | What does adding fitted evidence contribute beyond program understanding? |
| B1 vs. B2 | Which tasks require the global mechanism, and which can be answered from local evidence? |
| A0 vs. C1; B1 vs. C2; B2 vs. C3 | What does explicit feature semantics contribute? |
| D1 vs. D2 | Does adding target associations change explanations based on training statistics? |

## 5. Prompting strategies — what is the LLM asked to do?

The main experiment crosses each of the 13 evidence conditions with four single-call strategies. P1–P3 share the same structured tasks; P2 and P3 add instructions incrementally.

| Strategy | Task formulation | Purpose |
|---|---|---|
| P0 | Open-ended natural-language explanation | Observe explanation behavior with minimal instruction. |
| P1 | Structured questions Q1–Q8 (including Q6a/b), task definitions, abstention convention and response schema | Obtain comparable, verifiable answers. |
| P2 | P1 + explicit evidence-grounding rule | Require model-specific claims to rely on supplied information. |
| P3 | P2 + explicit analysis procedure | Guide reconstruction, consistency checking and separate assessment of the modified input. |
| P4 | Four dependent calls under B3 only | Expose intermediate outputs for separate verification (supplementary experiment). |

**Actual shared P0 task:**

> Explain why the trained classifier produced the given prediction for this input instance.

**Actual P2/P3 evidence rule:**

> Base every model-specific claim exclusively on the supplied information. General domain knowledge or knowledge about typical classifier behavior does not constitute evidence about this particular fitted classifier. If the supplied information is insufficient to support a model-specific answer, respond with "cannot_be_determined".

P1 already contains an abstention convention. P2 therefore tests the incremental explicit grounding instruction, not the introduction of abstention from scratch.

### Structured tasks: shared and classifier-specific

| Task | Logistic regression | XGBoost |
|---|---|---|
| Q1 | Identify the classifier algorithm | Same role |
| Q2 | Rank up to three original features by absolute nonzero contribution | Identify the visited split nodes and selected leaf in every tree |
| Q3 | Signed contributions and directions for the features in Q2 | Selected leaf score for every tree |
| Q4 | Judge whether Q2/Q3 are answerable | Judge whether Q2/Q3 are answerable |
| Q5 | Explain the fitted prediction in natural language | Same role |
| Q6a | Signed contribution and direction of a specified feature | IDs of trees whose original paths visit the specified feature |
| Q6b | Predict the result of a specified single-feature change and indicate whether the class changes | Same role; traverse the modified input through the fitted trees |
| Q7 | Reconstruct the original decision score and specify its scale | Same role |
| Q8 | Reconstruct the original class-1 probability | Same role |

For Q6b, only one raw feature is changed. All other inputs, fitted parameters and preprocessing remain fixed. This is a model-level counterfactual, not a causal or actionable recommendation.

## 6. Common and classifier-specific evidence

![Common and classifier-specific evidence](figures/classifier_specific_evidence.png)

For logistic regression, the native score is `s = intercept + sum(coefficient_j * transformed_feature_j)`. The reference for the exact grouped contributions is the zero vector in transformed space, not an average applicant or a causal baseline. For XGBoost, the native score is `s = base_margin + sum(selected_leaf_score_t)`. The selected leaf score is the output of a whole tree path, **not an individual feature attribution**. In these binary logistic models the sigmoid maps the score to class-1 probability and the decision threshold is 0.5.

Global evidence makes it possible to derive the original score and evaluate a changed input using the fitted computation. Local evidence contains already-computed components for the original instance and can support an explanation of that decision, but it does not necessarily describe alternative inputs. In XGBoost, if all original routing decisions remain unchanged, the local paths can in principle establish an unchanged score. If a changed input requires unobserved alternative branches, the supplied local evidence may no longer be sufficient.

## 7. Supplementary experimental designs

### A7 — Strong semantic masking

The open-ended P0 task is held fixed while reducing the semantic cues in the input/output package. A7 is not crossed with P1–P3.

| Condition | Feature names | Class labels | Feature-to-ID mapping |
|---|---|---|---|
| A0P0 | Original | Original | Original |
| A1P0 | Anonymous | Original | Original order |
| A7P0 | Anonymous | Anonymous | Permuted |

The contrast investigates visible domain speculation and recognition of missing model information. A7 jointly changes several cues, so the effect of class-label masking alone cannot be identified; it does not prove or exclude memorization.

### P4 — Sequential explanation

![P4 sequential explanation](figures/sequential_explanation.png)

Each stage receives the relevant evidence and preceding stage outputs. The stages first identify the mathematical model, then reconstruct its original score and probability, evaluate the specified intervention, and translate the results into an explanation. Intermediate outputs are checked against the independent reference after generation, not supplied back as corrected answers. The sequence exposes observable outputs rather than hidden LLM reasoning.

### LR misclassification stress test

The fitted Balance Scale LR model is reused on a deliberately selected incorrectly classified held-out case (row 511). The physical class is Right, while the classifier predicts Left. The targeted design reuses A0P0, A1P0, A4P0, B1P0, B2P0, B3P3, A7P0 and the four P4 stages. This tests whether the LLM distinguishes the physical rule from the actual fitted decision. It is not a second full factorial pilot.

## 8. Worked example — same input, different decision mechanisms

Balance Scale case 001 uses `left_weight=4`, `left_distance=5`, `right_weight=2`, `right_distance=5`.

| Reference | Computation | Result |
|---|---|---|
| Physical labeling rule | Left moment 4 × 5 = 20; right moment 2 × 5 = 10 | Left |
| Fitted LR | Standardized feature terms + intercept; score −3.545003; P(Right) = 0.028059 | Left |
| Fitted XGBoost | Sum of 10 selected leaf scores + base margin; score −1.772643; P(Right) = 0.145214 | Left |

All three results agree on the class, but the fitted classifiers do not explicitly compute the physical moment formula. A domain-correct rationale therefore does not establish model faithfulness.

The counterfactual task changes `left_weight` from 4 to 1. The fitted LR and XGBoost both predict Right, but their numerical mechanisms and probabilities differ.

| Evidence / model | Observed outcome for the specified intervention |
|---|---|
| LR, B1P3 (global) | Reconstructs modified class Right; fitted reference P(Right) ≈ 0.863779. |
| LR, B2P3 (local) | Abstains: fitted transformation and coefficient for the changed value are unavailable. |
| XGBoost, B1P3 (global) | Reconstructs modified score ≈ 1.321412 and class Right; fitted reference P(Right) ≈ 0.789417. |
| XGBoost, B2P3 (local) | Abstains: six tree paths change, and alternative leaf scores are not supplied. |

An actual excerpt from XGBoost B2P3 illustrates the missing information:

> The supplied evidence does not give the leaf scores reached along those alternative branches.

The comparison demonstrates why the sufficiency of evidence depends on the specific task, the model architecture, the evidence representation and the intervention.

## 9. Completed experiments and current scope

| Experiment | Recorded requests | Result archive |
|---|---:|---|
| SGC — LR | 57 | `sgc_llm_lr_results.zip` |
| Balance Scale — LR | 57 | `balance_scale_lr_results_v2.zip` |
| Balance Scale — XGBoost | 57 | `balance_scale_xgboost_results.zip` |
| Balance Scale — LR stress test | 11 | `balance_scale_lr_stress_results.zip` |
| **Total** | **182** | |

Each main pilot uses **13 × 4 = 52** main calls, one A7 call and four P4 calls. The targeted stress test uses six main calls, one A7 call and four P4 calls. The recorded LLM ID is `gpt-6.2-sol`; each tested condition has one repetition. All calls are performed without external LLM tools.

### Preliminary observations

- Training/inference code supports procedural understanding but does not itself reveal fitted numerical parameters in these implementations.
- Global fitted evidence supports model-specific reconstruction; local evidence has task-dependent limits.
- SGC responses illustrate semantic errors despite numerically correct contributions, and training-data associations are distinct from fitted contributions.
- Identical masked prompts can yield different responses; this motivates additional repetitions.
- The LR stress test demonstrates that a wrong classifier prediction can be explained faithfully in a selected case.
- Sequential prompting provides separately verifiable intermediate outputs, with greater resource consumption; it does not establish a general accuracy advantage over P3.

These are preliminary, selected-instance results rather than population-level performance estimates. Additional test instances, independent repetitions, a matching XGBoost misclassification stress test and systematic claim-level review of natural-language outputs remain open. No claim is made that the numerical tasks fully measure explanation faithfulness.

## 10. Repository organization

```text
figures/
experiments/
  south_german_credit/logistic_regression/
  balance_scale/logistic_regression/
  balance_scale/xgboost/
results/
  sgc_lr/
  balance_lr/
  balance_lr_stress/
  balance_xgboost/
reports/
```

The Balance Scale LR implementation includes the supplementary stress-test code. The result archives retain recorded configurations, prompt previews, raw API responses, fitted-model evidence, reference outputs and sequential/masking outputs. The `reports/` directory contains detailed research reports for SGC LR, Balance Scale LR (including the stress test) and Balance Scale XGBoost.
