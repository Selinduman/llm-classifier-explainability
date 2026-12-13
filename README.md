# Evaluating LLM-generated explanations of classifier predictions

Master's thesis research progress — Selin Duman, MSc Scientific Computing, Heidelberg University.

## Research objective

This project investigates which information is sufficient for a large language model to explain a particular fitted classifier prediction, and whether the model can faithfully explain incorrect predictions without substituting a domain-correct label. The target classifier is kept fixed; evidence conditions and prompting strategies are varied.

## Completed pilot experiments

| Experiment | Cases | Recorded API requests | Result archive |
|---|---:|---:|---|
| South German Credit — Logistic Regression | 1 | 57 | `sgc_llm_project_v3_2_a7.zip` |
| Balance Scale — Logistic Regression | 1 | 57 | `balance_scale_lr_results_v2.zip` |
| Balance Scale — LR misclassification stress test | 1 targeted case | 11 | `balance_scale_lr_stress_results.zip` |
| Balance Scale — XGBoost | 1 | 57 | `balance_scale_xgboost_results.zip` |

The main pilots use 13 evidence conditions with P0–P3, supplementary strong masking (A7/P0), and a four-stage sequential explanation (P4/B3). The stress test uses a subset of conditions and is not a second full factorial pilot. All four runs used the recorded model ID `gpt-6.2-sol` and one repetition. All 182 successful request records and their saved prompt hashes were verified for the supervisor update.

## Suggested repository structure

```text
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
presentations/
```

Place the clean code from these packages in the corresponding experiment folders:

- `sgc_v3_2_a7_github_no_smoke_tests.zip`
- `Balance_Scale_LR_Project_Focused_Stress_Test.zip` (includes main LR and stress-test notebooks)
- `Balance_Scale_XGBoost_Full_Project.zip`

Keep the original result archives unchanged. For convenient inspection, extract the result folders separately from the executable project files. Each run should retain its recorded configuration, fitted reference, prompt previews, raw API responses, strong masking and chain outputs, source snapshots and evaluation files. Do not overwrite original results during later evaluation revisions.

## Datasets

- South German Credit: UCI, DOI [10.24432/C5QG88](https://doi.org/10.24432/C5QG88). 1,000 records, 20 input features, 700/300 train/test split.
- Balance Scale: UCI, DOI [10.24432/C5488X](https://doi.org/10.24432/C5488X). Deterministic reconstruction of the documented 625 possible configurations; the 49 balanced configurations were excluded to retain the binary framework. Both Balance classifiers use the same 403/173 split of the 576 retained rows.

Review the dataset licenses and redistribution conditions before uploading data or raw result archives. This README is a proposed repository layout, not a claim that the repository has already been published.

## Current reports

- `Thesis_Chapters_3_4_V3_2_A7_Proofread_2.docx`
- `Balance_Scale_LR_Combined_Report_Revised.docx`
- `Balance_Scale_XGBoost_Research_Progress_Report.docx`
- `Supervisor_Research_Update_SGC_Balance_LR_XGBoost.pptx`

## Preliminary observations and limitations

The observed results distinguish procedural understanding from fitted-model reconstruction, domain-consistent reasoning from model-grounded explanation, and original-instance evidence from information needed for a modified input. Common evidence roles transfer from LR to XGBoost, while mathematical evidence representations are classifier-specific. Sequential prompting exposes additional intermediate outputs but does not establish a general accuracy advantage. The LR stress test provides a targeted example of faithful explanation under misclassification.

These are preliminary, single-instance pilots, not population-level performance estimates. A matching XGBoost misclassification stress test, additional cases and repetitions, and systematic review of free-text claims remain open.
