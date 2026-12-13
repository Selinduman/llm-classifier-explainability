# Evidence-conditioned LLM explanations of classifier predictions

**V3.2 + A7 | South German Credit | Logistic regression pilot**

This research prototype studies which information components enable an LLM to explain an individual prediction of a fitted classifier. It separates procedural understanding, numerical reconstruction, interpretation of instance-specific evidence, semantic interpretation, and recognition of insufficient evidence. The current implementation is binary logistic regression; extension to other classifiers is a research objective, not an implemented result.

## Quick start (Google Colab)

1. Open `south_german_credit_llm_experiment_v3_2_A7_GitHub_NoSmoke.ipynb` in a fresh runtime. No earlier experiment ZIP is required.
2. Run Sections 0–7.1, then Sections 9–10 (Section 8 is omitted). Section 9 defaults to `REUSE_V2=False` and downloads the official dataset, unless a local input file is provided. Inspect the generated reference and prompts before making API requests.
3. Set `OPENAI_API_KEY` as a Colab secret with notebook access, or set it in the local environment. Select `API_MODEL` in Section 11 (or set `OPENAI_MODEL`). The historical requested model is `gpt-6.2-sol`; use a model available to your account. All paid switches are **False** by default.
4. Set `RUN_API=True` for the main experiment. Set `RUN_A7_API=True` for the separate A7 supplement and `RUN_CHAIN_API=True` for the optional P4 chain. Run these sections in order. With `*_LIMIT=None`, all remaining requests are processed. Use a fresh output directory for changed configurations; completed successful requests are reused on reruns.
5. Run the evaluation and export sections. The generated `results/` folder is excluded from version control by default. Keep the original API logs and prompt hashes together for reproducibility.

If UCI download fails, obtain the original dataset from the source below and set `DATA_PATH` to the downloaded raw `.asc` file or UCI ZIP. Optional replay of a previous fitted model requires a separate trusted historical archive and is not required for this release.

## Local Python usage

Install dependencies in a virtual environment. `requirements.txt` lists supported dependency ranges; `requirements-pilot.txt` records the core versions from the historical run (not a complete environment lock). The historical Python version and API settings are in `pilot_configuration.json`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_experiment.py prepare --out results/pilot --n-cases 1 --repeats 1 --seed 42 --counterfactual-feature amount --counterfactual-value 16000
```

The preparation step does not make paid API requests. A local dataset path can be supplied with `--data`. After setting `OPENAI_API_KEY` securely in your shell and assigning `OPENAI_MODEL` to an available model identifier:

```bash
# The following API commands are paid; run only when intended.
python run_experiment.py api --out results/pilot --model "$OPENAI_MODEL" --max-output-tokens 4000
python evaluate.py --out results/pilot
python strong_masking.py prepare --out results/pilot --seed 42
python strong_masking.py api --out results/pilot --seed 42
python strong_masking.py report --out results/pilot --seed 42
```

Optional P4 chain (requires the main API configuration; finish the matching B3P3 request for paired comparison):

```bash
python -c "from chain_runner import prepare_chain; prepare_chain('results/pilot')"
python -c "from chain_runner import run_chain; run_chain('results/pilot')"
python -c "from evaluate_chain import evaluate_chain; evaluate_chain('results/pilot')"
```

## Experimental design

All main conditions include the selected input instance and predicted class, with masked names where specified.

| Condition | Additional information |
|---|---|
| A0 | None: original input/output only |
| A1 | Masked feature names |
| A2 | Inference code |
| A3 | Training code |
| A4 | Training and inference code |
| B1 | Global fitted model evidence |
| B2 | Local model evidence |
| B3 | Training and inference code plus global evidence |
| C1 | Feature descriptions |
| C2 | Global evidence plus feature descriptions |
| C3 | Local evidence plus feature descriptions |
| D1 | Training feature distributions |
| D2 | D1 plus empirical feature–target statistics |

P0 requests an open-ended explanation; P1 uses structured tasks; P2 adds evidence-grounding instructions; P3 adds task decomposition. The A7 supplement uses P0 only: anonymized feature and class names and a fixed feature permutation. It reuses the A0P0 and A1P0 responses. The optional P4 chain uses B3 only and separates understanding, calculation, counterfactual evaluation, and final explanation.

For one case and one repetition, the main design plans 52 requests, A7 adds one, and P4 adds four (57 total successful requests; retries may increase the number of calls). Neither A7 nor P4 is fully crossed with the main design.

## Source files

| File | Role |
|---|---|
| `dataset.py` | Dataset loading and feature dictionary |
| `train.py`, `predict.py` | Fitted pipeline and inference artifacts, also used as evidence |
| `evidence.py` | Evidence adapter, global/local representations and exact references |
| `training_statistics.py` | Training-only distribution and association statistics |
| `prompts.py` | Evidence conditions, prompt strategies and structured output schemas |
| `run_experiment.py` | Preparation, immutable prompt manifest and optional API execution |
| `evaluate.py` | Deterministic task scoring and manual-review exports |
| `strong_masking.py` | Separate A7 prompt, execution and report |
| `chain_prompts.py`, `chain_runner.py` | Four-stage sequential experiment |
| `evaluate_chain.py` | Stage diagnostics and paired P3/P4 evaluation |
| `pilot_configuration.json` | Historical run configuration and hashes, without responses or credentials |

## Reproducibility and interpretation

The Python research modules are preserved verbatim from the source used for the V3.2+A7 pilot. In particular, changing even comments or docstrings in `train.py` and `predict.py` may change the evidence text shown to the LLM. Notebook documentation and the default data-loading path have been revised for public use. Historical prompt hashes do not validate new responses: each new run creates its own manifest. Dependency versions and model availability may differ from the historical environment; identical API responses are not guaranteed.

The pilot used one fitted classifier, one test instance and one repetition. Exact LR contributions are defined relative to the zero transformed vector, not a causal or population baseline. Training associations are not model contributions. A1 versus A7 jointly changes class semantics and feature order; it cannot isolate the two effects. P4 exposes observable intermediate outputs at additional computational cost, not hidden reasoning. Natural-language claims require manual review; the original exact-string probability-link scoring in P4 may produce false negatives for expanded correct descriptions. These are known limitations; the experiment and evaluator are intentionally unchanged.

## Data and sharing

Dataset: South German Credit (UPDATE), UCI Machine Learning Repository, dataset 573. Source: https://doi.org/10.24432/C5QG88 . The loader downloads the original archive from UCI. No raw dataset, old replay archive, fitted model, API response log, private masking map, or thesis document is distributed with this source release. Consult the dataset's terms before redistributing it. No software license is assigned by this package; the repository owner should select a license only after confirming the applicable institutional and third-party requirements.
