# Network Intrusion Detection

Machine learning pipeline for intrusion detection on the **corrected CICIDS2017**
dataset, progressing from logistic regression and random forest baselines through
PyTorch MLPs to a SHAP-grounded, schema-enforced LLM analyst layer with
quantitative faithfulness validation.



## The dataset — and why "corrected" matters

CICIDS2017 (Sharafaldin et al., 2018) is the standard flow-based IDS benchmark, but
Engelen, Rimmer & Joosen (WTMC 2021) showed the original release is quietly broken:
CICFlowMeter mishandled TCP session termination, several features were computed
incorrectly, and time-window labeling mislabeled flows — so models trained on it
partly learn the bugs. This project uses the **Distrinet regeneration (post-Nov
2021, all three fixes)**, sourced directly from the maintainers — *not* the Kaggle
mirrors, which redistribute the flawed original. The dataset can be found here: https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html. The EDA notebook validates the
load against the authors' published per-class composition (deltas < 0.04%).

## Key findings

- **Operating points, not headline metrics.** A majority-class classifier scores
  79.3% accuracy with 0% attack recall, and every reasonable model posts F1 near
  1.0 — so models are ranked at fixed alert budgets. At 0.1% FPR (~420 false
  alerts on the 419K-flow test set), RF-FULL retains **99.78% recall** while
  logistic regression drops to 59.5%. The F1 ranking and the deployable ranking
  are not the same ranking.
- **Service-identity features improve zero-day generalization.** Leave-one-family-out
  experiments (5 families × 2 feature sets) show the FULL feature set, including
  ports and protocol, generalizes to held-out attack families as well as or better
  than the behavior-only STRICT set — the opposite of the shortcut-learning
  concern that motivated the ablation.
- **Calibration decides what can feed the analyst layer.** RF (Brier 0.0011) and
  the weighted-CE MLP (0.0037) track the diagonal; the focal-loss MLP is
  systematically underconfident; LR would need recalibration before its
  probabilities could be quoted to a human.
- **Uncertainty quantified.** Bootstrap 95% CIs (B=1000) on ROC AUC separate the
  model families with no overlap (`results/results_auc_bootstrap.csv`).
- **LLM explanations are audited, not assumed.** Every generated report passes a
  three-layer faithfulness validation (schema conformance, SHAP evidence
  whitelist, no invented IPs/CVEs/ports): **7/7 cases**, with the audit's own
  development history preserved as artifacts (see `results/`).
- **Deployment-realistic inference:** every model exceeds 350K flows/second on a
  laptop CPU.

## Repository structure

- `notebooks/` — pipeline notebooks (run order below)
  (historical, as submitted; not part of the reproducible pipeline)
- `src/` — shared utilities (`nids_extensions.py`) and LOFO runner
- `results/` — metrics tables: summary matrix, LOFO (+ pre-patch audit copy),
  recall@FPR, bootstrap AUC CIs, analyst faithfulness (+ pre-fix audit copy),
  full analyst prompts/reports (`analyst_layer_outputs.json`)
- `figures/` — loss curves, LOFO comparison, calibration, confusion matrix at
  the 0.1% FPR budget

## Requirements

- Python 3.14 · `pip install -r requirements.txt`
- **Analyst layer only:** an Anthropic API key in the environment
  (`export ANTHROPIC_API_KEY=...`); model pinned to `claude-sonnet-4-6`,
  temperature 0; a full run is ~7 short API calls.

## Data setup

Data files are not committed (size). Download the corrected CICIDS2017
(Distrinet regeneration) per-day CSVs and set `DATA_DIR` in the first cell of the
EDA notebook. The EDA notebook writes `train/test.csv.gz` to the project root;
the modeling notebook converts these to parquet once and reuses them.

## Pipeline run order

1. `notebooks/cicids2017_eda_scaffold.ipynb` — validation against published
   composition, quality audit (0.189% of rows removed, each removal reasoned),
   stratified 80/20 split with IPs/timestamps hard-excluded
2. `notebooks/cicids2017_modeling.ipynb` — dry run → {LR, RF, MLP-wCE, MLP-focal}
   × {STRICT, FULL} matrix → LOFO → operating points, calibration, confusion
   matrix, bootstrap CIs (~1–2 h on CPU)
3. `notebooks/cicids2017_analyst_layer.ipynb` — case selection, exact SHAP,
   constrained generation, three-layer faithfulness validation (minutes)

## Reproducibility

`RANDOM_STATE = 320` throughout; the full modeling pipeline is deterministic, a
clean re-run reproduces all committed CSVs byte-for-byte. The one stochastic
stage, LLM generation, is pinned (model + temperature 0) and judged by its
validation outcome rather than exact wording; all prompts and responses are
persisted verbatim for audit.
