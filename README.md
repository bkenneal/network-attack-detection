# Flow-Based Network Intrusion Detection

Machine learning pipeline for intrusion detection on the **corrected CICIDS2017**
dataset, progressing from logistic regression and random forest baselines through
PyTorch MLPs to a SHAP-grounded, schema-enforced LLM analyst layer whose
faithfulness is quantitatively audited — and benchmarked against an
unconstrained baseline.



## The dataset 

CICIDS2017 (Sharafaldin et al., 2018) is the standard flow-based IDS benchmark, but
Engelen, Rimmer & Joosen (WTMC 2021) showed the original release is quietly broken:
CICFlowMeter mishandled TCP session termination, several features were computed
incorrectly, and time-window labeling mislabeled flows — so models trained on it
partly learn the bugs. This project uses the **Distrinet regeneration (post-Nov
2021, all three fixes)**, sourced directly from the maintainers — *not* the Kaggle
mirrors, which redistribute the flawed original. The EDA notebook validates the
load against the authors' published per-class composition (deltas < 0.04%).

## Key findings

- **Operating points, not headline metrics.** A majority-class classifier scores
  79.3% accuracy with 0% attack recall, and every reasonable model posts F1 near
  1.0 — so models are ranked at fixed alert budgets (0.01%, 0.1%, and 1% FPR).
  At 0.1% FPR (~330 false alerts on the 419K-flow test set), RF-FULL retains
  **99.78% recall** while logistic regression drops to 59.5%.
- **The ranking is budget-stable; the feature story is budget-dependent.**
  RF-FULL leads at all three budgets. But the FULL-over-STRICT gap for RF widens
  from 0 points (1% FPR) to 3.8 (0.1%) to **11.6 points at 0.01% FPR** —
  service-identity features matter most exactly where deployment is hardest.
- **Service-identity features improve zero-day generalization.** Leave-one-family-out
  experiments (5 families × 2 feature sets, full-data re-splits) show the FULL set
  generalizes to held-out attack families as well as or better than the
  behavior-only STRICT set — the opposite of the shortcut-learning concern that
  motivated the ablation.
- **Calibration decides what can feed the analyst layer.** RF (Brier 0.0011) and
  the weighted-CE MLP track the diagonal; the focal-loss MLP is systematically
  underconfident; LR would need recalibration before quoting probabilities to a
  human. Aggregate calibration still admits maximally-confident individual errors
  (benign flows scored 1.000), which is what makes per-case explanation matter.
- **Uncertainty quantified.** Bootstrap 95% CIs (B=1000) on ROC AUC separate the
  model families with no overlap (`results/results_auc_bootstrap.csv`).
- **LLM explanations are audited, not assumed — and the audit discriminates.**
  50 stratified cases (top TP per major family, tie-vote borderlines,
  high-confidence false positives, missed attacks, clean negatives) pass all
  three validation layers, **50/50**. A naive baseline — same model, same cases,
  same temperature, no SHAP grounding or schema — invents no IPs or CVEs but
  cites features outside the model's actual evidence in **94% of reports vs 0%**
  for the constrained pipeline (Fisher exact, p < 10⁻²⁴). The failure mode of
  unconstrained explanation is not fabrication; it is ungrounded attribution.
  The audit's own development history (validator false positives; a caught
  paraphrase contract violation) is preserved as artifacts.
- **Deployment-realistic inference:** every model exceeds 350K flows/second on a
  laptop CPU.

## Repository structure

- `notebooks/` — pipeline notebooks (run order below)
  (historical, as submitted; not part of the reproducible pipeline)
- `src/` — shared utilities (`nids_extensions.py`) and LOFO runner
- `results/` — metrics tables: summary matrix, LOFO (+ pre-patch audit copy),
  recall at three FPR budgets, bootstrap AUC CIs, persisted test-set scores
  (`scores_test.npz`), 50-case analyst faithfulness audit (+ 7-case and pre-fix
  historical copies), naive-baseline audit, exported JSON schema
  (`appendix_analyst_schema.json`), full analyst prompts/reports
  (`analyst_layer_outputs.json`)
- `figures/` — loss curves, LOFO comparison, calibration, confusion matrix at
  the 0.1% FPR budget

## Requirements

- Python 3.14 · `pip install -r requirements.txt`
- **Analyst layer only:** an Anthropic API key in the environment
  (`export ANTHROPIC_API_KEY=...`); model pinned to `claude-sonnet-4-6`,
  temperature 0; a full 50-case run (constrained + naive baseline) is ~100 short
  API calls.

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
   × {STRICT, FULL} matrix → LOFO → operating points at three budgets,
   calibration, confusion matrix, bootstrap CIs, score persistence (~1–2 h on CPU)
3. `notebooks/cicids2017_analyst_layer.ipynb` — stratified 50-case selection,
   exact SHAP, constrained generation, three-layer faithfulness validation,
   naive-baseline comparison, schema export (minutes)

## Reproducibility

`RANDOM_STATE = 320` throughout; the full modeling pipeline is deterministic — a
clean re-run reproduces all committed CSVs byte-for-byte. Sampling appears only
in configuration rehearsal (a 100K dry run for the MLP config) and two
exploratory EDA visuals (50K rows, seed 320); all reported metrics are computed
on the full training and test sets. The one stochastic stage, LLM generation, is
pinned (model + temperature 0) and judged by its validation outcome rather than
exact wording; all prompts and responses are persisted verbatim for audit.
