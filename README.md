# Flow-Based Network Intrusion Detection

Machine learning pipeline for intrusion detection on the corrected
CICIDS2017 dataset (Distrinet regeneration), progressing from logistic
regression and random forest baselines through a PyTorch MLP to a
SHAP + LLM analyst explanation layer.

## Key findings
- Service-identity features drive a measurable gap between FULL and
  STRICT feature sets at strict operating points (LOFO experiments)
- Quantile-based thresholds fail silently on point-mass score
  distributions; detection reported at achieved operating points
- RF and MLP-wCE are well-calibrated (Brier 0.0011–0.0041); the focal
  model is systematically underconfident; LR needs recalibration

## Repository structure
- `notebooks/` — EDA scaffold → modeling & evaluation → analyst layer (run in that order)
- `src/` — shared utilities (`nids_extensions.py`) and LOFO runner (`run_lofo.py`)
- `results/` — metrics tables: LOFO, recall@FPR, calibration, analyst faithfulness
- `figures/` — calibration, LOFO comparison, and MLP loss curves

## Data
Data files are not included due to size. Download the corrected
CICIDS2017 regeneration (Distrinet) and place the train/test files in
the project root. The setup cell converts CSV to parquet once.

## Reproducibility
- `RANDOM_STATE = 320`, stratified 80/20 split
- IPs and timestamps hard-excluded; scaler fit on inner-train only
- Environment: `pip install -r requirements.txt` (Python 3.14)
