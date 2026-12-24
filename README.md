# Network Intrusion Detection with Audited AI Explanations

[![tests](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml)

This project detects network attacks in 2.1 million traffic records, tests
whether the detector holds up on attack types it has never seen, and audits an
AI assistant that explains each alert to a security analyst.

By [bkenneal](https://github.com/bkenneal)
· Python, scikit-learn, PyTorch, SHAP, Claude API

![Attacks caught at three false-alarm budgets](figures/fig_recall_by_alert_budget.png)

## What I found

**The best model catches 99.8% of attacks at a 0.1% false-alarm rate.** That is
a random forest using all features. The better neural network catches 97.2% and logistic
regression 59.6% at the same rate. Accuracy would hide this gap, because
calling everything benign already scores 79.3%.

**A low false-alarm rate can still flood an analyst.** If 1 flow in 10,000 were
an attack, only about 9% of this model's alerts at that setting would be real.
Tightening to a 0.01% false-alarm rate raises that to about 49% and still
catches 97.8% of attacks.

**Unseen attacks are caught only when they resemble known ones.** I removed one
attack family at a time from training. The model still caught essentially all
DDoS, DoS Hulk and FTP brute-force traffic, but only 20% of port scans. Without
port and protocol features, port scans fell to 1.5% and botnet traffic from 96%
to 6.8%.

![Detection of attack families left out of training](figures/fig_lofo_strict_vs_full.png)

**AI explanations can be faithful to the model and still wrong.** Claude wrote
50 alert reports using only the model's top six SHAP features. All 50 cited only
allowed features and 299 of 300 cited features had the right direction. But when
the model raised a false alarm, the report defended it: all 10 false-alarm
reports told the analyst to isolate the host. Checking an explanation against
the model does not check the model.

## How it works

1. **Data.** The [corrected CICIDS2017](https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html)
   release, not the original, whose flow construction and labels
   [contain errors](https://lirias.kuleuven.be/retrieve/713070). Class counts
   were checked against the published ones, and 0.189% of rows were removed.
2. **Leakage control.** IP addresses, flow IDs and timestamps are never
   features. Every model is trained twice: with ports and protocol (FULL, 75
   features) and without (STRICT, 72).
3. **Models.** Logistic regression, random forest, and a PyTorch network with
   weighted cross-entropy or focal loss, on a stratified 80/20 split.
4. **Evaluation.** Alert thresholds are chosen on half of the benign test flows
   and measured on the other half, repeated 200 times.
5. **Explanation.** SHAP values go to Claude under a fixed output schema, then
   automated checks look for uncited features, invented IPs, ports or CVEs, and
   wrong directions.

## Limitations

- **One lab network, random split.** Flows from the same attack session can land
  in both train and test, so the headline recall is optimistic. A test on later
  traffic has not been run.
- **Some "unseen" families have close relatives in training.** Other DoS attacks
  remain when DoS Hulk is left out, and SSH brute force remains when FTP is.
- **Botnet detection may depend on a port number.** Destination port 8080 was the
  strongest feature in the one botnet case I explained, so the 96% may not
  transfer to another network.
- **Mid-range scores overstate risk.** Of flows scored 0.4 to 0.5, 14% were
  attacks ([chart](figures/fig_calibration_rf_full.png)). The reports quoted
  these scores as calibrated.
- **The unconstrained AI baseline is not a fair contest.** It cited features
  outside the top six in 47 of 50 reports, but it was shown 40 features and never
  told which six mattered.

## Run it

The checks below use saved results, so they need no dataset or API key:

```bash
pip install -r requirements.txt
pytest                             # unit tests
python src/operating_points.py     # recall at each false-alarm budget
python src/audit_reports.py        # re-audit the 50 AI reports
python src/run_lofo.py --plot-only # redraw the unseen-attack chart
```

To rebuild everything, download the corrected CICIDS2017 CSVs into `data/` (or
set `CICIDS_DIR`), then run the notebooks in order:

| Notebook | What it does | Time on a laptop |
| --- | --- | --- |
| [01_eda_and_split](notebooks/01_eda_and_split.ipynb) | Checks and cleans the data, makes the split | minutes |
| [02_modeling](notebooks/02_modeling.ipynb) | Trains and compares the models, tests unseen attacks | 1 to 2 hours |
| [03_analyst_layer](notebooks/03_analyst_layer.ipynb) | Generates and checks the AI reports (needs `ANTHROPIC_API_KEY`) | minutes |

`requirements-lock.txt` lists the exact original environment (Python 3.14).
Saved metrics are in `results/`, with earlier versions in `results/history/`.

## AI assistance

Claude (Anthropic) helped draft the original code scaffolding, and later the
command-line scripts, tests and this README. Claude also writes the alert
reports this project evaluates.
