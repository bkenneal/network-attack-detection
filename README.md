# Network Intrusion Detection with Audited AI Explanations

[![tests](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml)

This project detects network attacks in 2.1 million traffic records
and audits an AI assistant that explains each alert to a security analyst.

**[Open the live demo](https://bkenneal.github.io/network-attack-detection/demo/)**, no download needed.

- **Traced false alarms to 68,562 mislabeled records in a public benchmark.** 328 of the model's 330 "false alarms" were real port scans that the dataset labels benign.
- **A simple rule beat the random forest on unseen port scans.** At a 1% false-alarm rate, counting the ports each machine contacts caught over 99%. The forest caught anywhere from 4% to 94%, depending on its random trees.
- **AI reports explained away all 10 attacks the model missed.** In an audit of 50 reports, 299 of 300 citations matched the model's evidence, so a report can be faithful and still wrong.

By [bkenneal](https://github.com/bkenneal)
· Python, scikit-learn, PyTorch, SHAP, Claude API

## Try the demo

[![The demo opens with one infected computer's traffic: a quiet day, then a port scan the dataset labels harmless](figures/demo.png)](https://bkenneal.github.io/network-attack-detection/demo/)

[Open it in your browser](https://bkenneal.github.io/network-attack-detection/demo/) to walk through the full story (the data, the mislabeled scans, what changed after the fix, the rule that catches unseen scans, and what the AI got right and wrong) then triage 50 saved alerts yourself and check the answers. The page is one file, [`demo/index.html`](demo/index.html), so it also works offline.

## What I found

### 1. The "false alarms" led to 68,562 mislabeled attacks

At a 0.1% false-alarm rate, the random forest raised 330 alerts on traffic the dataset labels benign. **328 of them were real port scans**, almost all run by an infected machine inside the network. The dataset's authors [describe these scans in later documentation](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html), but the release used here labels all 68,562 scan flows as benign.

On the released labels, the random forest looked stronger than the neural network and port numbers looked essential. After relabeling those scans as attacks and retraining every model, with and without port/protocol features, both the random forest and neural network catch **>99.9%** of attacks at 0.1% false alarms (logistic regression trails at 77–79%). The result holds on later traffic too: trained on the first 80% of each day's traffic per class and tested on the last 20%, the random forest still catches **99.9%**.

![Attacks caught before and after fixing the labels](figures/fig_label_fix.png)

### 2. Unseen port scans are a gamble - a simple rule catches them

When entire attack families are held out of training, results split sharply. Botnet traffic was still caught (**98%** at ~1% false alarms, from one run), and on the released labels DDoS, DoS Hulk, and FTP brute force were all caught, though similar attacks remained in training.

Unseen port scans were much less reliable (tested on both the release-labeled **Friday scans** and the relabeled **Thursday scans**). Because recall swung wildly depending on which 200 trees were drawn, the table below reports the middle 90% across 100 redraws:

| Caught at 1% false alarms (scans held out of training) | Friday scans | Thursday scans |
| --- | --- | --- |
| Random forest, no ports | 11% to 90% | 20% to 94% |
| Random forest, all features | 7% to 56% | 4% to 83% |
| No ports, repeated flows removed from training | 48% to 82% | 10% to 99% |
| No ports, plus a per-machine port-count feature | 1% to 3% | 2% to 36% |
| **Port-count rule alone (no ML model)** | **99.8%** | **99.9%** |

The rule simply flags any machine contacting more than ~10 ports in a minute. Adding that feature inside the forest failed, likely because almost no remaining training attacks have a high port count, which points to a **hybrid design**: ML for known attack families plus a deterministic rule for scans. At a tighter 0.1% false-alarm rate, the forest catches **<2%** of either scan while the rule still catches **97%** (Friday) and **55%** (Thursday), with its limit raised to about 970 ports a minute.

### 3. Low false-alarm rates still flood analysts at real base rates

Even strong lab metrics hit the base-rate wall in production: if 1 in 10,000 flows is an attack, only **~10%** of alerts at a 0.1% false-alarm rate are real, rising to **~50%** at 0.01%.

### 4. AI explanations follow the model, right or wrong

Claude generated 50 alert reports restricted to each alert's top six SHAP features, audited automatically against the underlying values:
- **High faithfulness:** 50/50 reports cited only allowed features, and 299/300 citations matched the SHAP direction.
- **Vindicated "false alarms":** All 16 reports that flagged "benign" traffic as suspicious were actually right, they were the mislabeled port scans.
- **Rubber-stamping misses:** On 10 real attacks the model missed, all 10 reports explained the traffic away as likely benign.

## How it works

![Diagram of the project: the traffic is cleaned and three models are trained, then the work splits into fixing the mislabeled scans, testing unseen port scans, and auditing AI reports, and all three lead to the live demo](figures/how_it_works.png)

1. **Data.** Uses the [corrected CICIDS2017](https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html) release rather than the original, whose flow construction and labels [contain errors](https://lirias.kuleuven.be/retrieve/713070). Cleaning removes 0.189% of rows.
2. **Label fix.** [`src/dataset.py`](src/dataset.py) applies the dataset authors' later documentation rules to relabel the Thursday port scans.
3. **Leakage control.** IP addresses, flow IDs, and timestamps are excluded from features. Every model is trained both with ports and protocol (75 features) and without (72 features).
4. **Models.** Logistic regression, random forest, and a PyTorch neural network trained with weighted cross-entropy or focal loss.
5. **Evaluation.** Alert thresholds are chosen on half of the benign test flows and measured on the other half, repeated 200 times.
6. **Explanation & audit.** Top-6 SHAP values are passed to Claude under a fixed schema, then automated checks look for uncited features and invented IPs, ports, or CVEs ([notebook 03](notebooks/03_analyst_layer.ipynb)) and for wrong SHAP directions ([`src/audit_reports.py`](src/audit_reports.py)).

## Limitations

- **One lab network.** High scores show these lab attacks are separable, not that the model would perform the same on production network traffic.
- **Fast, single-host scans.** The port-count rule was tested on two fast scans coming mostly from one machine; a slow or distributed scan would stay under the threshold.
- **Same-day "later traffic."** Each attack family ran on only one or two days, so testing across different weeks is not possible with this dataset.
- **Thursday scans only.** The authors' newer release includes other label adjustments not applied here.
- **Pre-fix AI reports.** The 50 Claude alert reports were generated from the original model before the label fix.
- **Unfair unconstrained baseline.** The unconstrained AI baseline cited features outside the top six in 47 of 50 reports, but it was shown 40 features and never told which six mattered.

## Repository structure

- [`src/`](src/) - data loading and label fix (`dataset.py`), model training (`train_fixed_labels.py`), neural network and evaluation helpers (`nids_extensions.py`), held-out attack family tests (`run_lofo.py`), unseen-scan experiments (`port_scan_tests.py`), operating points (`operating_points.py`), AI report auditor (`audit_reports.py`), and demo builder (`build_demo.py`, `scan_day.py`)
- [`tests/`](tests/) - unit tests for the pipeline, audits, and demo generator (run in CI via [`.github/workflows/tests.yml`](.github/workflows/tests.yml))
- [`notebooks/`](notebooks/) - exploratory analysis, modeling, and AI analyst notebooks
- [`demo/`](demo/) - standalone interactive HTML walkthrough and alert triage demo
- [`results/`](results/) - saved metrics and score arrays for offline reproduction
- [`figures/`](figures/) - demo screenshot, project diagram (with its editable `.drawio` file), label-fix chart, and notebook 02 charts (which use the dataset's original labels)

## Run it

The quickstart below uses the saved results, so it needs **no dataset download or API key** (CI runs on Python 3.13; [`requirements-lock.txt`](requirements-lock.txt) records the full Python 3.14 environment):

```bash
git clone https://github.com/bkenneal/network-attack-detection.git
cd network-attack-detection
pip install -r requirements.txt

pytest                             # unit tests
python src/operating_points.py     # recall at each false-alarm budget
python src/audit_reports.py        # re-audit the 50 AI reports
python src/build_demo.py           # rebuild the demo page
```

To rebuild everything, download the corrected CICIDS2017 CSVs into `data/` (or
set `CICIDS_DIR`), then run the notebooks in order:

| Notebook | What it does | Time on a laptop |
| --- | --- | --- |
| [01_eda_and_split](notebooks/01_eda_and_split.ipynb) | Checks and cleans the data, makes the split | minutes |
| [02_modeling](notebooks/02_modeling.ipynb) | Trains and compares the models, tests unseen attacks | 1 to 2 hours |
| [03_analyst_layer](notebooks/03_analyst_layer.ipynb) | Generates and checks the AI reports (needs `ANTHROPIC_API_KEY`) | minutes |

The notebooks use the labels as released. To apply the label fix and retrain,
run `python src/train_fixed_labels.py` (about 100 minutes on four CPU cores).
`python src/port_scan_tests.py` repeats the port scan tests (about 35 minutes), and
`python src/scan_day.py` rebuilds the traffic charts in the demo (about a minute).

## AI assistance

I designed and built the core architecture and initial implementation of this project. To refine the workflow and polish the codebase, I used Claude (Anthropic) as a pair-programming assistant, which found the data-labeling bug, ran the retraining, and helped write the CLI scripts. Claude is also integrated into the pipeline to generate the alert reports that this system evaluates.
