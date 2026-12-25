# Network Intrusion Detection with Audited AI Explanations

[![tests](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/bkenneal/network-attack-detection/actions/workflows/tests.yml)

This project detects network attacks in 2.1 million traffic records, traces most
of its own "false alarms" to 68,562 mislabeled records in a benchmark dataset,
and audits an AI assistant that explains each alert to a security analyst.

By [bkenneal](https://github.com/bkenneal)
· Python, scikit-learn, PyTorch, SHAP, Claude API

![Attacks caught before and after fixing the labels](figures/fig_label_fix.png)

## What I found

**The model's false alarms were real attacks.** At a 0.1% false-alarm rate, the
random forest raised 330 alerts on traffic the dataset calls benign. 328 of them
were port scans, almost all run by an infected machine inside the network.
The dataset's authors [describe these scans in later documentation](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html),
but the release used here labels all 68,562 scan flows as benign.

**Fixing the labels changed the conclusions.** On the released labels, the random
forest looked better than the neural network, and port numbers looked essential.
With the scans labeled as attacks and every model retrained, both catch over
99.9% of attacks at a 0.1% false-alarm rate, with or without ports. Logistic
regression still trails at 77 to 79%.

**The result holds on later traffic.** Trained on the first 80% of each day's
traffic in each class and tested on the last 20%, the random forest catches 99.9%.

**Port scans it has never seen are a gamble, and a simple count catches them.** I
left whole attack types out of training. Botnet traffic was still caught (98% at
about 1% false alarms, from one training run). Port scan results depended on which 200 random trees made
up the forest, so the table gives the middle 90% of 100 redraws of those trees:

| Caught at 1% false alarms, scans left out of training | Friday scans | Thursday scans |
| --- | --- | --- |
| Random forest, no ports | 11% to 90% | 20% to 94% |
| Random forest, all features | 7% to 56% | 4% to 83% |
| No ports, repeated flows removed from training | 48% to 82% | 10% to 99% |
| No ports, plus a count of ports each machine contacted | 1% to 3% | 2% to 36% |
| **That count alone, as a rule with no model** | **99.8%** | **99.9%** |

The rule flags a machine that contacts more than about 10 ports in a minute. The
count did not help inside the forest, probably because almost no attack in the
remaining training data has a high one. So the better design is the model for
attacks it was trained on, plus the rule for scans. At 0.1% false alarms the
forest catches under 2% of either scan, and the rule catches 97% and 55%.

On the released labels, DDoS, DoS Hulk and FTP brute force were all caught when
left out, but similar attacks remained in training.

**A low false-alarm rate can still flood an analyst.** If 1 flow in 10,000 were
an attack, only about 10% of alerts at a 0.1% false-alarm rate would be real. At
0.01% it is about half.

**AI explanations follow the model, right or wrong.** Claude wrote 50 alert
reports using only the model's top six SHAP features. All 50 cited only allowed
features, and 299 of 300 citations had the right direction. The 16 reports that
seemed to describe harmless traffic as an attack were right, because those were
the mislabeled scans. But for 10 attacks the model missed, all 10 reports
explained the attack away as likely benign.

## Try the demo

![The demo opens with one infected computer's traffic: a quiet day, then a port scan the dataset labels harmless](figures/demo.png)

Download [`demo/index.html`](demo/index.html) and open it in a browser. It tells
the whole story for a general reader: the data, the mislabeled scans, what changed
after the fix, the rule that catches new scans, and what the AI got right and
wrong. Then you triage 50 saved alerts yourself and see the answers.

## How it works

1. **Data.** The [corrected CICIDS2017](https://intrusion-detection.distrinet-research.be/WTMC2021/tools_datasets.html)
   release, not the original, whose flow construction and labels
   [contain errors](https://lirias.kuleuven.be/retrieve/713070). 0.189% of rows
   were removed in cleaning.
2. **Label fix.** `src/dataset.py` applies the authors' later rules for the
   Thursday scans.
3. **Leakage control.** IP addresses, flow IDs and timestamps are never
   features. Every model is trained with ports and protocol (75 features) and
   without (72).
4. **Models.** Logistic regression, random forest, and a PyTorch network with
   weighted cross-entropy or focal loss.
5. **Evaluation.** Alert thresholds are chosen on half of the benign test flows
   and measured on the other half, repeated 200 times.
6. **Explanation.** SHAP values go to Claude under a fixed output schema, then
   automated checks look for uncited features, invented IPs, ports or CVEs, and
   wrong directions.

## Limitations

- **One lab network.** Scores this high say the lab attacks are easy to separate,
  not that the model would do this well on a real network.
- **The scan rule was tested on two fast scans.** Each came mostly from one machine.
  A slow scan, or one spread over many machines, would stay under the limit.
- **"Later traffic" is later the same day.** Each attack type ran on only one or
  two days, so a test on a different week is not possible with this dataset.
- **Only the Thursday scans were relabeled.** The authors' newer release has other
  label changes that are not applied here.
- **The AI reports were written for the original model**, before the label fix.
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

`requirements-lock.txt` lists the exact original environment (Python 3.14).
Saved metrics are in `results/`, with earlier versions in `results/history/`.

## AI assistance

Claude (Anthropic) helped draft the original code scaffolding. It later found the
labeling problem, ran the retraining, and wrote the command-line scripts, tests
and this README. Claude also writes the alert
reports this project evaluates.
