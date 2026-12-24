"""
operating_points.py — alert thresholds chosen on one half of the test set and
measured on the other.

Picking a threshold on the same flows it is scored on flatters the result. This
script uses the persisted scores (results/scores_test.npz), so it needs neither
the dataset nor any retraining. Run it from anywhere:

    python src/operating_points.py

Writes:
    results/results_heldout_operating_points.csv
    results/results_precision_by_prevalence.csv
    results/results_reliability_rf_full.csv
    figures/fig_recall_by_alert_budget.png
    figures/fig_calibration_rf_full.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 320
ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0.0001, 0.001, 0.01)
PREVALENCES = (0.2069, 0.01, 0.001, 0.0001)   # first value is the test set's own


def threshold_for_budget(benign_scores: np.ndarray, budget: float) -> float:
    """Lowest observed score t such that `score > t` flags at most `budget`
    of the given benign flows. The strict inequality keeps the budget honest
    when many flows share one score, as random forest vote shares do."""
    if not 0 < budget < 1:
        raise ValueError("budget must be between 0 and 1")
    scores = np.asarray(benign_scores)
    k = len(scores) - 1 - int(budget * len(scores))   # index in ascending order
    return float(np.partition(scores, k)[k])


def heldout_operating_points(y, scores, budgets=BUDGETS, n_splits=200,
                             seed=RANDOM_STATE) -> pd.DataFrame:
    """Repeat: choose thresholds on a random half's benign flows, then measure
    FPR and recall on the other half. Reports the median and the 2.5-97.5
    percentile range over the splits."""
    y, scores = np.asarray(y), np.asarray(scores)
    benign, attack = scores[y == 0], scores[y == 1]
    rng = np.random.default_rng(seed)
    out = {b: [] for b in budgets}
    for _ in range(n_splits):
        mask = rng.random(len(benign)) < 0.5
        # Attacks play no part in choosing the threshold, but only the
        # evaluation half is scored so both rates come from the same half.
        attack_eval = attack[rng.random(len(attack)) < 0.5]
        benign_eval = benign[~mask]
        for b in budgets:
            t = threshold_for_budget(benign[mask], b)
            out[b].append(((benign_eval > t).mean(), (attack_eval > t).mean()))
    rows = []
    for b, pairs in out.items():
        fpr, rec = np.array(pairs).T
        rows.append({
            "budget_fpr": b,
            "heldout_fpr_median": np.median(fpr),
            "recall_median": np.median(rec),
            "recall_p2.5": np.percentile(rec, 2.5),
            "recall_p97.5": np.percentile(rec, 97.5),
        })
    return pd.DataFrame(rows)


def precision_at_prevalence(recall: float, fpr: float, prevalence: float) -> float:
    """Bayes' rule: share of alerts that are real attacks at a given base rate."""
    tp, fp = recall * prevalence, fpr * (1 - prevalence)
    return tp / (tp + fp) if tp + fp else 0.0


def reliability_table(y, scores, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed attack share in equal-width score bins."""
    y, scores = np.asarray(y), np.asarray(scores)
    bins = np.minimum((scores * n_bins + 1e-9).astype(int), n_bins - 1)
    g = pd.DataFrame({"bin": bins, "p": scores, "y": y}).groupby("bin")
    t = g.agg(flows=("y", "size"), mean_predicted=("p", "mean"),
              observed_attack_share=("y", "mean")).reset_index()
    t.insert(0, "bin_low", t.pop("bin") / n_bins)
    return t


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.load(ROOT / "results" / "scores_test.npz")
    y = data["y"]
    frames = []
    for name in sorted(k for k in data.files if k != "y"):
        r = heldout_operating_points(y, data[name])
        r.insert(0, "model", name)
        frames.append(r)
    ops = pd.concat(frames, ignore_index=True)
    ops.round(5).to_csv(ROOT / "results" / "results_heldout_operating_points.csv",
                        index=False)

    prev = pd.DataFrame([
        {"model": r.model, "budget_fpr": r.budget_fpr, "attack_prevalence": p,
         "precision": precision_at_prevalence(r.recall_median,
                                              r.heldout_fpr_median, p)}
        for r in ops[ops.model == "RF-FULL"].itertuples() for p in PREVALENCES])
    prev.round(4).to_csv(ROOT / "results" / "results_precision_by_prevalence.csv",
                         index=False)

    rel = reliability_table(y, data["RF-FULL"])
    rel.round(4).to_csv(ROOT / "results" / "results_reliability_rf_full.csv",
                        index=False)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    styles = {"RF-FULL": ("#1b5e9b", "-", "Random forest, all features"),
              "RF-STRICT": ("#1b5e9b", "--", "Random forest, no ports or protocol"),
              "MLP-focal-FULL": ("#c8641b", "-", "Neural network, all features"),
              "LR-FULL": ("#5f6b76", "-", "Logistic regression, all features")}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, (color, ls, label) in styles.items():
        d = ops[ops.model == name]
        ax.errorbar(d.budget_fpr, d.recall_median,
                    yerr=[d.recall_median - d["recall_p2.5"],
                          d["recall_p97.5"] - d.recall_median],
                    color=color, ls=ls, marker="o", capsize=3, label=label)
    ax.set_xscale("log")
    ax.set_xticks(BUDGETS, ["0.01%", "0.1%", "1%"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlabel("False-alarm budget (share of benign flows flagged)")
    ax.set_ylabel("Attacks caught")
    ax.set_title("Attacks caught at a fixed false-alarm budget", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_recall_by_alert_budget.png", dpi=160)

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], color="#9aa3ab", ls="--", lw=1)
    ax.text(0.30, 0.36, "perfect calibration", color="#5f6b76", rotation=43,
            fontsize=9, ha="center", va="center")
    ax.plot(rel.mean_predicted, rel.observed_attack_share, color="#1b5e9b", marker="o")
    ax.set_xlabel("Model's stated P(attack)")
    ax.set_ylabel("Share that were attacks")
    ax.set_title("Mid-range scores overstate risk (RF-FULL)", loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_calibration_rf_full.png", dpi=160)

    print(ops.round(4).to_string(index=False))
    print(prev.round(4).to_string(index=False))
    print(rel.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
