"""
operating_points.py — alert thresholds chosen on one half of the test set and
measured on the other.

Picking a threshold on the same flows it is scored on flatters the result. This
script uses the saved scores in results/, so it needs neither the dataset nor
any retraining. Run it from anywhere:

    python src/operating_points.py

Writes:
    results/results_heldout_operating_points.csv
    results/results_family_recall.csv
    results/results_precision_by_prevalence.csv
    figures/fig_label_fix.png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 320
ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (0.0001, 0.001, 0.01)
PREVALENCES = (0.01, 0.001, 0.0001)
FAMILY_BUDGET = 0.001
RESULTS = ROOT / "results"
EVALUATIONS = {   # name -> saved scores
    "original labels, random split": "scores_test.npz",
    "fixed labels, random split": "scores_fixed_labels_random.npz",
    "fixed labels, later traffic": "scores_fixed_labels_time.npz",
}
HEADLINE = "fixed labels, random split"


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


def family_recall(families, y, scores, budget: float) -> pd.DataFrame:
    """Recall per attack family at one shared benign threshold."""
    y, scores = np.asarray(y), np.asarray(scores)
    hit = pd.Series(scores > threshold_for_budget(scores[y == 0], budget))[y == 1]
    g = hit.groupby(np.asarray(families)[y == 1])
    return (pd.DataFrame({"test_flows": g.size(), "recall": g.mean()})
            .rename_axis("family").reset_index())


def load_evaluations() -> dict[str, dict]:
    """Saved test scores for each evaluation: labels, families and model scores."""
    out = {}
    for name, filename in EVALUATIONS.items():
        with np.load(RESULTS / filename) as data:
            models = {k: data[k] for k in sorted(data.files)
                      if k not in ("y", "family", "family_names")}
            families = data["family_names"][data["family"]] if "family" in data.files else None
            out[name] = {"y": data["y"], "families": families, "models": models}
    return out


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    evals = load_evaluations()
    frames, families = [], []
    for name, e in evals.items():
        for model, scores in e["models"].items():
            r = heldout_operating_points(e["y"], scores)
            r.insert(0, "model", model)
            r.insert(0, "evaluation", name)
            frames.append(r)
            if e["families"] is not None and model.startswith("RF"):
                f = family_recall(e["families"], e["y"], scores, FAMILY_BUDGET)
                f.insert(0, "model", model)
                f.insert(0, "evaluation", name)
                families.append(f)
    every = pd.concat(frames, ignore_index=True)
    every.round(4).to_csv(RESULTS / "results_heldout_operating_points.csv", index=False)
    families = pd.concat(families, ignore_index=True)
    families.round(4).to_csv(RESULTS / "results_family_recall.csv", index=False)

    ops = every[every.evaluation == HEADLINE]
    prev = pd.DataFrame([
        {"model": r.model, "budget_fpr": r.budget_fpr, "attack_prevalence": p,
         "precision": precision_at_prevalence(r.recall_median,
                                              r.heldout_fpr_median, p)}
        for r in ops[ops.model == "RF-FULL"].itertuples() for p in PREVALENCES])
    prev.round(4).to_csv(RESULTS / "results_precision_by_prevalence.csv", index=False)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    names = {"RF-FULL": "Random forest", "RF-STRICT": "Random forest, no ports",
             "MLP-focal-FULL": "Neural network",
             "MLP-focal-STRICT": "Neural network, no ports",
             "LR-FULL": "Logistic regression",
             "LR-STRICT": "Logistic regression, no ports"}
    recall = (every[every.budget_fpr == FAMILY_BUDGET]
              .pivot(index="model", columns="evaluation", values="recall_median")
              .loc[list(names)[::-1]])
    before, after = recall["original labels, random split"], recall[HEADLINE]
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hlines(pos, before, after, color="#c5ccd3", lw=3, zorder=1)
    ax.scatter(before, pos, s=70, color="white", edgecolor="#5f6b76", linewidth=2,
               zorder=2, label="Dataset's labels")
    ax.scatter(after, pos, s=70, color="#1b5e9b", zorder=3, label="Scan labels fixed")
    for i, (x0, x1) in enumerate(zip(before, after)):
        if x1 - x0 > 0.01:
            ax.annotate(f"{x0:.1%}", (x0, i), xytext=(-9, 0), textcoords="offset points",
                        ha="right", va="center", color="#5f6b76", fontsize=10)
        ax.annotate(f"{x1:.1%}" if x1 < 0.9995 else ">99.9%", (x1, i), xytext=(9, 0),
                    textcoords="offset points", va="center", color="#1b5e9b", fontsize=10)
    ax.set_yticks(pos, [names[m] for m in recall.index])
    ax.set_xlim(0.5, 1.06)
    ax.set_xticks(np.arange(0.5, 1.01, 0.1))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Attacks caught at a 0.1% false-alarm rate (axis starts at 50%)")
    ax.set_title("Fixing the port scan labels closes most of the gap", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "fig_label_fix.png", dpi=160)
    plt.close(fig)

    print(every.round(4).to_string(index=False))
    print(prev.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
