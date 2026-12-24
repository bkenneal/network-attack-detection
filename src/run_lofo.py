"""
run_lofo.py — leave-one-attack-family-out experiment with the random forest.

    python src/run_lofo.py              # full run, about an hour on a laptop
    python src/run_lofo.py --plot-only  # redraw the figure from the saved CSV

The full run needs train.parquet and test.parquet in the project root, which
notebooks 01 and 02 create.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "results" / "results_lofo.csv"
FIGURE = ROOT / "figures" / "fig_lofo_strict_vs_full.png"

HARD_EXCLUDE = ["Flow ID", "Src IP", "Source IP", "Dst IP", "Destination IP",
                "Timestamp", "source_file"]
SERVICE_IDENTITY = ["Dst Port", "Destination Port", "Src Port", "Source Port",
                    "Protocol"]
LOFO_FAMILIES = ["DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "Bot"]


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """STRICT = flow behavior only; FULL = STRICT plus ports and protocol."""
    numeric = df.select_dtypes(include=[np.number]).columns
    full = [c for c in numeric if c != "is_attack" and c not in HARD_EXCLUDE]
    return {"STRICT": [c for c in full if c not in SERVICE_IDENTITY], "FULL": full}


def run() -> pd.DataFrame:
    from sklearn.ensemble import RandomForestClassifier
    from nids_extensions import RANDOM_STATE, lofo_evaluate

    def rf_train(X, y):
        return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                      random_state=RANDOM_STATE, n_jobs=-1).fit(X, y)

    df_all = pd.concat([pd.read_parquet(ROOT / "train.parquet"),
                        pd.read_parquet(ROOT / "test.parquet")], ignore_index=True)
    frames = []
    for name, feats in feature_sets(df_all).items():
        t0 = time.perf_counter()
        r = lofo_evaluate(rf_train, lambda m, X: m.predict_proba(X)[:, 1],
                          df_all, LOFO_FAMILIES, feats, operating_fpr=0.01)
        r.insert(0, "feature_set", name)
        frames.append(r)
        print(f"LOFO {name}: {time.perf_counter() - t0:.0f}s", flush=True)
    return pd.concat(frames, ignore_index=True)


def plot(lofo: pd.DataFrame, path: Path = FIGURE) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    piv = lofo.pivot(index="held_out_family", columns="feature_set",
                     values="detection_rate_unseen").sort_values(["STRICT", "FULL"])
    pos = np.arange(len(piv))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for offset, name, color, label in [
            (0.2, "FULL", "#1b5e9b", "All features"),
            (-0.2, "STRICT", "#9dbbd6", "Without ports or protocol")]:
        bars = ax.barh(pos + offset, piv[name], height=0.36, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.0%}" if v >= 0.1 else f"{v:.1%}"
                                   for v in piv[name]], padding=4)
    ax.set_yticks(pos, piv.index)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Share detected when the family was left out of training (about 1% false alarms)")
    ax.set_title("Unseen attack families, dataset labels as released", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from results/results_lofo.csv")
    if ap.parse_args().plot_only:
        lofo = pd.read_csv(RESULTS_CSV)
    else:
        lofo = run().round(4)
        lofo.to_csv(RESULTS_CSV, index=False)
    plot(lofo)
    print(lofo.to_string(index=False))


if __name__ == "__main__":
    main()
