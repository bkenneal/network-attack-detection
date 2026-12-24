"""
port_scan_tests.py — two attempts to catch port scans the model never trained on.

    python src/port_scan_tests.py     # needs the CSVs in data/ or CICIDS_DIR

1. Remove training flows whose features repeat, or that carry conflicting labels.
2. Count the distinct ports each source machine contacted in the last minute,
   both as a model feature and as a rule of its own.

Both scans are left out of training, and every version is scored on the same flows.
Writes results/results_port_scan_tests.csv. About 35 minutes on four CPU cores.
"""

from __future__ import annotations

import os
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import HIDDEN_SCAN, flow_times, label_hidden_scans, load_clean
from operating_points import RANDOM_STATE, threshold_for_budget
from run_lofo import feature_sets

ROOT = Path(__file__).resolve().parents[1]
SCANS = ["PortScan", HIDDEN_SCAN]
PORT_COUNT = "Ports Contacted 60s"
BUDGETS = (0.001, 0.01)
REDRAWS = 100


def ports_last_minute(df: pd.DataFrame, when: pd.Series, seconds: int = 60) -> pd.Series:
    """Distinct destination ports the flow's source contacted in the trailing
    window, this flow included. Uses only the past, so it could run live."""
    order = np.argsort(when.to_numpy(), kind="stable")
    t = when.to_numpy().astype("datetime64[s]").astype(np.int64)
    src, port = df["Src IP"].to_numpy(), df["Dst Port"].to_numpy()
    recent: dict = {}
    counts = np.empty(len(df), dtype=np.int64)
    for i in order:
        window, seen = recent.setdefault(src[i], (deque(), Counter()))
        window.append((t[i], port[i]))
        seen[port[i]] += 1
        while window[0][0] <= t[i] - seconds:
            _, old = window.popleft()
            seen[old] -= 1
            if not seen[old]:
                del seen[old]
        counts[i] = len(seen)
    return pd.Series(counts, index=df.index, name=PORT_COUNT)


def feature_key(df: pd.DataFrame, feats: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(df[feats], index=False)


def drop_repeats(df: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """Keep one flow per distinct feature vector; drop vectors with both labels."""
    key = key[df.index]
    conflicting = df["is_attack"].groupby(key).transform("nunique") > 1
    return df[~conflicting & ~key.duplicated()]


def held_out_benign(df: pd.DataFrame, key: pd.Series) -> pd.Series:
    """Mask of benign flows in a random fifth of the distinct feature vectors, so
    no copy of a held-out benign flow is left in training."""
    vectors = np.sort(key[df["is_attack"] == 0].unique())
    held = np.random.RandomState(RANDOM_STATE).choice(
        vectors, size=len(vectors) // 5, replace=False)
    return (df["is_attack"] == 0) & key.isin(held)


def caught_at(benign: np.ndarray, attack: np.ndarray, budget: float) -> float:
    """Share of `attack` caught at exactly `budget` false alarms. Forest scores move
    in steps of one tree, so interpolate between the thresholds on either side."""
    t = threshold_for_budget(benign, budget)
    fpr, fpr_next = (benign > t).mean(), (benign >= t).mean()
    share = (budget - fpr) / (fpr_next - fpr) if fpr_next > fpr else 0.0
    return (attack > t).mean() + share * (attack == t).mean()


def detection_rows(test: str, feature_set: str, votes: np.ndarray, index: pd.Index,
                   family: pd.Series, key: pd.Series) -> list[dict]:
    """Share of each scan caught, over all flows and over distinct flows.

    `votes` has one column per tree. Redrawing the trees with replacement gives a
    90% range for how much the result depends on which trees were grown."""
    n = votes.shape[1]
    redraws = np.random.RandomState(RANDOM_STATE).multinomial(n, [1 / n] * n, size=REDRAWS)
    weights = np.vstack([np.ones(n), redraws]).T.astype(np.float32)
    scores = votes @ (weights if n > 1 else weights[:, :1])
    family = family[index].to_numpy()
    distinct = ~key[index].duplicated().to_numpy()
    rows = []
    for counted, use in (("all", np.ones(len(index), bool)), ("distinct", distinct)):
        benign = scores[use & (family == "BENIGN")]
        for scan in SCANS:
            attack = scores[use & (family == scan)]
            for budget in BUDGETS:
                caught = [caught_at(benign[:, j], attack[:, j], budget)
                          for j in range(scores.shape[1])]
                low, high = np.percentile(caught[1:] or caught, [5, 95])
                rows.append({"test": test, "feature_set": feature_set,
                             "flows_counted": counted, "scored_family": scan,
                             "flows": len(attack), "budget_fpr": budget,
                             "caught": caught[0], "caught_p5": low, "caught_p95": high})
    return rows


def main() -> None:
    from train_fixed_labels import fit_rf

    df = label_hidden_scans(load_clean(Path(os.environ.get("CICIDS_DIR", ROOT / "data"))))
    sets = feature_sets(df)
    df[PORT_COUNT] = ports_last_minute(df, flow_times(df))
    is_scan = df["label_clean"].isin(SCANS)
    rows: list[dict] = []

    def record(test, set_name, votes, index, key):
        rows.extend(detection_rows(test, set_name, votes, index, df["label_clean"], key))
        pd.DataFrame(rows).round(4).to_csv(
            ROOT / "results" / "results_port_scan_tests.csv", index=False)
        print(pd.DataFrame(rows[-8:]).to_string(header=len(rows) == 8), flush=True)

    for set_name, feats in sets.items():
        key = feature_key(df, feats)
        held = held_out_benign(df, key)
        scored = df[held | is_scan]
        if not rows:
            record("port-count rule, no model", "-",
                   scored[[PORT_COUNT]].to_numpy(np.float32), scored.index, key)
        train = df[~held & ~is_scan]
        for test, data, columns in [
                ("no change", train, feats),
                ("repeats removed from training", drop_repeats(train, key), feats),
                ("port count added", train, feats + [PORT_COUNT])]:
            t0 = time.perf_counter()
            model = fit_rf(data[columns], data["is_attack"])
            X = scored[columns].to_numpy(np.float32)
            votes = np.column_stack([tree.predict_proba(X)[:, 1].astype(np.float32)
                                     for tree in model.estimators_])
            print(f"{test}, {set_name}: {len(data):,} training flows, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            record(test, set_name, votes, scored.index, key)
            del model, votes


if __name__ == "__main__":
    main()
