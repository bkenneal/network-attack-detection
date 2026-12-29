"""
train_fixed_labels.py — retrain with the hidden port scans labeled as attacks.

    python src/train_fixed_labels.py                 # needs the CSVs in data/ or CICIDS_DIR
    python src/train_fixed_labels.py --unseen-only   # just the unseen-family experiment

Trains on notebook 01's random split and on a chronological split, then repeats
the unseen-family experiment for port scans and botnet traffic. About 100 minutes on four CPU cores. Writes the test
scores that src/operating_points.py reads, and results/results_lofo_fixed_labels.csv.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_reports import select_cases
from dataset import (HIDDEN_SCAN, chronological_split, flow_times,
                     label_hidden_scans, load_clean)
from nids_extensions import mlp_predict_proba, train_mlp
from operating_points import RANDOM_STATE, threshold_for_budget
from run_lofo import feature_sets

ROOT = Path(__file__).resolve().parents[1]
# Both scans leave together: otherwise "unseen" scans have a twin in training.
# The other three families in run_lofo.py were already detected at 100%.
HOLDOUTS = {"PortScan": ["PortScan", HIDDEN_SCAN], "Bot": ["Bot"]}
LOFO_FPR = 0.01


def fit_rf(X, y):
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=RANDOM_STATE, n_jobs=-1).fit(X, y)


def fit_and_score(kind: str, train, test, feats) -> np.ndarray:
    X, y, X_test = train[feats], train["is_attack"], test[feats]
    if kind == "RF":
        return fit_rf(X, y).predict_proba(X_test)[:, 1]
    if kind == "LR":
        lr = make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
        return lr.fit(X, y).predict_proba(X_test)[:, 1]
    loss = {"MLP-wCE": "weighted_ce", "MLP-focal": "focal"}[kind]
    return mlp_predict_proba(train_mlp(X, y, loss=loss, verbose=False), X_test)


def save_scores(path: Path, test: pd.DataFrame, scores: dict) -> None:
    families = pd.Categorical(test["label_clean"])
    np.savez_compressed(path, y=test["is_attack"].to_numpy(np.uint8),
                        family=families.codes.astype(np.uint8),
                        family_names=np.array(families.categories, dtype=str),
                        # Logistic scores crowd so close to 1 that float32 creates ties.
                        **{k: np.asarray(v, dtype=np.float64 if k.startswith("LR")
                                         else np.float32) for k, v in scores.items()})


def unseen_family(df: pd.DataFrame, name: str, feats: list[str]) -> list[dict]:
    """Train without the held-out labels; threshold at 1% FPR on unseen benign.

    Forest scores move in steps of one tree, so no threshold gives exactly 1%.
    "under" is the nearest step below 1% false alarms, "over" the nearest above."""
    rng = np.random.RandomState(RANDOM_STATE)
    rest = df[~df["label_clean"].isin(HOLDOUTS[name])]
    benign = rest.index[rest["is_attack"] == 0]
    held = rng.choice(benign, size=min(len(benign) // 5, 200_000), replace=False)
    train = rest.drop(index=held)
    model = fit_rf(train[feats], train["is_attack"])
    benign_scores = model.predict_proba(df.loc[held, feats])[:, 1]
    t = threshold_for_budget(benign_scores, LOFO_FPR)
    rows = []
    for label in HOLDOUTS[name]:
        s = model.predict_proba(df.loc[df["label_clean"] == label, feats])[:, 1]
        rows.append({"held_out": name, "scored_family": label, "flows": len(s),
                     "threshold": t,
                     "fpr_under": (benign_scores > t).mean(), "detected_under": (s > t).mean(),
                     "fpr_over": (benign_scores >= t).mean(), "detected_over": (s >= t).mean()})
    return rows


def analyst_case_labels(test: pd.DataFrame, original_attack, scores) -> pd.DataFrame:
    """Notebook 03's 50 cases with their fixed labels."""
    picks = select_cases(test["label_clean"], original_attack, scores)
    t = test.assign(score=np.asarray(scores))
    out = t.iloc[[k for _, k in picks]][["Src IP", "Dst IP", "Dst Port", "Timestamp",
                                         "label_clean", "score"]]
    out.insert(0, "case", [c for c, _ in picks])
    return out.rename(columns={"label_clean": "fixed_label"})


def train_and_save(df: pd.DataFrame, sets: dict[str, list[str]]) -> None:
    # Same rows as notebook 01: it stratified on the labels before this fix.
    original = df["label_clean"].replace({HIDDEN_SCAN: "BENIGN"})
    train_idx, test_idx = train_test_split(df.index, test_size=0.20, stratify=original,
                                           random_state=RANDOM_STATE)
    splits = {"random": (df.loc[train_idx], df.loc[test_idx]),
              "time": chronological_split(df, flow_times(df))}
    with np.load(ROOT / "results" / "scores_test.npz") as saved:
        cases = analyst_case_labels(splits["random"][1], saved["y"], saved["RF-FULL"])
    cases.to_csv(ROOT / "results" / "results_analyst_case_labels.csv", index=False)
    kinds = {"random": ["LR", "MLP-wCE", "MLP-focal", "RF"], "time": ["RF"]}
    for split, (train, test) in splits.items():
        scores = {}
        for kind in kinds[split]:
            for set_name, feats in sets.items():
                t0 = time.perf_counter()
                scores[f"{kind}-{set_name}"] = fit_and_score(kind, train, test, feats)
                print(f"{split} {kind}-{set_name}: {time.perf_counter() - t0:.0f}s", flush=True)
        save_scores(ROOT / "results" / f"scores_fixed_labels_{split}.npz", test, scores)


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrain with the hidden port scans labeled.")
    ap.add_argument("--unseen-only", action="store_true")
    args = ap.parse_args()
    df = label_hidden_scans(load_clean(Path(os.environ.get("CICIDS_DIR", ROOT / "data"))))
    print(df["label_clean"].value_counts().to_string(), flush=True)
    sets = feature_sets(df)

    if not args.unseen_only:
        train_and_save(df, sets)

    rows = []
    for name in HOLDOUTS:
        for set_name, feats in sets.items():
            t0 = time.perf_counter()
            rows += [{"feature_set": set_name, **r} for r in unseen_family(df, name, feats)]
            pd.DataFrame(rows).round(4).to_csv(
                ROOT / "results" / "results_lofo_fixed_labels.csv", index=False)
            print(f"unseen {name} {set_name}: {time.perf_counter() - t0:.0f}s", flush=True)
            print(pd.DataFrame(rows).tail(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
