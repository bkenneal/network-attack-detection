"""
nids_extensions.py — neural network, held-out family and evaluation helpers.

Implements four additions to the LR/RF baseline pipeline:
  1. PyTorch MLP benchmark: weighted cross-entropy vs. focal loss
  2. Operating-point analysis: recall at fixed false-positive rates
  3. Leave-one-attack-family-out (LOFO) generalization experiment
  4. Temporal-split helpers (day-based via source_file); not yet run, so no
     reported result uses them

Conventions (same as notebook 01):
  RANDOM_STATE = 320, shared stratified split, scaler fit on train only
  (to avoid leakage), STRICT vs FULL feature sets passed in by caller.

"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_curve, brier_score_loss,
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score,
)

RANDOM_STATE = 320


# ----------------------------------------------------------------------------
# 1. PyTorch MLP  (affine layers + ReLU, cross-entropy,
#    Adam + mini-batches, dropout + early stopping on a validation split)
# ----------------------------------------------------------------------------

class MLP(nn.Module):
    """Two-hidden-layer MLP for tabular binary classification.

    Architecture:
        x -> Linear(p,128) -> ReLU -> Dropout
          -> Linear(128,64) -> ReLU -> Dropout
          -> Linear(64,1)   -> (logit; sigmoid applied in loss/predict)

    ReLU chosen over sigmoid/tanh hidden units because saturated
    activations slow learning. Output is a raw logit so we
    can use the numerically stable BCEWithLogits / focal formulations.
    """

    def __init__(self, n_features: int, hidden: tuple[int, int] = (128, 64),
                 dropout: float = 0.2):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # logits


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al. 2017), logits input.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Down-weights easy examples so training focuses on hard, rare ones —
    a cost-sensitive alternative to class-weighted CE for imbalanced
    intrusion data (cf. FL-NIDS, Mulyanto et al. 2021).
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction="none")
        p_t = torch.exp(-bce)                      # = p if y=1 else 1-p
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


@dataclass
class MLPResult:
    model: MLP
    scaler: StandardScaler
    history: dict = field(default_factory=dict)   # train/val loss curves
    loss_name: str = ""
    train_seconds: float = 0.0


def train_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    loss: str = "weighted_ce",          # "weighted_ce" | "focal"
    hidden: tuple[int, int] = (128, 64),
    dropout: float = 0.2,
    lr: float = 1e-3,
    batch_size: int = 4096,
    max_epochs: int = 50,
    patience: int = 5,                  # early stopping
    val_fraction: float = 0.1,          # carved from TRAIN ONLY
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    verbose: bool = True,
    device: str | None = None,
) -> MLPResult:
    """Train the MLP with Adam + mini-batches, early stopping on a
    validation split carved out of the training set (test set untouched).

    Scaler is fit on the *inner training* portion only, then applied to
    the validation portion — leakage rule applied at every boundary.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)     # starting weights, dropout, batch order

    # --- inner train/val split (stratified on the binary target) -----------
    idx = np.arange(len(X_train))
    val_idx = []
    for cls in (0, 1):
        cls_idx = idx[np.asarray(y_train) == cls]
        n_val = max(1, int(round(val_fraction * len(cls_idx))))
        val_idx.append(rng.choice(cls_idx, size=n_val, replace=False))
    val_idx = np.concatenate(val_idx)
    tr_mask = np.ones(len(idx), dtype=bool)
    tr_mask[val_idx] = False

    X_tr, X_val = X_train.iloc[tr_mask], X_train.iloc[~tr_mask]
    y_tr = np.asarray(y_train)[tr_mask].astype(np.float32)
    y_val = np.asarray(y_train)[~tr_mask].astype(np.float32)

    # --- scaling: fit on inner-train only (leakage guard) -------------------
    scaler = StandardScaler().fit(X_tr)
    Xt = torch.tensor(scaler.transform(X_tr), dtype=torch.float32)
    Xv = torch.tensor(scaler.transform(X_val), dtype=torch.float32).to(device)
    yt = torch.tensor(y_tr)
    yv = torch.tensor(y_val).to(device)

    model = MLP(X_train.shape[1], hidden, dropout).to(device)

    if loss == "weighted_ce":
        # pos_weight = n_neg / n_pos -> equivalent treatment to LR/RF
        # class_weight="balanced"
        pos_weight = torch.tensor((y_tr == 0).sum() / max(1, (y_tr == 1).sum()),
                                  dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss == "focal":
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
    else:
        raise ValueError(f"unknown loss: {loss!r}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, since_best = np.inf, None, 0

    t0 = time.perf_counter()
    n = len(Xt)
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss, n_batches = 0.0, 0
        for start in range(0, n, batch_size):
            sel = perm[start:start + batch_size]
            xb = Xt[sel].to(device)
            yb = yt[sel].to(device)
            optimizer.zero_grad()
            batch_loss = criterion(model(xb), yb)
            batch_loss.backward()
            optimizer.step()
            epoch_loss += batch_loss.detach().item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(Xv), yv))
        history["train_loss"].append(epoch_loss / n_batches)
        history["val_loss"].append(val_loss)
        if verbose:
            print(f"  epoch {epoch + 1:3d}  train={history['train_loss'][-1]:.5f}"
                  f"  val={val_loss:.5f}")

        if val_loss < best_val - 1e-6:
            best_val, since_best = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= patience:
                if verbose:
                    print(f"  early stop at epoch {epoch + 1} "
                          f"(no val improvement for {patience} epochs)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return MLPResult(model=model, scaler=scaler, history=history,
                     loss_name=loss, train_seconds=time.perf_counter() - t0)


def mlp_predict_proba(result: MLPResult, X: pd.DataFrame,
                      batch_size: int = 65536) -> np.ndarray:
    """P(attack) for each row; scaler applied inside (no leakage risk)."""
    device = next(result.model.parameters()).device
    Xs = torch.tensor(result.scaler.transform(X), dtype=torch.float32)
    result.model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(Xs), batch_size):
            logits = result.model(Xs[start:start + batch_size].to(device))
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# 2. Operating-point analysis: recall at fixed FPR + threshold table
#    (accuracy saturates on CICIDS2017; what matters for a SOC is how many
#     attacks you catch at an alert budget you can actually staff)
# ----------------------------------------------------------------------------

def recall_at_fpr(y_true, scores, target_fprs=(0.001, 0.01)) -> pd.DataFrame:
    """For each target FPR, find the threshold achieving it on the ROC
    curve and report recall (TPR), precision, and projected daily alert
    volume per 1M benign flows."""
    y_true = np.asarray(y_true)
    fpr, tpr, thr = roc_curve(y_true, scores)
    rows = []
    for target in target_fprs:
        i = int(np.searchsorted(fpr, target, side="right") - 1)
        i = max(i, 0)
        threshold = thr[i]
        y_pred = (scores >= threshold).astype(int)
        rows.append({
            "target_fpr": target,
            "achieved_fpr": fpr[i],
            "threshold": threshold,
            "recall_tpr": tpr[i],
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "false_alerts_per_1M_benign": int(round(fpr[i] * 1_000_000)),
        })
    return pd.DataFrame(rows)


def evaluate_model(name: str, y_true, scores, threshold: float = 0.5) -> dict:
    """Standard metric block: threshold metrics + ranking metrics +
    calibration (Brier). Complements, not replaces, recall_at_fpr()."""
    y_true = np.asarray(y_true)
    y_pred = (scores >= threshold).astype(int)
    return {
        "model": name,
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "brier": brier_score_loss(y_true, scores),
    }


def time_inference(predict_fn, X, n_repeats: int = 3) -> dict:
    """Wall-clock inference throughput (deployment-realism table)."""
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {"seconds_total": best,
            "microseconds_per_flow": 1e6 * best / len(X),
            "flows_per_second": len(X) / best}


# ----------------------------------------------------------------------------
# 3. Leave-one-attack-family-out (LOFO) generalization
# ----------------------------------------------------------------------------

def lofo_split(df: pd.DataFrame, family: str, label_col: str = "label_clean"):
    """Train on everything except `family`; test-attack set = that family.

    Returns (train_df, holdout_attacks_df, benign_test_df):
      - train_df: all rows not in the held-out family, minus a benign
        slice reserved for scoring the FPR side of the test.
      - The evaluation question: does a model that has never seen this
        family still flag it as malicious at a usable operating point?
    """
    rng = np.random.RandomState(RANDOM_STATE)
    holdout = df[df[label_col] == family]
    if holdout.empty:
        raise ValueError(f"family {family!r} not found in {label_col}")
    rest = df[df[label_col] != family]

    benign = rest[rest[label_col].str.upper() == "BENIGN"]
    n_benign_test = min(len(benign) // 5, 200_000)   # 20% of benign, capped
    benign_test_idx = rng.choice(benign.index, size=n_benign_test, replace=False)
    benign_test = rest.loc[benign_test_idx]
    train = rest.drop(index=benign_test_idx)
    return train, holdout, benign_test


def lofo_evaluate(train_fn, predict_fn, df, families, features,
                  label_col: str = "label_clean",
                  operating_fpr: float = 0.01) -> pd.DataFrame:
    """Run the LOFO experiment for each family in `families`.

    train_fn(X, y)   -> fitted model object
    predict_fn(m, X) -> attack scores in [0, 1]

    For each family: train without it, set the threshold at
    `operating_fpr` on held-out benign, report detection rate on the
    unseen family.
    """
    rows = []
    for family in families:
        train, holdout, benign_test = lofo_split(df, family, label_col)
        model = train_fn(train[features], train["is_attack"])

        benign_scores = predict_fn(model, benign_test[features])
        threshold = float(np.quantile(benign_scores, 1 - operating_fpr))
        attack_scores = predict_fn(model, holdout[features])

        achieved_fpr = float((benign_scores >= threshold).mean())
        detection = float((attack_scores >= threshold).mean())
        degenerate = achieved_fpr > operating_fpr * 5   # point mass at threshold
        if degenerate:   # fall back to strict inequality
            achieved_fpr = float((benign_scores > threshold).mean())
            detection = float((attack_scores > threshold).mean())

        rows.append({
            "held_out_family": family,
            "n_holdout_flows": len(holdout),
            "threshold_at_fpr": threshold,
            "operating_fpr": operating_fpr,
            "achieved_fpr": achieved_fpr,
            "degenerate_threshold": degenerate,
            "detection_rate_unseen": detection,
            "median_attack_score": float(np.median(attack_scores)),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. Temporal-split robustness check (day-based via source_file)
# ----------------------------------------------------------------------------

def temporal_split(df: pd.DataFrame, test_days: list[str],
                   day_col: str = "source_file"):
    """Hold out whole capture day(s) — CICIDS2017 ships one CSV per day,
    so source_file is a clean day key. Compares against the random
    stratified split to expose within-session leakage inflation.

    Note: attack families are day-specific in CICIDS2017, so a held-out
    day usually contains families absent from training — report per-family
    breakdowns alongside the headline number, and say so in limitations.
    """
    days = df[day_col].unique()
    missing = [d for d in test_days if d not in days]
    if missing:
        raise ValueError(f"day(s) not found: {missing}; available: {sorted(days)}")
    test_mask = df[day_col].isin(test_days)
    return df[~test_mask].copy(), df[test_mask].copy()


def compare_splits_report(random_metrics: dict, temporal_metrics: dict) -> pd.DataFrame:
    """Side-by-side table: random stratified vs temporal split."""
    out = pd.DataFrame([random_metrics, temporal_metrics],
                       index=["random_stratified", "temporal_day_holdout"])
    metrics = out.select_dtypes("number").columns      # skips the model name
    out.loc["delta", metrics] = (out.loc["temporal_day_holdout", metrics]
                                 - out.loc["random_stratified", metrics])
    return out
