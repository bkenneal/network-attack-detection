import numpy as np
import pandas as pd
import pytest

from nids_extensions import (compare_splits_report, evaluate_model, lofo_evaluate,
                             lofo_split, mlp_predict_proba, recall_at_fpr,
                             temporal_split, train_mlp)
from run_lofo import feature_sets


@pytest.fixture
def flows():
    rng = np.random.default_rng(0)
    label = np.repeat(["BENIGN", "Bot", "DDoS"], [2000, 300, 300])
    attack = (label != "BENIGN").astype(int)
    return pd.DataFrame({
        "signal": attack * 5 + rng.normal(size=len(label)),
        "noise": rng.normal(size=len(label)),
        "Dst Port": rng.integers(1, 65535, len(label)),
        "Src IP": 1, "label_clean": label, "is_attack": attack,
        "source_file": np.where(label == "DDoS", "fri.csv", "mon.csv")})


def test_feature_sets_exclude_label_and_identifiers(flows):
    sets = feature_sets(flows)
    assert sets["FULL"] == ["signal", "noise", "Dst Port"]
    assert sets["STRICT"] == ["signal", "noise"]


def test_lofo_split_never_trains_on_heldout_family_or_test_benign(flows):
    train, holdout, benign_test = lofo_split(flows, "Bot")
    assert "Bot" not in set(train.label_clean)
    assert set(holdout.label_clean) == {"Bot"}
    assert not set(train.index) & set(benign_test.index)
    with pytest.raises(ValueError):
        lofo_split(flows, "Nope")


def test_lofo_evaluate_detects_a_family_that_shares_the_signal(flows):
    out = lofo_evaluate(lambda X, y: None, lambda m, X: X["signal"].to_numpy(),
                        flows, ["Bot"], ["signal"], operating_fpr=0.01)
    assert out.detection_rate_unseen[0] > 0.95
    assert out.achieved_fpr[0] <= 0.02


def test_recall_at_fpr_stays_within_target():
    y = np.r_[np.zeros(1000), np.ones(100)]
    s = np.r_[np.linspace(0, 0.8, 1000), np.linspace(0.5, 1, 100)]
    out = recall_at_fpr(y, s, (0.01, 0.1))
    assert (out.achieved_fpr <= out.target_fpr).all()
    assert out.recall_tpr.is_monotonic_increasing


def test_temporal_split_holds_out_whole_days(flows):
    train, test = temporal_split(flows, ["fri.csv"])
    assert set(test.label_clean) == {"DDoS"} and "DDoS" not in set(train.label_clean)


@pytest.mark.parametrize("loss", ["weighted_ce", "focal"])
def test_mlp_learns_a_simple_signal(flows, loss):
    X = flows[["signal", "noise"]]
    res = train_mlp(X, flows.is_attack, loss=loss, max_epochs=15, batch_size=256,
                    verbose=False)
    p = mlp_predict_proba(res, X)
    assert p[flows.is_attack == 1].mean() > p[flows.is_attack == 0].mean() + 0.3


def test_mlp_training_is_repeatable(flows):
    X = flows[["signal", "noise"]]
    first, second = (train_mlp(X, flows.is_attack, max_epochs=2, batch_size=256,
                               verbose=False).history for _ in range(2))
    for name in first:   # approx cannot compare a dict of lists in one go
        assert first[name] == pytest.approx(second[name])


def test_compare_splits_report_subtracts_only_the_metrics():
    y = np.array([0, 0, 1, 1])
    out = compare_splits_report(evaluate_model("RF", y, np.array([0.1, 0.2, 0.8, 0.9])),
                                evaluate_model("RF", y, np.array([0.1, 0.8, 0.2, 0.9])))
    assert out.loc["delta", "recall"] == -0.5
    assert pd.isna(out.loc["delta", "model"])
