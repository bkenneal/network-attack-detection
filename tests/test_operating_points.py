import numpy as np
import pytest

from operating_points import (heldout_operating_points, precision_at_prevalence,
                              reliability_table, threshold_for_budget)


def test_threshold_never_exceeds_budget_even_with_ties():
    # Random forests give many flows the same score.
    benign = np.array([0.0] * 900 + [0.5] * 90 + [0.9] * 10)
    for budget in (0.001, 0.01, 0.05, 0.2):
        t = threshold_for_budget(benign, budget)
        assert (benign > t).mean() <= budget


def test_threshold_uses_the_whole_budget_without_ties():
    benign = np.arange(1000) / 1000
    assert (benign > threshold_for_budget(benign, 0.01)).sum() == 10


@pytest.mark.parametrize("budget", [0, 1, -0.1])
def test_bad_budget_is_rejected(budget):
    with pytest.raises(ValueError):
        threshold_for_budget(np.array([0.1, 0.2]), budget)


def test_heldout_recall_on_separable_and_useless_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(20_000), np.ones(5_000)].astype(int)
    good = heldout_operating_points(y, y + rng.random(len(y)) * 0.5, (0.01,), 20)
    assert good.recall_median[0] == 1.0
    noise = heldout_operating_points(y, rng.random(len(y)), (0.01,), 20)
    assert noise.recall_median[0] == pytest.approx(0.01, abs=0.005)
    assert noise.heldout_fpr_median[0] == pytest.approx(0.01, abs=0.003)


def test_precision_at_prevalence_matches_hand_calculation():
    # 1 attack in 1,001 flows, all caught, 0.1% of 1,000 benign flagged = 1 each.
    assert precision_at_prevalence(1.0, 0.001, 1 / 1001) == pytest.approx(0.5)
    assert precision_at_prevalence(0.0, 0.0, 0.1) == 0.0


def test_reliability_table_counts_every_flow_once():
    y = np.array([0, 0, 1, 1])
    t = reliability_table(y, np.array([0.0, 0.3, 0.3, 1.0]))
    assert t.flows.sum() == 4
    assert t.set_index("bin_low").observed_attack_share[0.3] == 0.5
