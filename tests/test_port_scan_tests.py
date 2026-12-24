import numpy as np
import pandas as pd
import pytest

from port_scan_tests import (caught_at, detection_rows, drop_repeats, feature_key,
                             held_out_benign, ports_last_minute)


def test_port_count_is_per_source_and_uses_only_the_last_minute():
    df = pd.DataFrame({"Src IP": list("aaabaa"), "Dst Port": [1, 2, 2, 9, 3, 4]},
                      index=[10, 11, 12, 13, 14, 15])
    seconds = [0, 10, 20, 20, 30, 75]
    when = pd.Series(pd.Timestamp("2017-07-06") + pd.to_timedelta(seconds, unit="s"),
                     index=df.index)
    # At 75 s, ports seen after 15 s are 2, 3 and 4.
    assert ports_last_minute(df, when).tolist() == [1, 2, 2, 1, 3, 3]
    shuffled = df.sample(frac=1, random_state=1)
    assert ports_last_minute(shuffled, when[shuffled.index]).sort_index().tolist()[-1] == 3


def test_drop_repeats_keeps_one_copy_and_drops_conflicts():
    df = pd.DataFrame({"x": [1, 1, 2, 2, 3], "is_attack": [0, 0, 0, 1, 1]})
    assert drop_repeats(df, feature_key(df, ["x"])).index.tolist() == [0, 4]


def test_no_copy_of_a_held_out_benign_flow_stays_in_training():
    df = pd.DataFrame({"x": [i % 50 for i in range(200)], "is_attack": 0})
    held = held_out_benign(df, feature_key(df, ["x"]))
    assert held.sum() == 40
    assert not set(df.x[held]) & set(df.x[~held])


def test_ties_are_shared_out_to_hit_the_budget_exactly():
    benign = np.array([0.0] * 80 + [0.5] * 20)
    # A tenth of all flows is half of the tied ones, so half the tied attacks count.
    assert caught_at(benign, np.array([0.5, 0.5, 0.9, 0.0]), 0.1) == pytest.approx(0.5)


def test_detection_is_counted_over_all_and_distinct_flows():
    family = pd.Series(["BENIGN"] * 1000 + ["PortScan"] * 4 + ["Infiltration - PortScan"])
    score = np.array([0.0] * 1000 + [0.9, 0.9, 0.9, 0.0, 0.9], np.float32)
    key = pd.Series(list(range(1000)) + [-1, -1, -1, -2, -3])
    votes = np.column_stack([score] * 5)
    got = {(r["flows_counted"], r["scored_family"]): r for r in
           detection_rows("t", "-", votes, family.index, family, key)
           if r["budget_fpr"] == 0.001}
    assert got["all", "PortScan"]["caught"] == pytest.approx(0.75, abs=0.001)
    assert got["distinct", "PortScan"]["caught"] == pytest.approx(0.5, abs=0.001)
    assert got["all", "Infiltration - PortScan"]["caught_p5"] == 1
