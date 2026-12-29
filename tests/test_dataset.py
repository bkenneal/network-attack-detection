import numpy as np
import pandas as pd
import pytest

from dataset import HIDDEN_SCAN, chronological_split, label_hidden_scans, load_clean


def flow(src="192.168.10.8", dst="192.168.10.5", when="06/07/2017 08:20:00 PM", **kw):
    row = {"Src IP": src, "Dst IP": dst, "Src Port": 5000, "Timestamp": when,
           "Fwd Packet Length Max": 0, "Total Length of Fwd Packet": 0,
           "label_clean": "BENIGN", "is_attack": 0}
    return {**row, **kw}


@pytest.mark.parametrize("row, is_scan", [
    (flow(), True),
    (flow(when="06/07/2017 07:33:40 PM"), True),                  # first round, one host
    (flow(dst="192.168.10.9", when="06/07/2017 07:33:40 PM"), False),
    (flow(when="06/07/2017 08:50:00 PM"), False),                 # after the scan
    (flow(when="05/07/2017 08:20:00 PM"), False),                 # wrong day
    (flow(dst="192.168.10.3"), False),                            # normal server traffic
    (flow(dst="192.168.10.50", **{"Fwd Packet Length Max": 408}), False),
    (flow(src="192.168.10.9"), False),
    (flow(src="172.16.0.1", dst="192.168.10.51", when="06/07/2017 07:00:40 PM",
          **{"Src Port": 50122}), True),
])
def test_hidden_scan_rules(row, is_scan):
    out = label_hidden_scans(pd.DataFrame([row])).iloc[0]
    assert (out.label_clean == HIDDEN_SCAN) == is_scan
    assert out.is_attack == int(is_scan)


def test_existing_attack_labels_are_kept():
    df = pd.DataFrame([flow(label_clean="Infiltration", is_attack=1)])
    assert label_hidden_scans(df).label_clean[0] == "Infiltration"


def test_test_flows_are_strictly_later_than_training_flows_in_each_group():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"source_file": rng.choice(["mon", "tue"], 500),
                       "label_clean": rng.choice(["BENIGN", "Bot"], 500)})
    when = pd.Series(pd.Timestamp("2017-07-03")
                     + pd.to_timedelta(rng.integers(0, 60, 500), unit="s"))
    train, test = chronological_split(df, when)
    assert len(train) + len(test) == len(df) and not set(train.index) & set(test.index)
    for key, g in test.groupby(["source_file", "label_clean"]):
        same = train[(train.source_file == key[0]) & (train.label_clean == key[1])]
        assert when[g.index].min() > when[same.index].max()


def test_load_clean_drops_bad_rows_and_treats_attempted_as_benign(tmp_path):
    pd.DataFrame({
        "Src IP": list("abcde") + ["a"], "Flow Duration": [5, -1, 5, 5, 5, 5],
        "Flow Bytes/s": [1.0, 1.0, np.inf, np.nan, 2.0, 1.0],
        "Label": ["BENIGN", "Bot", "Bot", "Bot", "Bot - Attempted", "BENIGN"],
    }).to_csv(tmp_path / "Monday.csv", index=False)
    out = load_clean(tmp_path)
    assert list(out["Src IP"]) == ["a", "e"]          # row 6 repeats row 1
    assert list(out.is_attack) == [0, 0]
    with pytest.raises(FileNotFoundError):
        load_clean(tmp_path / "empty")


def test_load_clean_rejects_rows_without_a_label(tmp_path):
    pd.DataFrame({"Flow Duration": [5, 6], "Label": ["BENIGN", None]}).to_csv(
        tmp_path / "Monday.csv", index=False)
    with pytest.raises(ValueError, match="1 rows have no label"):
        load_clean(tmp_path)
