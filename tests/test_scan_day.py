import pandas as pd

from dataset import HIDDEN_SCAN, TIME_FORMAT
from scan_day import INFECTED, port_band, summarize


def test_summary_uses_lab_time_and_separates_the_scan():
    # CSV times are five hours ahead of the lab.
    df = pd.DataFrame({
        "Timestamp": ["2017-07-06 19:33:30", "2017-07-06 19:33:40", "2017-07-06 19:33:50",
                      "2017-07-07 15:00:00"],
        "Src IP": INFECTED, "Dst Port": [22, 443, 443, 80],
        "label_clean": [HIDDEN_SCAN, HIDDEN_SCAN, "BENIGN", "BENIGN"]})
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.strftime(TIME_FORMAT)
    out = summarize(df)
    low, high = port_band(pd.Series([22, 443]))
    assert out["infected"]["scan"] == {"873": [low, high]}          # 2:33 pm
    assert out["infected"]["ordinary"] == {"873": [high]}
    assert [d["day"] for d in out["week"]] == ["Thursday", "Friday"]
    peaks = out["machines"][0]["ports"]
    assert peaks[(870 - 540) // 5] == 2 and peaks[0] is None
