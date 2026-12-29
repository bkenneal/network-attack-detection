"""
dataset.py — load, clean, relabel and split the corrected CICIDS2017 flows.

`load_clean` repeats notebook 01's cleaning exactly. `label_hidden_scans` then
fixes a labeling gap found while testing on later traffic: this release marks
the Thursday port scans as BENIGN. The rules are the dataset authors' own, from
their 2022 follow-up documentation, section 11.3:
https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Same four columns notebook 01 drops: each duplicates another feature.
DUPLICATE_FEATURES = ["Fwd URG Flags", "Average Packet Size",
                      "Bwd Segment Size Avg", "Fwd Segment Size Avg"]
TIME_FORMAT = "%d/%m/%Y %I:%M:%S %p"
HIDDEN_SCAN = "Infiltration - PortScan"
# The CSV timestamps run two hours ahead of the UTC times in the authors' rules.
CSV_UTC_OFFSET = pd.Timedelta(hours=2)
_SCAN_VICTIMS = [f"192.168.10.{n}" for n in (5, 9, 12, 14, 15, 16, 17, 19, 25, 50, 51)]


def load_clean(data_dir: Path) -> pd.DataFrame:
    """Load the day files and apply notebook 01's cleaning steps."""
    paths = sorted(Path(data_dir).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no CSV files in {data_dir} (see README)")
    frames = []
    for p in paths:
        day = pd.read_csv(p, low_memory=False)
        day.columns = day.columns.str.strip()
        day["source_file"] = p.name
        frames.append(day)
    df = pd.concat(frames, ignore_index=True)
    if df["Label"].isna().any():   # would otherwise count as attacks below
        raise ValueError(f"{df['Label'].isna().sum()} rows have no label; "
                         "re-download the CSVs")
    label = df["Label"].str.strip()
    attempted = label.str.contains("Attempted", case=False, na=False)
    df["label_clean"] = label.mask(attempted, "BENIGN")
    df["is_attack"] = (df["label_clean"].str.upper() != "BENIGN").astype(int)

    df = df[df["Flow Duration"] >= 0]
    numeric = df.select_dtypes(include=[np.number]).columns.drop("is_attack")
    df = df[np.isfinite(df[numeric]).all(axis=1)]
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "source_file"])
    return df.drop(columns=[c for c in DUPLICATE_FEATURES if c in df.columns])


def flow_times(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["Timestamp"], format=TIME_FORMAT)


def hidden_scan_mask(df: pd.DataFrame) -> pd.Series:
    """Thursday scan flows labeled BENIGN in this release (authors' 2022 rules)."""
    utc = flow_times(df) - CSV_UTC_OFFSET

    def between(start: str, end: str) -> pd.Series:   # CSV times are whole seconds
        return utc.between(pd.Timestamp(f"2017-07-06 {start}"),
                           pd.Timestamp(f"2017-07-06 {end}"))

    outside = ((df["Src IP"] == "172.16.0.1") & (df["Dst IP"] == "192.168.10.51")
               & df["Src Port"].isin([50122, 50133]) & between("17:00:31", "17:00:45"))
    infected = df["Src IP"] == "192.168.10.8"
    first = infected & (df["Dst IP"] == "192.168.10.5") & between("17:33:30", "17:34:04")
    known_background = (df["Dst IP"] == "192.168.10.50") & (
        (df["Fwd Packet Length Max"] == 408)
        | df["Total Length of Fwd Packet"].isin([176, 20514]))
    rounds = (infected & df["Dst IP"].isin(_SCAN_VICTIMS) & ~known_background
              & between("18:05:14", "18:46:04"))
    return (outside | first | rounds) & (df["is_attack"] == 0)


def label_hidden_scans(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` with the hidden scans labeled as attacks."""
    mask = hidden_scan_mask(df)
    df = df.copy()
    df.loc[mask, "label_clean"] = HIDDEN_SCAN
    df.loc[mask, "is_attack"] = 1
    return df


def chronological_split(df: pd.DataFrame, when: pd.Series, train_share: float = 0.8):
    """Earliest `train_share` of each (day, class) group vs the rest.

    Ties on the timestamp stay on the training side, so every test flow starts
    later than every training flow of its own group."""
    keys = [df["source_file"], df["label_clean"]]
    cutoff = when.groupby(keys).transform(
        lambda s: s.sort_values().iloc[max(int(train_share * len(s)) - 1, 0)])
    train = when <= cutoff
    return df[train], df[~train]
