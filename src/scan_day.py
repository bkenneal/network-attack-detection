"""
scan_day.py — the traffic summaries that the demo page draws.

    python src/scan_day.py     # needs the CSVs in data/ or CICIDS_DIR; about a minute

Writes results/scan_day.json:
  week      records per day and label, with the port scan labels fixed
  infected  ports the infected machine contacted, for each minute of Thursday
  machines  most ports each lab machine contacted within 60 seconds, for each
            five minutes of Thursday
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import HIDDEN_SCAN, flow_times, label_hidden_scans, load_clean
from port_scan_tests import ports_last_minute

ROOT = Path(__file__).resolve().parents[1]
CSV_TO_LAB_TIME = pd.Timedelta(hours=5)   # CSV times are UTC+2, the lab was at UTC-3
INFECTED, OUTSIDE = "192.168.10.8", "172.16.0.1"
OPEN, CLOSE = 9 * 60, 17 * 60
PORT_BANDS = 160


def port_band(ports: pd.Series) -> pd.Series:
    """Ports on a log scale, so the crowded low numbers stay readable."""
    return (np.log1p(ports) / np.log1p(65535) * (PORT_BANDS - 1)).round().astype(int)


def summarize(df: pd.DataFrame) -> dict:
    when = flow_times(df) - CSV_TO_LAB_TIME
    minute = when.dt.hour * 60 + when.dt.minute
    week = [{"day": day, "labels": {k: int(v) for k, v in counts.items()}}
            for day, counts in ((d, g["label_clean"].value_counts())
                                for d, g in df.groupby(when.dt.day_name(), sort=False))]
    week.sort(key=lambda d: ["Monday", "Tuesday", "Wednesday", "Thursday",
                             "Friday"].index(d["day"]))

    thursday = (when.dt.day_name() == "Thursday") & minute.between(OPEN, CLOSE - 1)
    day = df[thursday].assign(minute=minute, ports=ports_last_minute(df, when),
                              band=port_band(df["Dst Port"]))
    machine = day[day["Src IP"] == INFECTED]
    infected = {}
    for name, rows in (("scan", machine[machine["label_clean"] == HIDDEN_SCAN]),
                       ("ordinary", machine[machine["label_clean"] != HIDDEN_SCAN])):
        infected[name] = {str(m): sorted(set(g)) for m, g in rows.groupby("minute")["band"]}

    lab = day[day["Src IP"].str.startswith("192.168.10.") | (day["Src IP"] == OUTSIDE)]
    peaks = (lab.groupby(["Src IP", lab["minute"] // 5 * 5])["ports"].max()
             .unstack().reindex(columns=range(OPEN, CLOSE, 5)))
    return {"week": week,
            "infected": {"bands": PORT_BANDS, **infected},
            "machines": [{"ip": ip, "ports": [None if np.isnan(v) else int(v) for v in row]}
                         for ip, row in zip(peaks.index, peaks.to_numpy())]}


def main() -> None:
    df = label_hidden_scans(load_clean(Path(os.environ.get("CICIDS_DIR", ROOT / "data"))))
    out = ROOT / "results" / "scan_day.json"
    out.write_text(json.dumps(summarize(df), separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
