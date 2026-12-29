"""
build_demo.py — build the demo page from the saved results.

    python src/build_demo.py     # writes demo/index.html; open it in a browser

The page is one self-contained file: no server, dataset or API key needed.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from audit_reports import FEATURE_LINE, select_cases, stratum
from operating_points import threshold_for_budget

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = {"RF-FULL": "Random forest", "RF-STRICT": "Random forest, no ports",
          "MLP-focal-FULL": "Neural network",
          "MLP-focal-STRICT": "Neural network, no ports",
          "LR-FULL": "Logistic regression",
          "LR-STRICT": "Logistic regression, no ports"}
SCANS = {"PortScan": "Port scans, Friday",
         "Infiltration - PortScan": "Port scans, Thursday"}


def load_scores() -> dict:
    """Original and retrained random forest scores on the same test flows."""
    with (np.load(RESULTS / "scores_test.npz") as old,
          np.load(RESULTS / "scores_fixed_labels_random.npz") as new):
        return {"original_attack": old["y"], "attack": new["y"], "old": old["RF-FULL"],
                "new": new["RF-FULL"], "families": new["family_names"][new["family"]]}


def build_story(s: dict) -> dict:
    benign = s["original_attack"] == 0
    alarms = benign & (s["old"] > threshold_for_budget(s["old"][benign], 0.001))
    ops = pd.read_csv(RESULTS / "results_heldout_operating_points.csv")
    recall = (ops[ops.budget_fpr == 0.001]
              .pivot(index="model", columns="evaluation", values="recall_median"))
    tests = pd.read_csv(RESULTS / "results_port_scan_tests.csv")
    tests = tests[(tests.flows_counted == "all") & (tests.budget_fpr == 0.01)
                  & tests.feature_set.isin(["-", "STRICT"])].set_index(["test", "scored_family"])
    return {
        "alarms": int(alarms.sum()), "real": int((alarms & (s["attack"] == 1)).sum()),
        "models": [{"name": label,
                    "before": float(recall.loc[m, "original labels, random split"]),
                    "after": float(recall.loc[m, "fixed labels, random split"])}
                   for m, label in MODELS.items()],
        "unseen": [{"name": label,
                    "low": float(tests.loc[("no change", f), "caught_p5"]),
                    "high": float(tests.loc[("no change", f), "caught_p95"]),
                    "rule": float(tests.loc[("port-count rule, no model", f), "caught"])}
                   for f, label in SCANS.items()],
    }


def build_alerts(s: dict) -> list[dict]:
    cases = json.loads((RESULTS / "analyst_layer_outputs.json").read_text(encoding="utf-8"))
    flows = pd.read_csv(RESULTS / "results_analyst_case_labels.csv", index_col="case")
    position = dict(select_cases(s["families"], s["original_attack"], s["old"]))
    alerts = []
    for c in cases:
        flow = flows.loc[c["case"]]
        alerts.append({
            "group": stratum(c["case"]), "score": c["p_attack"],
            "retrained": round(float(s["new"][position[c["case"]]]), 3),
            "src": flow["Src IP"], "dst": flow["Dst IP"], "port": int(flow["Dst Port"]),
            "dataset": c["true_label"], "fixed": flow["fixed_label"],
            "verdict": c["report"]["verdict"],
            "features": [{"name": m["name"], "value": float(m["value"]),
                          "shap": float(m["shap"])}
                         for m in FEATURE_LINE.finditer(c["prompt"])],
            "explanation": c["report"]["explanation"],
            "action": c["report"]["recommended_action"],
        })
    # Shuffled, so an alert's position does not give the answer away.
    random.Random(320).shuffle(alerts)
    return [{"id": i, **a} for i, a in enumerate(alerts, 1)]


def main() -> None:
    scores = load_scores()
    data = {"story": build_story(scores), "alerts": build_alerts(scores),
            "traffic": json.loads((RESULTS / "scan_day.json").read_text(encoding="utf-8"))}
    template = (ROOT / "demo" / "template.html").read_text(encoding="utf-8")
    text = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    out = ROOT / "demo" / "index.html"
    out.write_text(template.replace("__DATA__", text), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
