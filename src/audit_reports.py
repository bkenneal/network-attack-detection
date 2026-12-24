"""
audit_reports.py — offline re-audit of the saved LLM analyst reports.

The notebook's validators check that a report cites only allowed features. They
do not check whether it says the right thing about them. This script adds:

  direction_ok   each cited feature's raises/lowers claim matches the sign of
                 its SHAP contribution in the prompt
  within_length  the explanation respects the 120-word limit

and tabulates how the verdict compares with the true label per case stratum.
It reads results/analyst_layer_outputs.json, so it needs no API key or dataset:

    python src/audit_reports.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORD_LIMIT = 120
_FEATURE_LINE = re.compile(
    r"^- (?P<name>.+?): value=(?P<value>\S+), SHAP contribution=(?P<shap>[+-]\S+)$",
    re.MULTILINE)


def prompt_contributions(prompt: str) -> dict[str, float]:
    """Feature -> SHAP contribution, as the model saw them in its prompt."""
    return {m["name"]: float(m["shap"]) for m in _FEATURE_LINE.finditer(prompt)}


def direction_errors(evidence: list[dict], contributions: dict[str, float]) -> list[str]:
    """Names of cited features whose stated direction contradicts SHAP (or that
    were never supplied)."""
    wrong = []
    for item in evidence:
        shap = contributions.get(item["feature"])
        if shap is None or (shap > 0) != (item["direction"] == "raises_suspicion"):
            wrong.append(item["feature"])
    return wrong


def audit_case(case: dict) -> dict:
    report = case["report"]
    wrong = direction_errors(report["evidence"], prompt_contributions(case["prompt"]))
    is_attack = case["true_label"].upper() != "BENIGN"
    return {
        "case": case["case"],
        "stratum": re.sub(r"-\d+$", "", case["case"]) if not case["case"].startswith("TP-")
                   else "TP",
        "true_label": case["true_label"],
        "verdict": report["verdict"],
        "verdict_correct": (report["verdict"] == "ATTACK") == is_attack,
        "original_checks_ok": all(case["audit"].values()),
        "n_evidence": len(report["evidence"]),
        "n_direction_errors": len(wrong),
        "direction_ok": not wrong,
        "wrong_features": "; ".join(wrong),
        "within_length": len(report["explanation"].split()) <= WORD_LIMIT,
        "advises_isolation": "isolate" in report["recommended_action"].lower(),
    }


def main() -> None:
    cases = json.loads((ROOT / "results" / "analyst_layer_outputs.json").read_text())
    audit = pd.DataFrame([audit_case(c) for c in cases])
    audit.to_csv(ROOT / "results" / "results_analyst_reaudit.csv", index=False)

    ok = audit.original_checks_ok & audit.direction_ok & audit.within_length
    print(f"evidence directions correct: "
          f"{audit.n_evidence.sum() - audit.n_direction_errors.sum()}/{audit.n_evidence.sum()}")
    print(f"reports passing every check: {ok.sum()}/{len(audit)}")
    print(audit.groupby("stratum", sort=False).agg(
        cases=("case", "size"), verdict_correct=("verdict_correct", "sum"),
        advises_isolation=("advises_isolation", "sum")).to_string())


if __name__ == "__main__":
    main()
