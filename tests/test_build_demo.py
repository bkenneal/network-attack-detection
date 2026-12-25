import json

import numpy as np
import pandas as pd
import pytest

from audit_reports import select_cases
from build_demo import RESULTS, ROOT, build_alerts, build_story, load_scores


@pytest.fixture(scope="module")
def scores():
    return load_scores()


def test_demo_has_every_saved_alert_with_its_evidence(scores):
    alerts = build_alerts(scores)
    assert len(alerts) == 50
    assert all(len(a["features"]) == 6 and a["explanation"] for a in alerts)
    relabeled = [a for a in alerts if a["dataset"] != a["fixed"]]
    assert len(relabeled) == 16
    assert all(a["dataset"] == "BENIGN" and a["verdict"] == "ATTACK" for a in relabeled)


def test_alerts_are_matched_to_the_right_test_flows(scores):
    flows = pd.read_csv(RESULTS / "results_analyst_case_labels.csv")
    picks = select_cases(scores["families"], scores["original_attack"], scores["old"])
    at = [k for _, k in picks]
    assert [c for c, _ in picks] == list(flows["case"])
    assert list(scores["families"][at]) == list(flows["fixed_label"])
    assert np.allclose(scores["old"][at], flows["score"])


def test_story_matches_the_readme(scores):
    story = build_story(scores)
    assert (story["real"], story["alarms"]) == (328, 330)
    assert len(story["models"]) == 6
    shown = [[round(u[k], 3) for k in ("low", "high", "rule")] for u in story["unseen"]]
    assert shown == [[0.108, 0.899, 0.998], [0.195, 0.943, 0.999]]


def test_demo_page_carries_the_whole_dataset_week():
    page = (ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    data = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    week = data["traffic"]["week"]
    assert sum(sum(d["labels"].values()) for d in week) == 2_096_847
    assert week[3]["labels"]["Infiltration - PortScan"] == 68_562
    assert "__DATA__" not in page
