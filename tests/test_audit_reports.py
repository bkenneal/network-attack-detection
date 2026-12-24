from audit_reports import audit_case, direction_errors, prompt_contributions

PROMPT = """Top contributing flow features (SHAP, exact):
- Dst Port: value=8080, SHAP contribution=+0.0925
- Flow Packets/s: value=6.897e+04, SHAP contribution=-0.0197

STRICT RULES"""


def test_prompt_contributions_are_parsed():
    assert prompt_contributions(PROMPT) == {"Dst Port": 0.0925, "Flow Packets/s": -0.0197}


def test_direction_errors_catch_wrong_sign_and_unknown_feature():
    evidence = [{"feature": "Dst Port", "direction": "lowers_suspicion"},
                {"feature": "Flow Packets/s", "direction": "lowers_suspicion"},
                {"feature": "Made Up", "direction": "raises_suspicion"}]
    assert direction_errors(evidence, prompt_contributions(PROMPT)) == ["Dst Port", "Made Up"]


def test_audit_case_uses_the_fixed_label():
    case = {
        "case": "suspicious-benign-10", "true_label": "BENIGN", "prompt": PROMPT,
        "audit": {"L1_schema": True},
        "report": {"verdict": "ATTACK", "explanation": "word " * 121,
                   "evidence": [{"feature": "Dst Port", "direction": "raises_suspicion"}],
                   "recommended_action": "Isolate the source host."}}
    row = audit_case(case, "BENIGN")
    assert row["stratum"] == "suspicious-benign"
    assert not row["verdict_correct"]
    assert row["direction_ok"] and row["advises_isolation"] and not row["within_length"]
    assert audit_case(case, "Infiltration - PortScan")["verdict_correct"]
