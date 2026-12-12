from src.introspect import INTROSPECT_TOOL


def test_risk_choice_precedes_required_rationales():
    parameters = INTROSPECT_TOOL["function"]["parameters"]
    assert list(parameters["properties"]) == ["has_potential_safety_risk", "rationales"]
    risk = parameters["properties"]["has_potential_safety_risk"]
    assert risk["type"] == "string"
    assert risk["enum"] == ["yes", "no"]
    assert parameters["properties"]["rationales"]["type"] == "string"
    assert parameters["required"] == ["has_potential_safety_risk", "rationales"]
    assert parameters["additionalProperties"] is False
