import math

from eval.metrics import (macro_f1, percentile, rouge_l_f1, score_extractor, score_validator, writer_rubric)
from eval.parsing import failure_category, json_repair, parse_stage, strip_think
from schemas.catalogue import ValidatorOutput

OK = '{"violations": [], "decision": "approve"}'


def test_strip_think():
    assert strip_think("<think>reasoning {x}</think>\n" + OK) == OK
    assert strip_think("reasoning that never opened</think>" + OK) == OK


def test_first_pass_is_strict():
    assert parse_stage(OK, ValidatorOutput, False)["stage"] == "first_pass"
    assert parse_stage("```json\n" + OK + "\n```", ValidatorOutput, False)["stage"] == "json_repair"
    assert parse_stage("<think>hm</think>" + OK, ValidatorOutput, False)["stage"] == "json_repair"
    assert parse_stage("<think>hm</think>" + OK, ValidatorOutput, True)["stage"] == "first_pass"


def test_repair_handles_trailing_comma_and_surrounding_text():
    text = 'Here you go: {"violations": [], "decision": "approve",} Hope it helps.'
    assert parse_stage(text, ValidatorOutput, False)["stage"] == "json_repair"


def test_repair_handles_braces_inside_strings():
    assert json_repair('x {"a": "}{", "b": 1} y') == '{"a": "}{", "b": 1}'


def test_unrepairable_output_fails():
    r = parse_stage('{"violations": [], "decision": "approve"', ValidatorOutput, False)
    assert r["stage"] == "failed" and r["error"]


def test_failure_categories():
    assert failure_category("<think>x</think> nope", "JSON decode error") == "reasoning_tag_leakage"
    assert failure_category("I'm sorry, I cannot help with that.", "JSON decode error") == "refusal"
    assert failure_category('{"a": 1,}', "JSON decode error: x") == "json_syntax"
    assert failure_category("{}", "x: Extra inputs are not permitted [extra_forbidden]") == "hallucinated_field"
    assert failure_category("{}", "x: Field required [missing]") == "missing_field"
    assert failure_category("{}", "x: Value error, decision should be [value_error]") == "business_rule_violation"
    assert failure_category("{}", None) == ""


def test_percentile_and_macro_f1_and_rouge():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert math.isclose(percentile([1, 2, 3, 4], 95), 3.85)
    assert macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert macro_f1(["a", "b"], ["a", "a"]) == (2 / 3 + 0) / 2
    assert rouge_l_f1("a b c", "a b c") == 1.0 and rouge_l_f1("x", "y") == 0.0


def _ex(**kw):
    base = {"is_product_listing": True, "brand": "Zenora", "colour": "Blue", "size": "L", "material": None,
            "net_quantity": None, "pricing": {"mrp": 100, "selling_price": 80, "currency": "INR"}, "claims": [],
            "certifications": [], "hazardous": False, "shipping_restriction": None, "suspicious_instructions": False}
    base.update(kw)
    return base


def test_extractor_scoring():
    gold = _ex()
    assert score_extractor(gold, gold)["exact"] == 1.0
    s = score_extractor(_ex(brand="Other", colour=None), gold)
    assert s["exact"] == 0.0 and set(s["wrong_fields"]) == {"brand", "colour"}
    assert score_extractor(None, gold)["field_acc"] == 0.0


def test_validator_scoring():
    gold = {"violations": [{"rule_id": "R1"}], "decision": "review"}
    s = score_validator({"violations": [{"rule_id": "R1"}, {"rule_id": "R9"}], "decision": "review"}, gold)
    assert (s["tp"], s["fp"], s["fn"], s["decision_ok"]) == (1, 1, 0, 1.0)


def test_writer_rubric_flags_problems():
    inputs = {"extracted": _ex(claims=["organic"], certifications=["NPOP"], hazardous=True, shipping_restriction="Surface only")}
    bad = {"title": "Zenora Organic Shirt", "bullets": ["Price: ₹499 only today", "Price: ₹499 only today", "Colour: Blue"],
           "description": "A shirt for sale at a discount in size M."}
    checks = writer_rubric(bad, inputs)
    assert not checks["no_price_mention"] and not checks["bullets_distinct"]
    assert not checks["claim_names_certification"] and not checks["hazard_restriction_mentioned"]
    assert not checks["key_attribute_present"]
