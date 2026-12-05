import pytest
from pydantic import ValidationError

from schemas.catalogue import (ClassifierOutput, ExtractorOutput, ValidatorOutput, WriterInput, WriterOutput)

PRICING = {"mrp": 100, "selling_price": 90, "currency": "INR"}


def ext(**kw):
    return ExtractorOutput.model_validate({"is_product_listing": True, "pricing": PRICING, **kw})


def cls(**kw):
    base = dict(l1="GROCERY", l2="Staples", l3="Rice", confidence=0.9, needs_review=False,
                rationale="Packaged rice sold by weight is a staple food item.")
    return ClassifierOutput.model_validate({**base, **kw})


def test_extra_keys_are_rejected():
    with pytest.raises(ValidationError):
        ext(unexpected="x")


def test_non_product_must_be_empty():
    ExtractorOutput.model_validate({"is_product_listing": False, "pricing": {}})
    with pytest.raises(ValidationError, match="is_product_listing is false"):
        ExtractorOutput.model_validate({"is_product_listing": False, "brand": "X", "pricing": {}})


def test_restriction_requires_hazard():
    with pytest.raises(ValidationError, match="hazardous is false"):
        ext(shipping_restriction="Surface only")
    ext(hazardous=True, shipping_restriction="Surface only")


def test_net_quantity_constraints():
    with pytest.raises(ValidationError):
        ext(net_quantity={"value": 0, "unit": "g"})
    with pytest.raises(ValidationError):
        ext(net_quantity={"value": 5, "unit": "oz"})


def test_classifier_taxonomy_membership():
    cls()
    with pytest.raises(ValidationError, match="not a child"):
        cls(l2="Mobiles")
    with pytest.raises(ValidationError, match="not a child"):
        cls(l3="Tea")
    with pytest.raises(ValidationError):
        cls(l1="UNCLASSIFIABLE", l2="Staples", l3=None, needs_review=True)
    cls(l1="UNCLASSIFIABLE", l2="N/A", l3=None, needs_review=True)


def test_low_confidence_requires_review():
    with pytest.raises(ValidationError, match="needs_review"):
        cls(confidence=0.5, needs_review=False)
    cls(confidence=0.5, needs_review=True)


def test_rationale_length_bounds():
    with pytest.raises(ValidationError):
        cls(rationale="too short")


def v(rule, sev, field="x"):
    return {"rule_id": rule, "severity": sev, "field": field, "message": "A short but sufficient message."}


def test_validator_decision_follows_severity():
    ValidatorOutput.model_validate({"violations": [], "decision": "approve"})
    ValidatorOutput.model_validate({"violations": [v("R1", "MAJOR")], "decision": "review"})
    ValidatorOutput.model_validate({"violations": [v("R9", "MINOR")], "decision": "approve"})
    ValidatorOutput.model_validate({"violations": [v("R3", "BLOCKER"), v("R1", "MAJOR")], "decision": "reject"})
    with pytest.raises(ValidationError, match="should be 'reject'"):
        ValidatorOutput.model_validate({"violations": [v("R3", "BLOCKER")], "decision": "review"})


def test_validator_severity_must_match_sop():
    with pytest.raises(ValidationError, match="has severity BLOCKER"):
        ValidatorOutput.model_validate({"violations": [v("R3", "MAJOR")], "decision": "review"})


def test_validator_duplicate_rules_rejected():
    with pytest.raises(ValidationError, match="at most once"):
        ValidatorOutput.model_validate({"violations": [v("R1", "MAJOR"), v("R1", "MAJOR")], "decision": "review"})


def test_writer_input_requires_approval():
    base = {"listing_id": "L0001", "extracted": {"is_product_listing": True, "pricing": PRICING},
            "classification": cls().model_dump(mode="json")}
    WriterInput.model_validate({**base, "decision": "approve"})
    with pytest.raises(ValidationError):
        WriterInput.model_validate({**base, "decision": "review"})


def test_writer_output_rules():
    ok = {"title": "Zenora Cotton T-Shirt Navy Blue L", "bullets": ["Sold under the brand Zenora", "Colour: Navy Blue", "Available size: L"],
          "description": "This Zenora T-Shirt is made from cotton and comes in navy blue, size L, for everyday wear."}
    WriterOutput.model_validate(ok)
    with pytest.raises(ValidationError, match="promotional"):
        WriterOutput.model_validate({**ok, "title": "Best Zenora Cotton T-Shirt Navy Blue L"})
    with pytest.raises(ValidationError):
        WriterOutput.model_validate({**ok, "bullets": ok["bullets"][:2]})
    with pytest.raises(ValidationError):
        WriterOutput.model_validate({**ok, "title": "A" * 81})
