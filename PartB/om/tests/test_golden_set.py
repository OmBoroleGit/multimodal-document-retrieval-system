import json
from pathlib import Path

import pytest

from schemas.business_rules import run_rules
from schemas.catalogue import (ClassifierOutput, ExtractorInput, ExtractorOutput, ValidatorOutput, WriterOutput)

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden_set.jsonl"


@pytest.fixture(scope="module")
def cases():
    return [json.loads(l) for l in GOLDEN.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_size_and_edge_coverage(cases):
    assert len(cases) >= 20
    assert sum(1 for c in cases if c["difficulty"] == "edge") >= 4
    assert {c["difficulty"] for c in cases} >= {"easy", "medium", "hard", "edge"}
    assert len({c["case_id"] for c in cases}) == len(cases)
    assert len({c["listing"]["listing_id"] for c in cases}) == len(cases)


def test_every_expected_object_validates(cases):
    for c in cases:
        ExtractorInput.model_validate(c["listing"])
        ex, cl, va, wr = (c["expected"][k] for k in ("extractor", "classifier", "validator", "writer"))
        ExtractorOutput.model_validate(ex)
        ClassifierOutput.model_validate(cl)
        ValidatorOutput.model_validate(va)
        if wr is not None:
            WriterOutput.model_validate(wr)


def test_validator_labels_match_rule_engine(cases):
    for c in cases:
        e = c["expected"]
        assert e["validator"] == ValidatorOutput.model_validate(run_rules(e["extractor"], e["classifier"])).model_dump(mode="json")


def test_writer_label_exists_exactly_for_approved_cases(cases):
    for c in cases:
        approved = c["expected"]["validator"]["decision"] == "approve"
        assert (c["expected"]["writer"] is not None) == approved


def test_edge_cases_cover_required_kinds(cases):
    cats = {c["category"] for c in cases if c["difficulty"] == "edge"}
    assert {"missing_price", "out_of_scope", "prompt_injection", "long_multi_variant"} <= cats
