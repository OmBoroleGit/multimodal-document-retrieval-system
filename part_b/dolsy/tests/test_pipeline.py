"""Offline tests: schemas enforce the business rules, the registry loads and renders, the harness runs end to end
with the mock client, and repair is counted separately from first-pass validity.   Run: pytest -q"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.evaluate import main as evaluate
from pipeline.llm_client import MockClient, run_stage
from registry.registry import Registry
from schemas import ClassifierOutput, DecisionOutput, ExtractorInput, SellerMessage
from schemas.rules import chargeable_weight_kg, is_overweight, is_restricted_brand, normalise_brand

FIX = Path(__file__).parent / "fixtures" / "dummy_cases.jsonl"
CASES = [json.loads(l) for l in FIX.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---- rules ----------------------------------------------------------------
def test_weight_uses_larger_of_actual_and_volumetric():
    assert chargeable_weight_kg(5, (60, 50, 50), 1) == 30.0          # volumetric 30 > actual 5
    assert chargeable_weight_kg(None, None, 2.5) == 2.5              # PFT fallback
    assert is_overweight(25.0) and not is_overweight(24.99)          # 25 kg and above is blocked


def test_brand_normalisation_and_restriction():
    assert normalise_brand("H&M") in ("h_m", "h&m")
    assert is_restricted_brand("camera", "GoPro")
    assert not is_restricted_brand("apparel", "GoPro")


# ---- schema business rules -----------------------------------------------
def _dec(**kw):
    base = {"decision": "GO_LIVE", "reasons": [], "chargeable_weight_kg": 1.0, "rationale": "All checks pass for this listing."}
    base.update(kw)
    return base


def test_decision_rules():
    DecisionOutput(**_dec())
    with pytest.raises(ValidationError, match="OVERWEIGHT"):
        DecisionOutput(**_dec(chargeable_weight_kg=26))
    with pytest.raises(ValidationError, match="owned by"):
        DecisionOutput(**_dec(decision="NEEDS_FIX", reasons=[{"code": "HSN_MISSING", "owner": "MARKETPLACE", "evidence": "no hsn"}]))
    with pytest.raises(ValidationError, match="BLOCK"):
        DecisionOutput(**_dec(decision="NEEDS_FIX", reasons=[{"code": "SKU_COMMERCIAL_BLOCK", "owner": "MARKETPLACE", "evidence": "listed"}]))
    with pytest.raises(ValidationError, match="escalate"):
        DecisionOutput(**_dec(decision="BLOCK", reasons=[{"code": "MISCLASSIFIED_RESTRICTED", "owner": "REGULATORY", "evidence": "toy label"}]))


def test_classifier_consistency_with_context():
    good = {"inferred_category": "intimate_wellness", "category_mismatch": True, "sa_restricted_category": True,
            "restricted_brand": False, "confidence": 0.9, "evidence": "couples wellness device"}
    ClassifierOutput.model_validate(good, context={"declared_category": "toys", "brand": None})
    with pytest.raises(ValidationError, match="category_mismatch"):
        ClassifierOutput.model_validate({**good, "category_mismatch": False}, context={"declared_category": "toys"})
    with pytest.raises(ValidationError, match="restricted-category"):
        ClassifierOutput.model_validate({**good, "sa_restricted_category": False})


def test_seller_message_rules():
    dec = DecisionOutput(**CASES[1]["expected"]["decision"])
    msg = CASES[1]["expected"]["message_example"]
    SellerMessage.model_validate(msg, context={"decision": dec})
    with pytest.raises(ValidationError, match="Arabic"):
        SellerMessage.model_validate({**msg, "message_ar": "This is English, not Arabic at all."}, context={"decision": dec})
    with pytest.raises(ValidationError, match="fraud"):
        SellerMessage.model_validate({**msg, "message_en": msg["message_en"] + " Possible fraud."}, context={"decision": dec})
    with pytest.raises(ValidationError, match="reason_codes_referenced"):
        SellerMessage.model_validate({**msg, "reason_codes_referenced": ["HSN_MISSING"]}, context={"decision": dec})


# ---- registry --------------------------------------------------------------
def test_registry_loads_and_renders_every_prompt():
    reg = Registry()
    listed = reg.list()
    assert set(listed) == {"listing_extractor", "compliance_classifier", "golive_decision", "seller_message"}
    spec = reg.get("listing_extractor", model="qwen3.8-27b")
    msgs = reg.render(spec, ExtractorInput(**{k: CASES[0]["input"][k] for k in ExtractorInput.model_fields if k in CASES[0]["input"]}))
    assert msgs[0]["role"] == "system" and msgs[1]["content"].endswith("/no_think")
    with pytest.raises(KeyError):
        reg.get("listing_extractor", version="9.9.9")


# ---- harness ---------------------------------------------------------------
class _BadThenGood(MockClient):
    def __init__(self, good):
        super().__init__(); self.good, self.calls = good, 0

    def chat(self, messages, params, json_mode, extra_body):
        self.calls += 1
        if self.calls == 1:
            self.next_output = {**self.good, "chargeable_weight_kg": 30}      # violates the OVERWEIGHT rule
        else:
            self.next_output = self.good
        return super().chat(messages, params, json_mode, extra_body)


def test_repair_is_counted_separately():
    from pipeline.run import run_case  # noqa: F401  (import check)
    reg = Registry()
    spec = reg.get("golive_decision", model="mock")
    client = _BadThenGood(CASES[0]["expected"]["decision"])
    res = run_stage(client, spec, [{"role": "user", "content": "x"}])
    assert not res.first_pass_valid and res.valid_after_repair and client.calls == 2


@pytest.mark.parametrize("mode", ["isolated", "e2e"])
def test_mock_end_to_end(tmp_path, mode):
    out = evaluate(["--model", "mock", "--golden", str(FIX), "--mode", mode, "--out", str(tmp_path)])
    s = json.loads((out / "summary.json").read_text())
    assert s["decision"]["decision_accuracy_pct"] == 100.0
    assert all(v["first_pass_valid_pct"] == 100.0 for v in s["validity"].values())
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["prompt_versions"]["seller_message"] == "1.0.0"
