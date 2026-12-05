"""Runs the 4-prompt go-live pipeline for one listing.

mode="isolated": each stage receives the GOLD upstream outputs, so every prompt is scored on its own.
mode="e2e":      each stage receives the previous stage's MODEL output (errors propagate).
"""
from __future__ import annotations

from schemas import (ClassifierInput, ClassifierOutput, DecisionInput, DecisionOutput, ExtractorInput,
                     ExtractorOutput, ListingInput, MessageInput)

from .llm_client import MockClient, run_stage
from .rules_engine import compute_weight

STAGES = ["listing_extractor", "compliance_classifier", "golive_decision", "seller_message"]


def run_case(case: dict, client, reg, versions: dict[str, str | None], mode: str = "isolated",
             skip: frozenset = frozenset()) -> dict:
    listing = ListingInput(**case["input"])
    gold = case.get("expected", {})
    out: dict = {}
    model = client.name

    def stage(pid, inp, context=None, mock_output=None):
        if pid in skip:                         # reused from a base run (isolated mode only)
            return None
        spec = reg.get(pid, version=versions.get(pid), model=model)
        if isinstance(client, MockClient):
            client.next_output = mock_output
        res = run_stage(client, spec, reg.render(spec, inp), context=context)
        out[pid] = {"version": spec.version, "result": res}
        return res

    # 1. extractor
    r1 = stage("listing_extractor",
               ExtractorInput(**listing.model_dump(include=set(ExtractorInput.model_fields))),
               mock_output=gold.get("extractor"))
    ext = ExtractorOutput(**gold["extractor"]) if mode == "isolated" and "extractor" in gold else (r1.output if r1 else None)
    if ext is None:
        return out

    # 2. classifier
    r2 = stage("compliance_classifier",
               ClassifierInput(title=listing.title, description=listing.description,
                               declared_category=listing.declared_category, extracted=ext),
               context={"declared_category": listing.declared_category, "brand": ext.brand},
               mock_output=gold.get("classifier"))
    cls = (ClassifierOutput.model_validate(gold["classifier"], context={})
           if mode == "isolated" and "classifier" in gold else r2.output)
    if cls is None:
        return out

    # 3. decision (chargeable weight computed in code and passed in)
    r3 = stage("golive_decision",
               DecisionInput(listing=listing, extracted=ext, classification=cls,
                             computed_chargeable_weight_kg=compute_weight(listing, ext)),
               mock_output=gold.get("decision"))
    dec = DecisionOutput(**gold["decision"]) if mode == "isolated" and "decision" in gold else r3.output
    if dec is None:
        return out

    # 4. seller message
    mock_msg = gold.get("message_example")
    stage("seller_message", MessageInput(sku_id=listing.sku_id, title=listing.title, decision=dec),
          context={"decision": dec}, mock_output=mock_msg)
    return out
