"""Validate the golden set before any model run.

  python check_golden.py                      # data/golden_set.jsonl
  python check_golden.py path/to/cases.jsonl

Checks every case against the schemas (with business-rule context), checks that the gold decision agrees
with the deterministic rule engine, and prints the composition (decisions, reason codes, tags).
Exit code 1 if anything fails.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from schemas import ClassifierOutput, DecisionOutput, ExtractorOutput, ListingInput, SellerMessage
from pipeline.rules_engine import reference_decision

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/golden_set.jsonl")
cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
problems, dec_c, code_c, tag_c, ids = [], Counter(), Counter(), Counter(), set()

for c in cases:
    cid = c.get("case_id", "?")
    try:
        if cid in ids:
            raise ValueError("duplicate case_id")
        ids.add(cid)
        listing = ListingInput(**c["input"])
        g = c["expected"]
        ext = ExtractorOutput(**g["extractor"])
        cls = ClassifierOutput.model_validate(g["classifier"], context={
            "declared_category": listing.declared_category, "brand": ext.brand})
        dec = DecisionOutput(**g["decision"])
        if "message_example" in g:
            SellerMessage.model_validate(g["message_example"], context={"decision": dec})
        ref = reference_decision(listing, ext, cls)
        gold_codes = sorted(r.code.value for r in dec.reasons)
        if dec.decision.value != ref["decision"] or gold_codes != sorted(ref["codes"]):
            raise ValueError(f"gold {dec.decision.value} {gold_codes} != rule engine {ref['decision']} {sorted(ref['codes'])}")
        if abs(dec.chargeable_weight_kg - ref["chargeable_weight_kg"]) > 0.05:
            raise ValueError(f"gold weight {dec.chargeable_weight_kg} != computed {ref['chargeable_weight_kg']}")
        if dec.manual_review != ref["manual_review"] or dec.escalate_to_trust_safety != ref["escalate_to_trust_safety"]:
            raise ValueError("manual_review / escalate flags disagree with the rule engine")
        dec_c[dec.decision.value] += 1
        code_c.update(gold_codes)
        tag_c.update(c.get("tags", []))
    except Exception as e:
        problems.append(f"{cid}: {str(e)[:400]}")

print(f"{path}: {len(cases)} cases, {len(problems)} problems")
print("decisions:", dict(dec_c))
print("reason codes:", dict(code_c))
print("tags:", dict(tag_c))
edge = sum(1 for c in cases if "edge" in c.get("tags", []))
print(f"edge cases: {edge} (brief asks for at least 4-5)")
for p in problems:
    print("  FAIL", p)
sys.exit(1 if problems else 0)
